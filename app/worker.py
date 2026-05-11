"""Background processor for transcription jobs.

Uses FastAPI's BackgroundTasks for simplicity. For production scale this is the
seam where you'd swap in Celery / RQ / Arq with a real broker (Redis) so workers
can scale horizontally and survive process restarts.
"""
from __future__ import annotations

import logging
from datetime import datetime

from app.db import Job, get_session
from app.storage import storage
from app.transcriber import transcribe

log = logging.getLogger(__name__)


def process_job(job_id: str) -> None:
    """Run transcription for a single queued job. Idempotent — safe to retry."""
    session = get_session()
    try:
        job: Job | None = session.get(Job, job_id)
        if job is None:
            log.error("Job %s not found", job_id)
            return
        if job.status == "done":
            log.info("Job %s already done — skipping", job_id)
            return

        job.status = "processing"
        job.updated_at = datetime.utcnow()
        session.commit()

        audio_path = storage.path_for(job.file_path)
        log.info("Transcribing job %s (%s)", job_id, audio_path)

        result = transcribe(audio_path, mime_type=job.mime_type or "audio/mpeg")

        job.transcript_text = result["text"]
        job.language = result["language"]
        job.duration_seconds = result["duration"]
        job.segments = result["segments"]
        job.status = "done"
        job.error_message = None
        job.updated_at = datetime.utcnow()
        session.commit()
        log.info("Job %s completed (%d segments)", job_id, len(result["segments"]))

    except Exception as e:  # noqa: BLE001
        log.exception("Job %s failed", job_id)
        # Re-fetch to make sure we have a fresh session state, then mark failed.
        job = session.get(Job, job_id)
        if job is not None:
            job.status = "failed"
            job.error_message = str(e)[:1000]
            job.retry_count = (job.retry_count or 0) + 1
            job.updated_at = datetime.utcnow()
            session.commit()
    finally:
        session.close()
