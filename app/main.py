"""FastAPI transcription service.

Endpoints:
    POST /transcriptions          — upload audio, returns job_id immediately (202)
    GET  /transcriptions/{job_id} — fetch status / transcript
    POST /transcriptions/{job_id}/retry — re-run a failed job
    GET  /healthz                 — liveness check

Design notes:
    * Upload is decoupled from transcription. The endpoint stores the file,
      enqueues a job, and returns 202 — the client polls or could be sent a
      webhook callback (left as an extension).
    * BackgroundTasks is good enough for a single-process demo. In production
      this becomes a real queue (Celery/RQ) so workers scale independently.
    * Jobs are idempotent (keyed by UUID), so retries never duplicate work.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.db import Job, get_session, init_db
from app.storage import storage
from app.worker import process_job

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("transcription")

# Ensure tables exist on import — works for both `uvicorn` and TestClient.
init_db()

app = FastAPI(title="Transcription Pipeline", version="1.0.0")

# MIME allowlist — kept generous; ffmpeg handles anything else after conversion.
ALLOWED_MIME_PREFIXES = ("audio/",)


# ---------- response schemas ----------

class JobAccepted(BaseModel):
    job_id: str
    status: str
    poll_url: str


class Segment(BaseModel):
    start: float
    end: float
    text: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    language: str | None = None
    duration_seconds: float | None = None
    transcript_text: str | None = None
    segments: list[Segment] | None = None
    error_message: str | None = None
    retry_count: int = 0
    created_at: datetime
    updated_at: datetime


# ---------- DI ----------

def db_session() -> Session:
    s = get_session()
    try:
        yield s
    finally:
        s.close()


# ---------- lifecycle ----------

@app.on_event("startup")
def _startup() -> None:
    log.info("Transcription service ready (mock_mode=%s, storage=%s)",
             settings.mock_mode or not settings.openai_api_key, settings.storage_dir)


# ---------- routes ----------

@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/transcriptions", response_model=JobAccepted, status_code=202)
async def create_transcription(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    session: Session = Depends(db_session),
) -> JobAccepted:
    # --- validate MIME ---
    mime = (file.content_type or "").lower()
    if not any(mime.startswith(p) for p in ALLOWED_MIME_PREFIXES):
        raise HTTPException(status_code=400, detail=f"Unsupported content type: {mime!r}")

    # --- size check (streamed) ---
    # We stream to disk and bail if we exceed the max — avoids buffering huge files in RAM.
    job_id = str(uuid.uuid4())
    suffix = Path(file.filename or "audio").suffix.lower() or _suffix_from_mime(mime)
    storage_key = f"{job_id}{suffix}"
    target_path = storage.path_for(storage_key)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    try:
        with target_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > settings.max_upload_bytes:
                    out.close()
                    target_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds max upload of {settings.max_upload_mb}MB",
                    )
                out.write(chunk)
    finally:
        await file.close()

    # --- create job row ---
    job = Job(
        job_id=job_id,
        status="pending",
        file_path=storage_key,
        mime_type=mime,
        size_bytes=written,
        original_filename=file.filename,
    )
    session.add(job)
    session.commit()

    # --- enqueue background work ---
    background.add_task(process_job, job_id)

    log.info("Job %s accepted (%s, %d bytes)", job_id, mime, written)
    return JobAccepted(
        job_id=job_id,
        status="pending",
        poll_url=f"/transcriptions/{job_id}",
    )


@app.get("/transcriptions/{job_id}", response_model=JobStatus)
def get_transcription(job_id: str, session: Session = Depends(db_session)) -> JobStatus:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_to_status(job)


@app.post("/transcriptions/{job_id}/retry", response_model=JobStatus, status_code=202)
def retry_transcription(
    job_id: str,
    background: BackgroundTasks,
    session: Session = Depends(db_session),
) -> JobStatus:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in ("failed", "done"):
        raise HTTPException(status_code=409, detail=f"Cannot retry job in status {job.status!r}")
    if not storage.exists(job.file_path):
        raise HTTPException(status_code=410, detail="Original audio no longer in storage")

    job.status = "pending"
    job.error_message = None
    job.updated_at = datetime.utcnow()
    session.commit()

    background.add_task(process_job, job_id)
    return _job_to_status(job)


# ---------- helpers ----------

def _job_to_status(job: Job) -> JobStatus:
    return JobStatus(
        job_id=job.job_id,
        status=job.status,
        language=job.language,
        duration_seconds=job.duration_seconds,
        transcript_text=job.transcript_text,
        segments=job.segments if job.segments else None,
        error_message=job.error_message,
        retry_count=job.retry_count or 0,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _suffix_from_mime(mime: str) -> str:
    mapping = {
        "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
        "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
        "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a",
        "audio/flac": ".flac", "audio/x-flac": ".flac",
        "audio/ogg": ".ogg", "audio/webm": ".webm",
    }
    return mapping.get(mime, ".bin")
