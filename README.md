# Transcription Pipeline

A simple but production-shaped service that converts audio into text and exposes the result for downstream use. Built with FastAPI + OpenAI Whisper, with a mock mode so it runs offline.

## What it does

- `POST /transcriptions` — accept an audio file, return a `job_id` immediately (202)
- `GET /transcriptions/{job_id}` — fetch status + transcript with per-segment timestamps
- `POST /transcriptions/{job_id}/retry` — re-run a failed job
- `GET /healthz` — liveness

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # add OPENAI_API_KEY, or leave blank for MOCK_MODE
uvicorn app.main:app --reload
```

Upload an audio file:
```bash
curl -X POST http://localhost:8000/transcriptions \
  -F "file=@sample.mp3"
# → 202 { "job_id": "...", "status": "pending", "poll_url": "/transcriptions/..." }
```

Poll for the result:
```bash
curl http://localhost:8000/transcriptions/<job_id>
# → { "status": "done", "language": "en", "duration_seconds": 187.4,
#     "transcript_text": "...", "segments": [ {start, end, text}, ... ] }
```

Run tests (no API key needed — uses mock mode):
```bash
pytest -v
```

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌───────────┐
│   Client    │──▶│   FastAPI    │──▶│  Job table  │    │  Storage  │
│             │   │   /upload    │   │  (SQLite)   │    │  (local)  │
└─────────────┘   └──────┬───────┘    └─────────────┘    └─────┬─────┘
       ▲                  │ enqueue (BackgroundTasks)         ▲
       │ poll             ▼                                    │ read
       │           ┌──────────────┐    ┌─────────────────┐    │
       │           │    Worker    │──▶│  Transcriber    │────┘
       │           │              │   │  - format conv  │
       │           │              │   │  - chunking     │
       │           │              │   │  - retry        │
       │           │              │   │  - mock fallback│
       │           └──────┬───────┘   └────────┬────────┘
       │                  │                     │
       │                  │                     ▼
       │                  │           ┌─────────────────┐
       │                  │           │  Whisper API    │
       │                  │           └─────────────────┘
       │                  ▼
       │           ┌──────────────┐
       └───────────│  Job table   │  status=done, transcript, segments
                   └──────────────┘
```

## Engineering decisions

**Async by design.** The upload endpoint stores the file, inserts a `pending` job row, and returns 202 immediately. Whisper runs in a background task, so clients aren't holding a connection for minutes on long audio. The same shape scales horizontally — `BackgroundTasks` is the demo seam; in production you swap it for Celery/RQ/Arq with Redis without touching the API layer.

**Idempotent jobs.** Each job is keyed by UUID. A retry never duplicates work — it flips the status back to `pending` and re-runs against the audio still in storage.

**Format handling.** Whisper accepts most common formats natively (mp3, wav, m4a, flac, ogg, webm). Anything else gets transcoded to 16kHz mono WAV with ffmpeg before transcription. Validation happens at upload (MIME prefix check) so junk files are rejected with 400 before any work is done.

**Long files.** Whisper has a 25MB / ~25-minute practical limit per call. The transcriber probes duration with `ffprobe`; if the file is too large or too long, it's split into chunks with the ffmpeg segment muxer, transcribed sequentially, then stitched back together with **offset segment timestamps** so the final output has continuous timing across the whole recording. Sequential by default to stay within rate limits; trivially swappable for a `ThreadPoolExecutor` for higher throughput.

**Retry with backoff.** Transient failures (timeouts, 429s, 5xxs) are retried up to `MAX_RETRIES` with exponential backoff. After exhaustion the job moves to `failed` with the error captured — never silently dropped. Audio stays in storage, so `POST /transcriptions/{id}/retry` resurrects it.

**Storage abstraction.** Local filesystem in dev. The `LocalStorage` class has a narrow interface (`save`, `path_for`, `exists`, `delete`) so swapping in S3 or Supabase Storage is a one-class change.

**Storage split.** Audio (large, immutable blobs) goes to object storage. Metadata + transcript (queryable, joinable) goes to the database. Postgres-ready: just point `DATABASE_URL` at it.

**Mock mode.** If `OPENAI_API_KEY` is unset or `MOCK_MODE=true`, the transcriber returns deterministic fake segments shaped exactly like Whisper's response. Tests run offline; new developers can clone and run without any credentials.

## Project layout

```
transcription_pipeline/
├── app/
│   ├── main.py         # FastAPI routes
│   ├── config.py       # env-driven settings
│   ├── db.py           # SQLAlchemy models + session
│   ├── storage.py      # file storage abstraction
│   ├── audio_utils.py  # ffmpeg/ffprobe helpers
│   ├── transcriber.py  # Whisper wrapper + chunking + retry
│   └── worker.py       # background job processor
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── .env.example
└── README.md
```

## What I'd change for production

- Replace `BackgroundTasks` with a real queue (Celery/RQ + Redis) so workers scale independently and survive process restarts
- Replace `LocalStorage` with S3/Supabase Storage + pre-signed upload URLs so the API never streams large files
- Add API-key auth (FastAPI dependency) + per-key rate limiting
- Add a webhook callback option so clients don't have to poll
- Snap chunk cuts to silence boundaries (ffmpeg `silencedetect`) to avoid mid-word splits
- Add OpenTelemetry traces so the slow leg of a long job is observable
- For privacy-sensitive workloads: swap the Whisper API call for a self-hosted `faster-whisper` container — the interface stays the same
