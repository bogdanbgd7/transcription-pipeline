"""Whisper transcription with format normalization, chunking for long files,
retry-with-backoff, and a mock mode for testing without a real API key."""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import List, TypedDict

from app.config import settings
from app import audio_utils

log = logging.getLogger(__name__)


class Segment(TypedDict):
    start: float
    end: float
    text: str


class TranscriptionResult(TypedDict):
    text: str
    language: str | None
    duration: float
    segments: List[Segment]


# ---------- Mock implementation (used when MOCK_MODE=true or no API key) ----------

def _mock_transcribe(audio_path: Path) -> TranscriptionResult:
    duration = audio_utils.probe_duration_seconds(audio_path) or 12.0
    # Build a few fake segments evenly spread across the duration.
    n = max(2, int(duration // 4))
    step = duration / n
    segments: List[Segment] = []
    fake_lines = [
        "This is a mock transcript segment.",
        "It is generated locally without calling Whisper.",
        "Useful for tests and offline development.",
        "Each segment carries its own start and end timestamp.",
    ]
    for i in range(n):
        segments.append({
            "start": round(i * step, 2),
            "end": round((i + 1) * step, 2),
            "text": fake_lines[i % len(fake_lines)],
        })
    return {
        "text": " ".join(s["text"] for s in segments),
        "language": "en",
        "duration": round(duration, 2),
        "segments": segments,
    }


# ---------- Real Whisper call with retry ----------

def _whisper_call(audio_path: Path) -> TranscriptionResult:
    """Single Whisper API call. Wrapped in retry by the caller."""
    from openai import OpenAI  # imported lazily so MOCK_MODE works without the SDK

    client = OpenAI(api_key=settings.openai_api_key)
    with audio_path.open("rb") as f:
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    segments: List[Segment] = [
        {"start": s.start, "end": s.end, "text": s.text.strip()}
        for s in (resp.segments or [])
    ]
    return {
        "text": resp.text or "",
        "language": getattr(resp, "language", None),
        "duration": getattr(resp, "duration", 0.0) or 0.0,
        "segments": segments,
    }


def _with_retry(fn, *args, max_retries: int = None, **kwargs):
    """Exponential backoff for transient failures (timeouts, 429, 5xx)."""
    max_retries = max_retries or settings.max_retries
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 — we retry on anything transient-looking
            last_err = e
            wait = 2 ** attempt
            log.warning("Whisper call failed (attempt %d/%d): %s — retrying in %ds",
                        attempt + 1, max_retries, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"Whisper call failed after {max_retries} attempts: {last_err}") from last_err


# ---------- Public entry point ----------

def transcribe(
    audio_path: Path,
    mime_type: str = "audio/mpeg",
) -> TranscriptionResult:
    """Transcribe an audio file end-to-end.

    Handles:
      * format conversion (non-native MIME → 16kHz mono WAV)
      * chunking for files over the Whisper 25MB limit or long duration
      * retry with exponential backoff
      * mock mode when no API key is configured
    """
    use_mock = settings.mock_mode or not settings.openai_api_key
    if use_mock:
        log.info("Using mock transcriber (mock_mode=%s, has_key=%s)",
                 settings.mock_mode, bool(settings.openai_api_key))
        return _mock_transcribe(audio_path)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        work_path = audio_path

        # Step 1: normalize format if Whisper doesn't accept it directly.
        if audio_utils.needs_conversion(mime_type):
            log.info("Converting %s (%s) to WAV", audio_path.name, mime_type)
            work_path = audio_utils.convert_to_wav(audio_path, tmp_dir / "input.wav")

        # Step 2: decide whether to chunk. Trigger on size OR long duration.
        size_bytes = work_path.stat().st_size
        duration = audio_utils.probe_duration_seconds(work_path)
        needs_chunking = (
            size_bytes > settings.max_upload_bytes
            or duration > settings.chunk_length_seconds * 1.5
        )

        if not needs_chunking:
            return _with_retry(_whisper_call, work_path)

        # Step 3: chunked path — transcribe each chunk, merge with offset timestamps.
        log.info("Chunking %s (duration=%.1fs, size=%dB)", work_path.name, duration, size_bytes)
        chunks = audio_utils.split_into_chunks(work_path, settings.chunk_length_seconds, tmp_dir / "chunks")
        return _transcribe_chunks(chunks)


def _transcribe_chunks(chunks: List[Path]) -> TranscriptionResult:
    """Run Whisper on each chunk sequentially and stitch the results.

    For higher throughput, swap the loop for a ThreadPoolExecutor — Whisper API
    is I/O bound and benefits from parallelism. Kept sequential here for clarity
    and to stay below rate limits without extra config.
    """
    merged_text: List[str] = []
    merged_segments: List[Segment] = []
    total_duration = 0.0
    detected_language: str | None = None
    cursor = 0.0

    for idx, chunk_path in enumerate(chunks):
        chunk_dur = audio_utils.probe_duration_seconds(chunk_path)
        result = _with_retry(_whisper_call, chunk_path)

        merged_text.append(result["text"].strip())
        if detected_language is None:
            detected_language = result["language"]

        # Offset segment timestamps so they're continuous across chunks.
        for seg in result["segments"]:
            merged_segments.append({
                "start": round(seg["start"] + cursor, 3),
                "end": round(seg["end"] + cursor, 3),
                "text": seg["text"],
            })

        cursor += chunk_dur
        total_duration += chunk_dur
        log.info("Chunk %d/%d done (dur=%.1fs)", idx + 1, len(chunks), chunk_dur)

    return {
        "text": " ".join(t for t in merged_text if t),
        "language": detected_language,
        "duration": round(total_duration, 2),
        "segments": merged_segments,
    }
