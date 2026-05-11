"""Integration tests. Run with: pytest -v

Uses MOCK_MODE so no real Whisper API calls are made — tests are deterministic
and run offline. Creates tiny WAV files on disk to simulate uploads.
"""
import os
import struct
import time
import wave
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def _env(tmp_path_factory):
    """Force mock mode and isolate storage/db so tests don't pollute the dev env."""
    tmp = tmp_path_factory.mktemp("tp")
    os.environ["MOCK_MODE"] = "true"
    os.environ["OPENAI_API_KEY"] = ""
    os.environ["STORAGE_DIR"] = str(tmp / "storage")
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp / 'jobs.db'}"
    yield


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def _make_wav(path: Path, duration_s: float = 1.0, rate: int = 16000) -> Path:
    """Generate a silent WAV file of the requested length."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * duration_s))
    return path


def test_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_upload_and_transcribe(client, tmp_path):
    wav = _make_wav(tmp_path / "sample.wav", duration_s=2.0)
    with wav.open("rb") as f:
        r = client.post(
            "/transcriptions",
            files={"file": ("sample.wav", f, "audio/wav")},
        )
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "pending"
    job_id = body["job_id"]

    # BackgroundTasks runs after the response in TestClient, give it a beat.
    final = _wait_until_done(client, job_id)
    assert final["status"] == "done"
    assert final["language"] == "en"
    assert final["transcript_text"]
    assert len(final["segments"]) >= 2
    # Segments must have monotonic, non-negative timestamps.
    prev_end = 0.0
    for seg in final["segments"]:
        assert seg["start"] >= 0
        assert seg["end"] >= seg["start"]
        assert seg["start"] >= prev_end - 0.01
        prev_end = seg["end"]


def test_rejects_non_audio(client, tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    with txt.open("rb") as f:
        r = client.post(
            "/transcriptions",
            files={"file": ("notes.txt", f, "text/plain")},
        )
    assert r.status_code == 400


def test_404_for_unknown_job(client):
    r = client.get("/transcriptions/does-not-exist")
    assert r.status_code == 404


def test_retry_failed_job(client, tmp_path, monkeypatch):
    """Force a failure, then retry — should succeed under MOCK_MODE."""
    wav = _make_wav(tmp_path / "retry.wav", duration_s=1.5)
    with wav.open("rb") as f:
        r = client.post("/transcriptions", files={"file": ("retry.wav", f, "audio/wav")})
    job_id = r.json()["job_id"]
    _wait_until_done(client, job_id)

    # Mark as failed manually to exercise the retry path.
    from app.db import get_session, Job
    s = get_session()
    job = s.get(Job, job_id)
    job.status = "failed"
    job.error_message = "simulated"
    s.commit()
    s.close()

    r2 = client.post(f"/transcriptions/{job_id}/retry")
    assert r2.status_code == 202
    final = _wait_until_done(client, job_id)
    assert final["status"] == "done"
    assert final["error_message"] is None


def _wait_until_done(client, job_id: str, timeout_s: float = 5.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/transcriptions/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not complete in {timeout_s}s")
