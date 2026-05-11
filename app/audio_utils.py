"""Audio format helpers: probe duration, convert exotic formats to a Whisper-friendly
shape, and chunk long files. All real work is delegated to ffmpeg/ffprobe via subprocess."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import List

# MIME types Whisper accepts directly. Anything else we transcode to wav.
WHISPER_NATIVE_MIME = {
    "audio/wav", "audio/x-wav", "audio/wave",
    "audio/mpeg", "audio/mp3",
    "audio/mp4", "audio/x-m4a", "audio/m4a",
    "audio/flac", "audio/x-flac",
    "audio/webm", "audio/ogg",
}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def probe_duration_seconds(path: Path) -> float:
    """Return audio duration in seconds using ffprobe. Returns 0.0 on failure."""
    if not ffmpeg_available():
        return 0.0
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return float(json.loads(result.stdout)["format"]["duration"])
    except (subprocess.CalledProcessError, KeyError, ValueError, subprocess.TimeoutExpired):
        return 0.0


def needs_conversion(mime_type: str) -> bool:
    return mime_type.lower() not in WHISPER_NATIVE_MIME


def convert_to_wav(src: Path, dst: Path) -> Path:
    """Transcode any input to 16kHz mono WAV — the format Whisper handles best."""
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg not installed; cannot convert audio format")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src),
            "-ac", "1",          # mono
            "-ar", "16000",      # 16 kHz
            "-c:a", "pcm_s16le", # 16-bit PCM
            str(dst),
        ],
        capture_output=True, check=True,
    )
    return dst


def split_into_chunks(src: Path, chunk_seconds: int, out_dir: Path) -> List[Path]:
    """Split a long audio file into ~chunk_seconds segments.

    Uses ffmpeg's segment muxer so cuts are deterministic. For best transcription
    quality you'd snap cuts to silence boundaries (silencedetect filter); this
    simpler version is fine for most content.
    """
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg not installed; cannot split long audio")
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / f"{src.stem}_chunk_%03d.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src),
            "-f", "segment",
            "-segment_time", str(chunk_seconds),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(pattern),
        ],
        capture_output=True, check=True,
    )
    return sorted(out_dir.glob(f"{src.stem}_chunk_*.wav"))
