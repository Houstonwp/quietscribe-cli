from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess

from .errors import UserFacingError


SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".wav",
    ".webm",
}

MAX_UPLOAD_BYTES = 25_000_000
TARGET_CHUNK_RATIO = 0.88
DEFAULT_OVERLAP_SECONDS = 2.0


@dataclass(frozen=True)
class AudioInput:
    path: Path
    size_bytes: int


@dataclass(frozen=True)
class MediaInfo:
    duration_seconds: float
    size_bytes: int
    bit_rate: int | None


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    start_seconds: float
    duration_seconds: float


@dataclass(frozen=True)
class ChunkFile:
    index: int
    path: Path
    start_seconds: float
    duration_seconds: float
    size_bytes: int


def validate_audio_input(path: Path) -> AudioInput:
    if not path.exists():
        raise UserFacingError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise UserFacingError(f"Input path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise UserFacingError(f"Unsupported audio extension '{path.suffix}'. Supported: {allowed}")

    size = path.stat().st_size
    if size <= 0:
        raise UserFacingError(f"Input file is empty: {path}")

    return AudioInput(path=path, size_bytes=size)


def ensure_chunking_tools() -> None:
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        tools = ", ".join(missing)
        raise UserFacingError(
            f"Chunking requires {tools}. Install with Homebrew: brew install ffmpeg"
        )


def probe_media(path: Path) -> MediaInfo:
    ensure_chunking_tools()
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size,bit_rate",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "ffprobe failed"
        raise UserFacingError(f"Could not inspect oversized audio file: {detail}")

    try:
        format_info = json.loads(result.stdout)["format"]
        duration = float(format_info["duration"])
        size = int(format_info.get("size") or path.stat().st_size)
        bit_rate_raw = format_info.get("bit_rate")
        bit_rate = int(bit_rate_raw) if bit_rate_raw else None
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise UserFacingError(f"Could not read media duration from ffprobe output: {exc}") from exc

    if duration <= 0:
        raise UserFacingError("Oversized audio file has no readable duration")
    if size <= 0:
        raise UserFacingError("Oversized audio file has no readable size")

    return MediaInfo(duration_seconds=duration, size_bytes=size, bit_rate=bit_rate)


def plan_chunks(
    media: MediaInfo,
    *,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
) -> list[ChunkPlan]:
    if media.size_bytes <= max_upload_bytes:
        return [ChunkPlan(index=0, start_seconds=0.0, duration_seconds=media.duration_seconds)]

    if overlap_seconds < 0:
        raise ValueError("overlap_seconds must be non-negative")

    target_bytes = max_upload_bytes * TARGET_CHUNK_RATIO
    chunk_duration = media.duration_seconds * target_bytes / media.size_bytes
    if chunk_duration <= overlap_seconds:
        chunk_duration = overlap_seconds + 1.0

    stride = max(1.0, chunk_duration - overlap_seconds)
    chunks: list[ChunkPlan] = []
    start = 0.0
    index = 0
    while start < media.duration_seconds:
        duration = min(chunk_duration, media.duration_seconds - start)
        chunks.append(
            ChunkPlan(
                index=index,
                start_seconds=round(start, 3),
                duration_seconds=round(duration, 3),
            )
        )
        if start + duration >= media.duration_seconds:
            break
        start += stride
        index += 1

    return chunks


def create_chunks(
    input_path: Path,
    chunk_dir: Path,
    plans: list[ChunkPlan],
    *,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> list[ChunkFile]:
    ensure_chunking_tools()
    chunk_dir.mkdir(parents=True, exist_ok=True)
    suffix = input_path.suffix.lower()
    chunks: list[ChunkFile] = []

    for plan in plans:
        chunk_path = chunk_dir / f"chunk-{plan.index:04d}{suffix}"
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{plan.start_seconds:.3f}",
                "-t",
                f"{plan.duration_seconds:.3f}",
                "-i",
                str(input_path),
                "-map",
                "0:a:0",
                "-vn",
                "-c",
                "copy",
                str(chunk_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or "ffmpeg failed"
            raise UserFacingError(f"Could not create audio chunk {plan.index}: {detail}")

        size = chunk_path.stat().st_size
        if size <= 0:
            raise UserFacingError(f"Audio chunk {plan.index} is empty")
        if size > max_upload_bytes:
            raise UserFacingError(
                f"Audio chunk {plan.index} is still over the upload limit "
                f"({size} bytes > {max_upload_bytes} bytes)"
            )

        chunks.append(
            ChunkFile(
                index=plan.index,
                path=chunk_path,
                start_seconds=plan.start_seconds,
                duration_seconds=plan.duration_seconds,
                size_bytes=size,
            )
        )

    return chunks
