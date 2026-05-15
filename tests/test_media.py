from pathlib import Path
import shutil
import subprocess

import pytest

from quietscribe.errors import UserFacingError
from quietscribe.media import (
    MediaInfo,
    create_chunks,
    plan_chunks,
    probe_media,
    validate_audio_input,
)


def test_validate_audio_input_accepts_supported_non_empty_file(tmp_path: Path) -> None:
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"not real audio, but validation only checks API-level file requirements")

    result = validate_audio_input(audio)

    assert result.path == audio
    assert result.size_bytes == audio.stat().st_size


def test_validate_audio_input_rejects_unsupported_extension(tmp_path: Path) -> None:
    audio = tmp_path / "note.txt"
    audio.write_text("hello", encoding="utf-8")

    with pytest.raises(UserFacingError, match="Unsupported audio extension"):
        validate_audio_input(audio)


def test_plan_chunks_uses_overlap_stride_for_oversized_media() -> None:
    media = MediaInfo(duration_seconds=100.0, size_bytes=1000, bit_rate=None)

    chunks = plan_chunks(media, max_upload_bytes=250, overlap_seconds=2.0)

    assert len(chunks) > 1
    assert chunks[0].start_seconds == 0.0
    assert chunks[1].start_seconds == pytest.approx(chunks[0].duration_seconds - 2.0)
    assert chunks[-1].start_seconds + chunks[-1].duration_seconds == pytest.approx(100.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg is not installed")
def test_create_chunks_with_ffmpeg(tmp_path: Path) -> None:
    audio = tmp_path / "sample.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:duration=4",
            "-c:a",
            "aac",
            str(audio),
        ],
        check=True,
    )
    media = probe_media(audio)
    plans = plan_chunks(media, max_upload_bytes=max(5000, audio.stat().st_size // 3), overlap_seconds=0.25)

    chunks = create_chunks(audio, tmp_path / "chunks", plans, max_upload_bytes=audio.stat().st_size)

    assert len(chunks) > 1
    assert all(chunk.path.exists() for chunk in chunks)
    assert all(chunk.size_bytes > 0 for chunk in chunks)
