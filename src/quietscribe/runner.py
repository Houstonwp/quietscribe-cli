from __future__ import annotations

from pathlib import Path
import shutil
import uuid

from openai import OpenAI

from .media import (
    MAX_UPLOAD_BYTES,
    ChunkFile,
    create_chunks,
    plan_chunks,
    probe_media,
    validate_audio_input,
)
from .openai_client import transcribe_file
from .output import output_paths, refuse_existing, utc_now_iso, write_outputs
from .prompts import chunk_prompt, resolve_prompt
from .stitch import stitch_transcripts


DEFAULT_MODEL = "gpt-4o-transcribe"


def build_metadata(
    *,
    source_path: Path,
    size_bytes: int,
    model: str,
    transcript: str,
    request_params: dict[str, object],
    prompt: str | None,
    chunking: dict[str, object],
) -> dict[str, object]:
    persisted_request_params = {
        key: value for key, value in request_params.items() if key != "prompt"
    }
    metadata: dict[str, object] = {
        "transcript": transcript,
        "source": {
            "path": str(source_path.resolve()),
            "name": source_path.name,
            "size_bytes": size_bytes,
        },
        "model": model,
        "created_at": utc_now_iso(),
        "request": persisted_request_params,
        "chunking": chunking,
    }
    if prompt:
        metadata["prompt_provided"] = True
    return metadata


def run_transcription(
    *,
    client: OpenAI,
    input_path: Path,
    out_dir: Path,
    model: str = DEFAULT_MODEL,
    prompt: str | None = None,
    prompt_file: Path | None = None,
    force: bool = False,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[Path, Path]:
    audio = validate_audio_input(input_path)
    resolved_prompt = resolve_prompt(prompt, prompt_file)
    txt_path, json_path = output_paths(audio.path, out_dir)
    refuse_existing([txt_path, json_path], force=force)

    request_params: dict[str, object] = {
        "model": model,
        "response_format": "json",
    }
    if resolved_prompt:
        request_params["prompt"] = resolved_prompt

    chunking: dict[str, object] = {
        "used": False,
        "max_upload_bytes": max_upload_bytes,
    }
    chunk_dir: Path | None = None
    chunks: list[ChunkFile] = []

    try:
        if audio.size_bytes <= max_upload_bytes:
            transcript = transcribe_file(
                client,
                audio.path,
                model=model,
                prompt=resolved_prompt,
            )
        else:
            media = probe_media(audio.path)
            plans = plan_chunks(media, max_upload_bytes=max_upload_bytes)
            chunk_dir = out_dir / ".chunks" / f"{audio.path.stem}-{uuid.uuid4().hex[:12]}"
            chunks = create_chunks(
                audio.path,
                chunk_dir,
                plans,
                max_upload_bytes=max_upload_bytes,
            )
            chunk_texts: list[str] = []
            for chunk in chunks:
                prompt_for_chunk = chunk_prompt(resolved_prompt, stitch_transcripts(chunk_texts))
                chunk_texts.append(
                    transcribe_file(
                        client,
                        chunk.path,
                        model=model,
                        prompt=prompt_for_chunk,
                    )
                )
            transcript = stitch_transcripts(chunk_texts)
            chunking = {
                "used": True,
                "max_upload_bytes": max_upload_bytes,
                "strategy": "ffmpeg_duration_split_with_overlap",
                "overlap_seconds": 2.0,
                "chunks": [
                    {
                        "index": chunk.index,
                        "start_seconds": chunk.start_seconds,
                        "duration_seconds": chunk.duration_seconds,
                        "size_bytes": chunk.size_bytes,
                    }
                    for chunk in chunks
                ],
                "media": {
                    "duration_seconds": media.duration_seconds,
                    "bit_rate": media.bit_rate,
                },
            }

        metadata = build_metadata(
            source_path=audio.path,
            size_bytes=audio.size_bytes,
            model=model,
            transcript=transcript,
            request_params=request_params,
            prompt=resolved_prompt,
            chunking=chunking,
        )
        write_outputs(txt_path, json_path, transcript, metadata)
    except Exception:
        raise
    else:
        if chunk_dir and chunk_dir.exists():
            shutil.rmtree(chunk_dir)

    return txt_path, json_path
