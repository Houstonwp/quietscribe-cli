from __future__ import annotations

from pathlib import Path

from .errors import UserFacingError


def resolve_prompt(prompt: str | None, prompt_file: Path | None) -> str | None:
    if prompt and prompt_file:
        raise UserFacingError("Use either --prompt or --prompt-file, not both")
    if prompt_file:
        if not prompt_file.exists():
            raise UserFacingError(f"Prompt file does not exist: {prompt_file}")
        if not prompt_file.is_file():
            raise UserFacingError(f"Prompt path is not a file: {prompt_file}")
        text = prompt_file.read_text(encoding="utf-8").strip()
        return text or None
    if prompt:
        text = prompt.strip()
        return text or None
    return None


def chunk_prompt(base_prompt: str | None, prior_transcript: str | None) -> str | None:
    parts: list[str] = []
    if base_prompt:
        parts.append(base_prompt.strip())
    if prior_transcript:
        tail = prior_transcript.strip()[-2000:]
        if tail:
            parts.append(
                "Previous transcript context for continuity. Do not repeat text unless it is spoken again:\n"
                + tail
            )
    return "\n\n".join(parts) or None
