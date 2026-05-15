from __future__ import annotations

from pathlib import Path
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from .errors import UserFacingError


RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


def make_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise UserFacingError("Missing OPENAI_API_KEY in environment or .env")
    return OpenAI(api_key=api_key)


def extract_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, dict) and isinstance(response.get("text"), str):
        return response["text"]
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text
    if hasattr(response, "model_dump"):
        dumped = response.model_dump()
        if isinstance(dumped, dict) and isinstance(dumped.get("text"), str):
            return dumped["text"]
    raise UserFacingError("OpenAI transcription response did not include text")


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in RETRYABLE_STATUS_CODES
    return False


def transcribe_file(
    client: OpenAI,
    audio_path: Path,
    *,
    model: str,
    prompt: str | None,
    max_attempts: int = 3,
) -> str:
    params: dict[str, Any] = {
        "model": model,
        "response_format": "json",
    }
    if prompt:
        params["prompt"] = prompt

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with audio_path.open("rb") as audio_file:
                response = client.audio.transcriptions.create(file=audio_file, **params)
            return extract_text(response)
        except Exception as exc:  # noqa: BLE001
            if not _is_retryable(exc) or attempt == max_attempts:
                if isinstance(exc, UserFacingError):
                    raise
                raise UserFacingError(f"OpenAI transcription failed: {exc}") from exc
            last_exc = exc
            time.sleep(min(2 ** (attempt - 1), 8))

    raise UserFacingError(f"OpenAI transcription failed: {last_exc}")
