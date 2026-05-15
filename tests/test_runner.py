from pathlib import Path
from types import SimpleNamespace

import pytest

from quietscribe.errors import UserFacingError
from quietscribe.output import output_paths
from quietscribe.runner import build_metadata, run_transcription


class _FakeTranscriptions:
    def __init__(self, text: str) -> None:
        self.calls: list[dict[str, object]] = []
        self._text = text

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self._text)


class _FakeAudio:
    def __init__(self, text: str) -> None:
        self.transcriptions = _FakeTranscriptions(text)


class FakeClient:
    def __init__(self, text: str = "Transcript text.") -> None:
        self.audio = _FakeAudio(text)


def test_run_transcription_writes_text_and_json(tmp_path: Path) -> None:
    audio = tmp_path / "input.m4a"
    audio.write_bytes(b"audio")
    out_dir = tmp_path / "outputs"
    client = FakeClient("Hello world.")

    txt_path, json_path = run_transcription(
        client=client,
        input_path=audio,
        out_dir=out_dir,
        prompt="Preserve Houston.",
    )

    assert txt_path.read_text(encoding="utf-8") == "Hello world."
    json_text = json_path.read_text(encoding="utf-8")
    assert '"transcript": "Hello world."' in json_text
    assert '"prompt": "Preserve Houston."' not in json_text
    assert '"prompt_provided": true' in json_text
    call = client.audio.transcriptions.calls[0]
    assert call["model"] == "gpt-4o-transcribe"
    assert call["response_format"] == "json"
    assert call["prompt"] == "Preserve Houston."


def test_run_transcription_refuses_existing_outputs(tmp_path: Path) -> None:
    audio = tmp_path / "input.m4a"
    audio.write_bytes(b"audio")
    out_dir = tmp_path / "outputs"
    txt_path, _ = output_paths(audio, out_dir)
    txt_path.parent.mkdir()
    txt_path.write_text("existing", encoding="utf-8")

    with pytest.raises(UserFacingError, match="Output already exists"):
        run_transcription(client=FakeClient(), input_path=audio, out_dir=out_dir)


def test_build_metadata_includes_minimal_audit_fields(tmp_path: Path) -> None:
    audio = tmp_path / "input.m4a"
    audio.write_bytes(b"audio")

    metadata = build_metadata(
        source_path=audio,
        size_bytes=5,
        model="gpt-4o-transcribe",
        transcript="Hello.",
        request_params={"model": "gpt-4o-transcribe", "response_format": "json"},
        prompt=None,
        chunking={"used": False, "max_upload_bytes": 25_000_000},
    )

    assert metadata["transcript"] == "Hello."
    assert metadata["source"]["name"] == "input.m4a"
    assert metadata["source"]["size_bytes"] == 5
    assert metadata["model"] == "gpt-4o-transcribe"
    assert metadata["request"] == {"model": "gpt-4o-transcribe", "response_format": "json"}
    assert "prompt" not in metadata


def test_build_metadata_redacts_prompt_from_request_params(tmp_path: Path) -> None:
    audio = tmp_path / "input.m4a"
    audio.write_bytes(b"audio")

    metadata = build_metadata(
        source_path=audio,
        size_bytes=5,
        model="gpt-4o-transcribe",
        transcript="Hello.",
        request_params={
            "model": "gpt-4o-transcribe",
            "response_format": "json",
            "prompt": "Private context.",
        },
        prompt="Private context.",
        chunking={"used": False, "max_upload_bytes": 25_000_000},
    )

    assert metadata["request"] == {"model": "gpt-4o-transcribe", "response_format": "json"}
    assert metadata["prompt_provided"] is True
    assert "Private context." not in str(metadata)
