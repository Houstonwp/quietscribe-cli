from pathlib import Path

import pytest

from quietscribe.errors import UserFacingError
from quietscribe.prompts import chunk_prompt, resolve_prompt


def test_resolve_prompt_accepts_inline_prompt() -> None:
    assert resolve_prompt("  Preserve IBCS and ALM.  ", None) == "Preserve IBCS and ALM."


def test_resolve_prompt_accepts_prompt_file(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Preserve names.", encoding="utf-8")

    assert resolve_prompt(None, prompt_file) == "Preserve names."


def test_resolve_prompt_refuses_inline_and_file(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Preserve names.", encoding="utf-8")

    with pytest.raises(UserFacingError, match="either --prompt or --prompt-file"):
        resolve_prompt("inline", prompt_file)


def test_chunk_prompt_combines_base_prompt_and_prior_context() -> None:
    prompt = chunk_prompt("Preserve product names.", "Earlier transcript text.")

    assert "Preserve product names." in prompt
    assert "Earlier transcript text." in prompt
