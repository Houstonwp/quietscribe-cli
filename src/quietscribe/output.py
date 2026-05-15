from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

from .errors import UserFacingError


def output_paths(input_path: Path, out_dir: Path) -> tuple[Path, Path]:
    stem = input_path.stem
    return out_dir / f"{stem}.txt", out_dir / f"{stem}.json"


def refuse_existing(paths: list[Path], *, force: bool) -> None:
    if force:
        return
    existing = [path for path in paths if path.exists()]
    if existing:
        rendered = ", ".join(str(path) for path in existing)
        raise UserFacingError(f"Output already exists: {rendered}. Use --force to overwrite.")


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_outputs(txt_path: Path, json_path: Path, transcript: str, metadata: dict[str, Any]) -> None:
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_tmp = txt_path.with_suffix(txt_path.suffix + ".tmp")
    json_tmp = json_path.with_suffix(json_path.suffix + ".tmp")

    txt_tmp.write_text(transcript, encoding="utf-8")
    json_tmp.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )

    txt_tmp.replace(txt_path)
    json_tmp.replace(json_path)
