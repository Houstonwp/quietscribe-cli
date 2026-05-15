from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import UserFacingError
from .openai_client import make_client
from .runner import DEFAULT_MODEL, run_transcription


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe an audio file with OpenAI.")
    parser.add_argument("audio_file", type=Path, help="Path to an audio file to transcribe")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI transcription model. Default: {DEFAULT_MODEL}")
    parser.add_argument("--prompt", help="Optional transcription context prompt")
    parser.add_argument("--prompt-file", type=Path, help="Optional file containing transcription context")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory. Default: outputs")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        client = make_client()
        txt_path, json_path = run_transcription(
            client=client,
            input_path=args.audio_file,
            out_dir=args.out_dir,
            model=args.model,
            prompt=args.prompt,
            prompt_file=args.prompt_file,
            force=args.force,
        )
    except UserFacingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {txt_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
