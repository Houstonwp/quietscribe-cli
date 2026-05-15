# quietscribe-cli

Local CLI for transcribing audio files with OpenAI speech-to-text models.

This is the standalone Python CLI split from the QuietScribe macOS app. The macOS app does not depend on this package at runtime.

## Setup

Create `.env` with the standard OpenAI SDK key name:

```dotenv
OPENAI_API_KEY=...
```

Install dependencies:

```bash
uv sync --dev
```

## Transcribe

```bash
uv run quietscribe-transcribe "/path/to/audio.m4a"
```

Outputs are written to `outputs/` by default:

- `<audio-name>.txt`
- `<audio-name>.json`

The text file contains only the raw transcript. The JSON file contains minimal audit metadata, including source file details, model, non-sensitive request parameters, and the transcript. Prompt text is sent to the API when provided, but it is not written to metadata.

Use context for domain names, acronyms, or jargon:

```bash
uv run quietscribe-transcribe "/path/to/audio.m4a" --prompt "Names and acronyms to preserve: ..."
uv run quietscribe-transcribe "/path/to/audio.m4a" --prompt-file context.txt
```

Existing outputs are refused unless `--force` is supplied.

## Tests

```bash
uv run pytest
```

## License

MIT
