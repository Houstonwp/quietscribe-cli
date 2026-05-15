from __future__ import annotations

import re


_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _word_tokens(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0).casefold(), match.start(), match.end()) for match in _WORD_RE.finditer(text)]


def trim_overlapping_prefix(previous: str, next_text: str, *, min_words: int = 3) -> str:
    previous_tokens = _word_tokens(previous)
    next_tokens = _word_tokens(next_text)
    max_words = min(len(previous_tokens), len(next_tokens), 80)

    for count in range(max_words, min_words - 1, -1):
        previous_tail = [token[0] for token in previous_tokens[-count:]]
        next_head = [token[0] for token in next_tokens[:count]]
        if previous_tail == next_head:
            cut_at = next_tokens[count - 1][2]
            return next_text[cut_at:].lstrip(" \t\r\n,.;:!?-")

    return next_text


def stitch_transcripts(parts: list[str]) -> str:
    cleaned = [part.strip() for part in parts if part and part.strip()]
    if not cleaned:
        return ""

    stitched = cleaned[0]
    for part in cleaned[1:]:
        addition = trim_overlapping_prefix(stitched, part)
        if not addition:
            continue
        separator = "" if stitched.endswith((" ", "\n")) else " "
        stitched = stitched + separator + addition.lstrip()

    return stitched.strip()
