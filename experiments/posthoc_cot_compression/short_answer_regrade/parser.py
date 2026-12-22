from __future__ import annotations

import re


VERSION = "extra_open_answer_tag_as_terminator_v1"


def parse_short_answer_v2(raw: str) -> tuple[str, bool]:
    """Original short-answer rules plus one trailing opening-tag terminator."""
    closed = "</answer>" in raw
    text = raw.strip()
    if text.startswith("<answer>"):
        text = text[len("<answer>"):].strip()
    text = re.split(r"<answer>|</answer>|</think>|<\|", text, maxsplit=1)[0].strip()
    if not text or "<" in text or "\n" in text or len(text) > 160:
        return "", closed
    return text, closed
