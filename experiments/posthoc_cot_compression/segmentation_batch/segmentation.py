from __future__ import annotations

import re


VERSION = "span_preserving_english_boundaries_v1"
TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt)\.", re.I)
DOTTED = re.compile(r"\b(?:[A-Za-z]\.){2,}")
INITIAL = re.compile(r"\b[A-Z]\.(?=\s+[A-Z][\w'-]*)")
INLINE = re.compile(r"\b(?:e\.g|i\.e|vs|No|Fig|Eq|pp)\.", re.I)
DECIMAL = re.compile(r"\d\.\d")
ENUMERATION = re.compile(r"^\s*\d+\.(?=\s+\S)")
# Start from precisely the old boundary candidates, then suppress protected dots.
# Do not introduce additional quote/list splitting in this ablation.
BOUNDARY = re.compile(r'''[.!?]\s+(?=["'(\[]?[A-Za-z0-9])''')
STARTERS = {"The", "This", "That", "These", "Those", "He", "She", "It", "They",
            "Then", "Next", "However", "Therefore", "Thus", "Finally", "Meanwhile"}


def protected_periods(text: str) -> set[int]:
    protected = set()
    for pattern in (TITLE, INLINE, INITIAL, DECIMAL, ENUMERATION):
        for match in pattern.finditer(text):
            protected.update(i for i in range(match.start(), match.end()) if text[i] == ".")
    for match in DOTTED.finditer(text):
        dots = [i for i in range(match.start(), match.end()) if text[i] == "."]
        protected.update(dots[:-1])
        following = re.match(r'''\s+["'(\[]?([A-Za-z]+)''', text[match.end():])
        # Keep initials and abbreviations attached to their continuation. A
        # recognizable sentence starter after the last dot permits a boundary.
        if following and following.group(1) not in STARTERS:
            protected.add(dots[-1])
        else:
            protected.discard(dots[-1])
    return protected


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    offset = 0
    for paragraph in text.splitlines(keepends=True):
        body = paragraph.rstrip("\r\n")
        protected = protected_periods(body)
        start = 0
        boundaries = [match.end() for match in BOUNDARY.finditer(body)
                      if match.start() not in protected]
        for end in boundaries + [len(body)]:
            left, right = start, end
            while left < right and body[left].isspace():
                left += 1
            while right > left and body[right - 1].isspace():
                right -= 1
            if left < right:
                spans.append((offset + left, offset + right))
            start = end
        offset += len(paragraph)
    if re.sub(r"\s+", "", text) != re.sub(
            r"\s+", "", "".join(text[a:b] for a, b in spans)):
        raise AssertionError("Sentence splitting lost or reordered source characters")
    return spans


def split_steps(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]
