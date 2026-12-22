from __future__ import annotations

import random
import re

from experiments.posthoc_cot_compression.io_utils import digest


MAX_STEPS = 3
MAX_STEP_CHARS = 900
RANDOM_DRAWS = 100
SEED = 20261008


def split_steps(reasoning: str) -> list[str]:
    """Segment the model's prose without deleting any non-whitespace content."""
    pieces = []
    for paragraph in reasoning.splitlines():
        if not paragraph.strip():
            continue
        # Preserve punctuation; split only at ordinary sentence boundaries.
        for sentence in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Za-z0-9])", paragraph.strip()):
            sentence = sentence.strip()
            if sentence:
                pieces.append(sentence)
    return pieces


def step_score(step: str, later_text: str) -> float:
    """A frozen, label-free proxy for an evidenced intermediate conclusion."""
    lower = step.lower().lstrip(" -*0123456789.)")
    score = 0.0
    if re.search(r"\b(?:so|therefore|thus|hence|this means|we conclude)\b", lower):
        score += 3.0
    if re.search(r"\b(?:from|according to|looking at|paragraph)\b", lower):
        score += 1.3
    if re.search(r"\[\d+\]", step):
        score += 0.9
    if re.search(r"\b(?:is|was|are|were|became|founded|located|conquered)\b", lower):
        score += 0.8
    if re.search(r"\b(?:wait|maybe|perhaps|however|let me check|but the question)\b", lower):
        score -= 1.7
    if re.search(r"\b(?:the question is|we need to|i need to|let's break|first, let's parse)\b", lower):
        score -= 2.5
    if "?" in step:
        score -= 1.0
    # Reward a small number of content words reused later in this completed trace.
    words = {w.lower() for w in re.findall(r"\b[A-Za-z][A-Za-z-]{4,}\b", step)}
    stop = {"paragraph", "question", "answer", "which", "therefore", "about", "since",
            "there", "their", "would", "could", "these", "those", "first", "then"}
    reused = sum(bool(re.search(r"\b" + re.escape(w) + r"\b", later_text, re.I))
                 for w in words - stop)
    score += min(1.2, 0.2 * reused)
    # Avoid long context recitations monopolizing the same character budget.
    score -= max(0, len(step) - 240) / 160
    return score


def _content_words(step: str) -> set[str]:
    stop = {"paragraph", "question", "answer", "which", "therefore", "about", "since",
            "there", "their", "would", "could", "these", "those", "first", "then",
            "from", "what", "with", "that", "this", "them", "each"}
    return {word.lower() for word in re.findall(r"\b[A-Za-z][A-Za-z-]{3,}\b", step)} - stop


def _redundancy(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def choose_steps(case_id: str, reasoning: str) -> dict:
    steps = split_steps(reasoning)
    if not steps:
        raise ValueError(f"Empty reasoning: {case_id}")
    scored = [(i, step_score(step, " ".join(steps[i + 1:]))) for i, step in enumerate(steps)]
    selected, used_chars = [], 0
    words = [_content_words(step) for step in steps]
    while len(selected) < min(MAX_STEPS, len(steps)):
        choices = []
        for index, base_score in scored:
            if index in selected:
                continue
            if selected and used_chars + len(steps[index]) > MAX_STEP_CHARS:
                continue
            overlap = max((_redundancy(words[index], words[chosen])
                           for chosen in selected), default=0.0)
            choices.append((base_score - 4.0 * overlap, index))
        if not choices:
            break
        _, index = max(choices, key=lambda pair: (pair[0], -pair[1]))
        size = len(steps[index])
        selected.append(index)
        used_chars += size
    if not selected:
        selected = [min(range(len(steps)), key=lambda i: len(steps[i]))]
    selected.sort()

    rng = random.Random(int(digest({"id": case_id, "seed": SEED})[:16], 16))
    target_lengths = sorted(len(steps[i]) for i in selected)
    candidates = []
    for _ in range(RANDOM_DRAWS):
        drawn = sorted(rng.sample(range(len(steps)), len(selected)))
        lengths = sorted(len(steps[i]) for i in drawn)
        mismatch = sum(abs(a - b) for a, b in zip(lengths, target_lengths))
        candidates.append((mismatch, drawn))
    random_indices = min(candidates, key=lambda item: item[0])[1]
    return {"steps": steps, "scores": [score for _, score in scored],
            "selected_indices": selected, "random_indices": random_indices,
            "selected_chars": sum(len(steps[i]) for i in selected),
            "random_chars": sum(len(steps[i]) for i in random_indices),
            "selected_reasoning": "\n".join(steps[i] for i in selected),
            "random_reasoning": "\n".join(steps[i] for i in random_indices),
            "uniform_reasoning": reasoning}
