from __future__ import annotations

import re
from functools import lru_cache
from unittest.mock import patch

from experiments.posthoc_cot_compression.value_anchor_batch import algorithm as value


VERSION = "old_question_two_subject_value_quotes_v1"
SELECTION_CAP = 125
READBACK_CAP = 128


def compared_subjects(old_question: str) -> tuple[str, str] | None:
    """Read the two named alternatives from the past question, never future labels."""
    question = old_question.strip().rstrip("? ")
    out_of = re.search(r"\bout of (.+) and (.+)$", question, re.I)
    if out_of:
        left, right = out_of.group(1), out_of.group(2)
    elif ", " in question:
        tail = question.split(", ", 1)[1]
        if " or " in tail:
            left, right = tail.rsplit(" or ", 1)
        elif " and " in tail:
            left, right = tail.rsplit(" and ", 1)
        else:
            return None
    else:
        match = re.search(r"^Was (.+) or (.+) born (?:first|earlier|later)$", question, re.I)
        if not match:
            return None
        left, right = match.group(1), match.group(2)
    left, right = left.strip(), right.strip()
    if not left or not right or left.casefold() == right.casefold():
        return None
    return left, right


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)


def subject_match(subject: str, sentence: str) -> bool:
    sentence_tokens = _tokens(sentence)
    variants = [subject]
    # Parentheses in comparison questions often disambiguate a title; the
    # reasoning can use the shorter displayed title instead.
    without_suffix = re.sub(r"\s*\([^()]+\)$", "", subject).strip()
    if without_suffix and without_suffix != subject:
        variants.append(without_suffix)
    for variant in variants:
        subject_tokens = _tokens(variant)
        n = len(subject_tokens)
        if n and any(sentence_tokens[i:i+n] == subject_tokens
                     for i in range(len(sentence_tokens) - n + 1)):
            return True
    return False


def select_memory(old_question: str, reasoning: str, old_answer: str, count_tokens) -> dict:
    """Reserve one sourced value sentence for each past-question subject when feasible."""
    units = value.source_units(reasoning, old_question)
    if not units:
        raise ValueError("Empty source reasoning")
    subjects = compared_subjects(old_question)

    @lru_cache(maxsize=None)
    def render(indices: frozenset[int]) -> str:
        return "\n".join(units[i]["quote"] for i in sorted(indices))

    @lru_cache(maxsize=None)
    def cost(indices: frozenset[int]) -> int:
        return count_tokens(old_question, render(indices), old_answer)

    selected = None
    if subjects:
        candidates = []
        for subject in subjects:
            group = [u for u in units if u["eligible"] and u["numeric_value"] and
                     subject_match(subject, u["text"])]
            candidates.append(group)
        choices = []
        for left in candidates[0]:
            for right in candidates[1]:
                if left["index"] == right["index"]:
                    continue
                indices = frozenset((left["index"], right["index"]))
                if cost(indices) > SELECTION_CAP:
                    continue
                # Prefer source facts with explicit subject/value and enough context;
                # source order is a stable tie breaker. No future answer is examined.
                score = (left["score"] + right["score"] +
                         0.35 * (left["source_marker"] + right["source_marker"]))
                choices.append((score, -cost(indices),
                                -min(indices), -max(indices), indices))
        if choices:
            selected = max(choices)[-1]
    if selected is None:
        # The old complete-value rule handles unsupported question forms and
        # sources where both named facts cannot fit within the fixed budget.
        with patch.object(value, "SELECTION_CAP", SELECTION_CAP), patch.object(
                value, "READBACK_CAP", READBACK_CAP):
            fallback = value.select_pair(reasoning, old_question, old_answer, count_tokens)
        record = fallback["value_quotes_b247"]
        return {"memory_text": record["memory_text"],
                "selected_source_indices": record["selected_source_indices"],
                "both_old_subjects_anchored": False,
                "fallback_to_value_quotes": True,
                "placeholder_incremental_tokens": count_tokens(
                    old_question, record["memory_text"], old_answer)}
    text = render(selected)
    return {"memory_text": text, "selected_source_indices": sorted(selected),
            "both_old_subjects_anchored": True, "fallback_to_value_quotes": False,
            "placeholder_incremental_tokens": cost(selected)}
