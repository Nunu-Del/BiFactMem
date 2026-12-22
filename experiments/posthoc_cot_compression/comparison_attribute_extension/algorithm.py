"""Query-independent future memory for explicit two-subject attributes.

Only the past question, past answer, and completed source CoT enter selection.
The old numeric branch algorithm is used verbatim outside explicit family and
nationality comparisons, so this version can be applied to both datasets.
"""
from __future__ import annotations

import re
from functools import lru_cache

from experiments.posthoc_cot_compression.comparison_attribute_extension.scan_train import (
    FAMILY_PATTERNS, NATIONALITY,
)
from experiments.posthoc_cot_compression.value_anchor_batch import algorithm as value
from experiments.posthoc_cot_compression.wiki_comparison_branch_balance import algorithm as old


VERSION = "old_question_attribute_pair_quotes_v1"
SELECTION_CAP = old.SELECTION_CAP
READBACK_CAP = old.READBACK_CAP


def attribute_kind(question: str) -> str | None:
    q = question.casefold()
    if re.search(r"\bfamil(?:y|ies)\b", q):
        return "botanical_family"
    if re.search(r"\b(?:same country|same nationality|which nationality|what nationality)\b", q):
        return "nationality"
    return None


def compared_subjects(question: str) -> tuple[str, str] | None:
    original = old.compared_subjects(question)
    if original:
        return original
    q = question.strip().rstrip("? ")
    q = re.sub(r"^(?:are|were|do|did|does|is|was)\s+", "", q, flags=re.I)
    q = re.sub(r"^(?:(?:both|the)\s+)*(?:(?:flowering\s+)?plants?|genuses|genera|"
               r"filmmakers|film makers|directors|bands|singers)\s+", "", q, flags=re.I)
    if " and " in q:
        left, right = q.split(" and ", 1)
    elif " or " in q:
        left, right = q.split(" or ", 1)
    else:
        return None
    right = re.split(
        r"\s+(?:in|from|of|come|have|share|belong|are|were|is|was|both|"
        r"same|different|separate|citizens|belonged|coming|part|originate|"
        r"based|nationals|genus|directors|tennis|a|the)\b|[,;]",
        right, maxsplit=1, flags=re.I)[0]
    left = re.sub(r"^(?:(?:both|the|a|an)\s+)*(?:(?:flowering\s+)?plants?|"
                  r"genus|genera|genuses|filmmakers|film makers|directors|bands|singers)\s+",
                  "", left, flags=re.I)
    right = re.sub(r"\s+(?:plants?|genera|genuses)$", "", right, flags=re.I)
    left, right = left.strip(" '\""), right.strip(" '\"")
    if not left or not right or left.casefold() == right.casefold():
        return None
    return left, right


def explicit_values(text: str, kind: str) -> set[str]:
    if kind == "botanical_family":
        return {m.group(1).casefold() for pattern in FAMILY_PATTERNS
                for m in pattern.finditer(text)}
    return {m.group(1).casefold() for m in NATIONALITY.finditer(text)}


def select_memory(old_question: str, reasoning: str, old_answer: str, count_tokens) -> dict:
    kind = attribute_kind(old_question)
    if kind is None:
        result = old.select_memory(old_question, reasoning, old_answer, count_tokens)
        return {**result, "attribute_rule_applied": False, "attribute_kind": None}
    subjects = compared_subjects(old_question)
    if subjects:
        units = value.source_units(reasoning, old_question)

        @lru_cache(maxsize=None)
        def render(indices: frozenset[int]) -> str:
            return "\n".join(units[i]["quote"] for i in sorted(indices))

        @lru_cache(maxsize=None)
        def cost(indices: frozenset[int]) -> int:
            return count_tokens(old_question, render(indices), old_answer)

        groups = []
        for subject in subjects:
            group = []
            for unit in units:
                text = unit["text"]
                if (len(text) > 350 or "?" in text or
                        not old.subject_match(subject, text)):
                    continue
                values = explicit_values(text, kind)
                if len(values) == 1:
                    group.append(unit)
            groups.append(group)
        options = []
        for left in groups[0]:
            for right in groups[1]:
                if left["index"] == right["index"]:
                    continue
                indices = frozenset((left["index"], right["index"]))
                if cost(indices) > SELECTION_CAP:
                    continue
                score = left["score"] + right["score"]
                score += 0.5 * (left["source_marker"] + right["source_marker"])
                options.append((score, -cost(indices),
                                -min(indices), -max(indices), indices))
        if options:
            chosen = max(options)[-1]
            return {"memory_text": render(chosen),
                    "selected_source_indices": sorted(chosen),
                    "both_old_subjects_anchored": True,
                    "fallback_to_value_quotes": False,
                    "attribute_rule_applied": True,
                    "attribute_kind": kind,
                    "placeholder_incremental_tokens": cost(chosen)}
    result = old.select_memory(old_question, reasoning, old_answer, count_tokens)
    return {**result, "attribute_rule_applied": False,
            "attribute_kind": kind, "attribute_fallback": True}
