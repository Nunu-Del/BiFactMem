"""Select source-grounded comparison facts before choosing their expression.

Only the completed past question, answer, reasoning, and an output budget enter
this module. A caller may supply a model rewrite callback. The callback never
receives evaluation questions or answers. All token counts are supplied by the
caller and must measure the full VTC reader prompt against its no-memory prompt.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from itertools import product
from typing import Callable

from experiments.posthoc_cot_compression.comparison_attribute_extension import algorithm as attr
from experiments.posthoc_cot_compression.contextual_fallback import algorithm as contextual
from experiments.posthoc_cot_compression.value_anchor_batch import algorithm as value
from experiments.posthoc_cot_compression.wiki_comparison_branch_balance import algorithm as branch


VERSION = "vtc_adaptive_v2_1_source_only_v1"
BUDGETS = (64, 128, 192, 256)
MAX_CANDIDATES_PER_SIDE = 4
MAX_CORE_PAIRS = MAX_CANDIDATES_PER_SIDE ** 2
MAX_REWRITE_CALLS = 4
_CITATION = re.compile(r"\[\s*\d+\s*\]")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_MONTH = re.compile(r"\b(?:January|February|March|April|May|June|July|August|"
                    r"September|October|November|December)\b", re.I)
_NEGATION = re.compile(r"\b(?:not|no|never|without|neither|nor|cannot)\b|n['’]t\b", re.I)
_QUALIFIER = re.compile(r"\b(?:about|around|approximately|roughly|circa|almost|"
                        r"at least|at most|more than|less than|up to|over|under|"
                        r"before|after|between|"
                        r"earlier|later|possibly|probably|reportedly)\b", re.I)
_RELATIONS = {
    "birth": re.compile(r"\b(?:born|birth)\b", re.I),
    "death": re.compile(r"\b(?:died|death)\b", re.I),
    "publish": re.compile(r"\b(?:publish(?:ed|ing|ment|ation)?|publication)\b", re.I),
    "release": re.compile(r"\b(?:releas(?:ed|e|ing))\b", re.I),
    "found": re.compile(r"\b(?:found(?:ed|ation)?|form(?:ed|ation)?|establish(?:ed|ment)?)\b", re.I),
    "nationality": re.compile(r"\b(?:nationality|national|citizenship|citizen)\b", re.I),
    "family": re.compile(r"\b(?:famil(?:y|ies)|genus|genera)\b", re.I),
    "species": re.compile(r"\b(?:species)\b", re.I),
}
_COMMON = {"a", "an", "the", "is", "was", "are", "were", "in", "on", "of", "to",
           "at", "from", "and", "by", "for", "date", "year", "years", "number"}


def _without_citations(text: str) -> str:
    return _CITATION.sub("", text)


def _numbers(text: str) -> Counter[str]:
    return Counter(_NUMBER.findall(_without_citations(text)))


def _months(text: str) -> Counter[str]:
    return Counter(x.casefold() for x in _MONTH.findall(text))


def _relations(text: str) -> set[str]:
    return {name for name, pattern in _RELATIONS.items() if pattern.search(text)}


def _literals(pattern: re.Pattern, text: str) -> Counter[str]:
    return Counter(m.group().casefold() for m in pattern.finditer(text))


def _source_candidate(unit: dict, subject: str, other: str, kind: str | None) -> bool:
    text = unit["text"]
    if "?" in text or value.LOW_VALUE.search(text) or branch.subject_match(other, text):
        return False
    if not branch.subject_match(subject, text):
        return False
    if kind:
        return len(text) <= 350 and len(attr.explicit_values(text, kind)) == 1
    # V1's eligible/numeric/subject gates are retained, but a paragraph marker
    # by itself is not accepted as a factual number.
    return bool(unit["eligible"] and unit["numeric_value"] and _numbers(text))


def _trimmed(unit: dict) -> tuple[str, list[int]] | None:
    text = unit["text"]
    offset = 0
    while True:
        prefix = next((m for pat in value.PREFIXES
                       if (m := pat.match(text[offset:]))), None)
        if prefix is None:
            break
        offset += prefix.end()
    trimmed = text[offset:].strip()
    if not offset or not trimmed or trimmed == text:
        return None
    start = unit["span"][0] + offset + len(text[offset:]) - len(text[offset:].lstrip())
    return trimmed, [start, start + len(trimmed)]


def _structured(unit: dict, subject: str, kind: str | None) -> str | None:
    fields = unit["fields"]
    if fields and (not subject or branch.subject_match(subject, fields["subject"])):
        return f"{fields['subject']}: {fields['relation']} {fields['object']}"
    if kind:
        values = attr.explicit_values(unit["text"], kind)
        if len(values) == 1:
            found = re.search(re.escape(next(iter(values))), unit["text"], re.I)
            if found:
                label = "family" if kind == "botanical_family" else "nationality"
                return f"{subject}: {label} {found.group()}"
    return None


def _check_rewrite(source: str, text: str, subject: str, other: str,
                   kind: str | None, fields: dict | None) -> tuple[bool, str]:
    """Conservative lexical gate; accepted does not mean semantic entailment."""
    text = text.strip()
    if not text or "\n" in text or len(text) > 1000 or "<" in text or ">" in text:
        return False, "malformed_rewrite"
    if not branch.subject_match(subject, text) or branch.subject_match(other, text):
        return False, "subject_binding"
    # A repeated year in one quoted sentence and its explanation may be
    # expressed once. Every distinct year must remain; none may be invented.
    source_nums = set(_numbers(source))
    target_nums = set(_numbers(text))
    if target_nums != source_nums:
        return False, "number_changed_or_omitted"
    if set(_months(source)) != set(_months(text)):
        return False, "month_changed_or_omitted"
    for pattern, name in ((_NEGATION, "negation"), (_QUALIFIER, "qualifier")):
        if _literals(pattern, source) != _literals(pattern, text):
            return False, f"{name}_changed_or_omitted"
    source_rel = _relations(source)
    target_rel = _relations(text)
    if source_rel != target_rel:
        return False, "relation_changed_or_omitted"
    if kind:
        expected = attr.explicit_values(source, kind)
        if len(expected) != 1 or next(iter(expected)) not in text.casefold():
            return False, "attribute_changed_or_omitted"
    # Constrain new content words to words already present in the cited source
    # and established forms of that same relation. This prevents obvious new
    # facts while allowing e.g. "born" -> "birth".
    source_words = {x.casefold() for x in _WORD.findall(source)}
    target_words = {x.casefold() for x in _WORD.findall(text)}
    if fields:
        obj = fields["object"]
        # For a nonnumeric object, the content words carry the value itself.
        # For a numeric object, keep any additional named entity in that
        # object; dates and numerals have already been checked above.
        if not _numbers(obj) and not _months(obj) and not kind:
            object_words = {x.casefold() for x in _WORD.findall(obj)
                            if len(x) >= 4 and x.casefold() not in _COMMON}
        else:
            object_words = {x.group().casefold() for x in value.PROPER.finditer(obj)
                            if x.group().casefold() not in _COMMON}
        if object_words - target_words:
            return False, "object_changed_or_omitted"
    relation_words = {"birth", "born"} if "birth" in source_rel else set()
    relation_words |= {"death", "died"} if "death" in source_rel else set()
    relation_words |= {"publication", "published", "publish"} if "publish" in source_rel else set()
    relation_words |= {"release", "released"} if "release" in source_rel else set()
    if target_words - source_words - relation_words - _COMMON:
        return False, "unsupported_new_words"
    return True, "lexically_checked"


def _entry(unit: dict, side: str, subject: str, text: str, representation: str,
           source_span: list[int], check: str) -> dict:
    return {"side": side, "subject": subject, "source_index": unit["index"],
            "source_span": list(unit["span"]), "expression_source_span": source_span,
            "source_text": unit["text"], "representation": representation,
            "text": text, "validation": check,
            "score": unit["score"], "relation_kind": unit["relation_kind"]}


def _render(entries: list[dict]) -> str:
    return "\n".join(entry["text"] for entry in entries)


def _new_record(*, budget: int, cap: int, empty_cost: int, status: str,
                core: list[dict], supplements: list[dict], attempts: list[dict],
                cost: int, subjects: tuple[str, str] | None) -> dict:
    selected = core + supplements
    coverage = "both" if len(core) == 2 else "single" if core else "none"
    no_memory = not selected
    return {"version": VERSION, "budget": budget, "selection_cap": cap,
            "selection_status": status, "coverage_status": coverage,
            "memory_text": _render(selected), "core_facts": core,
            "supplement_facts": supplements, "rewrite_attempts": attempts,
            "rewrite_model_calls": sum(a.get("called", False) for a in attempts),
            "source_spans": [e["source_span"] for e in selected],
            "selected_source_indices": [e["source_index"] for e in selected],
            "old_subjects": list(subjects) if subjects else None,
            "both_old_subjects_anchored": coverage == "both",
            "use_no_memory_prompt": no_memory,
            "placeholder_incremental_tokens": 0 if no_memory else cost,
            "empty_wrapper_incremental_tokens": empty_cost,
            "budget_utilization": 0 if no_memory else cost / budget,
            "semantic_entailment_verified": False}


def select_memory(old_question: str, reasoning: str, old_answer: str,
                  count_tokens: Callable[[str, str, str], int], *, budget: int,
                  use_attribute: bool = False, rewrite=None) -> dict:
    """Build one memory for both unseen future questions at a VTC token cap.

    `rewrite(source_text, *, subject, relation_hint, side, budget)` may return
    plain text or a dict with a `text` field. Its outputs are checked against
    the selected source sentence, then checked within the full reader wrapper.
    A failed memory uses the true no-memory readback prompt and stays in the
    evaluation denominator. This selector never sees future questions.
    """
    if not isinstance(budget, int) or budget < 4:
        raise ValueError("budget must be an integer of at least four")
    cap = budget - 3
    attempts: list[dict] = []

    @lru_cache(maxsize=None)
    def cost(text: str) -> int:
        return count_tokens(old_question, text, old_answer)

    empty_cost = cost("")
    if empty_cost < 0:
        raise ValueError("Negative incremental reader prompt cost")
    if empty_cost > cap:
        return _new_record(budget=budget, cap=cap, empty_cost=empty_cost,
                           status="wrapper_exceeds_placeholder_cap", core=[],
                           supplements=[], attempts=attempts, cost=0, subjects=None)

    units = value.source_units(reasoning, old_question)
    kind = attr.attribute_kind(old_question) if use_attribute else None
    subjects = attr.compared_subjects(old_question) if kind else branch.compared_subjects(old_question)
    if not units or not subjects:
        return _new_record(budget=budget, cap=cap, empty_cost=empty_cost,
                           status="no_core_fact_fits", core=[], supplements=[],
                           attempts=attempts, cost=0, subjects=subjects)

    groups = []
    for side, subject in enumerate(subjects):
        other = subjects[1-side]
        eligible = [u for u in units if _source_candidate(u, subject, other, kind)]
        extra_citation = 0.5 if kind else 0.35
        eligible.sort(key=lambda u: (u["score"] + extra_citation*u["source_marker"],
                                     -u["index"]), reverse=True)
        groups.append(eligible[:MAX_CANDIDATES_PER_SIDE])

    # The V1 candidate ranking is established before any output-budget check.
    pair_choices = []
    for left, right in product(*groups):
        if left["index"] == right["index"]:
            continue
        marker_bonus = 0.5 if kind else 0.35
        pair_choices.append((left["score"] + right["score"] +
                             marker_bonus*(left["source_marker"] + right["source_marker"]),
                             -min(left["index"], right["index"]),
                             -max(left["index"], right["index"]), left, right))
    pair_choices.sort(key=lambda x: x[:3], reverse=True)

    variants_cache: dict[tuple[int, str], list[dict]] = {}
    rewrite_calls = 0

    def variants(unit: dict, side: str, max_rank: int) -> list[dict]:
        nonlocal rewrite_calls
        key = unit["index"], side
        if key not in variants_cache:
            variants_cache[key] = []
        found = variants_cache[key]
        subject = (subjects[0] if side == "left" else subjects[1] if side == "right"
                   else unit["fields"]["subject"] if unit["fields"] else "")
        other = subjects[1] if side == "left" else subjects[0] if side == "right" else ""
        if len(found) == 0:
            found.append(_entry(unit, side, subject, unit["quote"], "whole",
                                list(unit["span"]), "exact_source_sentence"))
        if max_rank >= 1 and not any(x.get("representation") == "trim" for x in found):
            trimmed = _trimmed(unit)
            if trimmed and (not subject or branch.subject_match(subject, trimmed[0])) and not branch.subject_match(other, trimmed[0]):
                found.append(_entry(unit, side, subject, trimmed[0], "trim",
                                    trimmed[1], "exact_source_span"))
        if max_rank >= 2 and rewrite is not None and not any(
                x.get("_rewrite_considered") for x in found):
            # The marker belongs to the local cache only; never return it as a
            # selected fact. A rejected rewrite must not trigger another call.
            found.append({"_rewrite_considered": True})
            if rewrite_calls >= MAX_REWRITE_CALLS or (side == "context" and not subject):
                attempts.append({"source_index": unit["index"], "side": side,
                                 "source_span": list(unit["span"]), "proposal": "",
                                 "accepted": False, "called": False,
                                 "validation": "rewrite_call_cap_or_missing_context_subject"})
            else:
                relation_hint = unit["fields"]["relation"] if unit["fields"] else kind or old_question
                rewrite_calls += 1
                response = rewrite(unit["text"], subject=subject, relation_hint=relation_hint,
                                   side=side, budget=budget)
                proposal = response.get("text", "") if isinstance(response, dict) else response
                proposal = proposal.strip() if isinstance(proposal, str) else ""
                valid, reason = _check_rewrite(unit["text"], proposal, subject, other,
                                               kind if side != "context" else None,
                                               unit["fields"])
                attempts.append({"source_index": unit["index"], "side": side,
                                 "source_span": list(unit["span"]), "proposal": proposal,
                                 "accepted": valid, "called": True, "validation": reason,
                                 "rewrite_info": {k: v for k, v in response.items() if k != "text"}
                                 if isinstance(response, dict) else None})
                if valid:
                    found.append(_entry(unit, side, subject, proposal, "rewrite",
                                        list(unit["span"]), reason))
        if max_rank >= 3 and not any(x["representation"] == "structured" for x in found if "representation" in x):
            structured = _structured(unit, subject, kind)
            if structured:
                valid, reason = _check_rewrite(unit["text"], structured, subject,
                                               other, kind, unit["fields"])
                if valid:
                    found.append(_entry(unit, side, subject, structured, "structured",
                                        list(unit["span"]), reason))
        return [x for x in found if x.get("representation") and
                {"whole": 0, "trim": 1, "rewrite": 2, "structured": 3}[x["representation"]] <= max_rank]

    core: list[dict] = []
    for _, _, _, left, right in pair_choices[:MAX_CORE_PAIRS]:
        for rank in range(4):
            options = []
            for le, ri in product(variants(left, "left", rank), variants(right, "right", rank)):
                if max({"whole": 0, "trim": 1, "rewrite": 2, "structured": 3}[le["representation"]],
                       {"whole": 0, "trim": 1, "rewrite": 2, "structured": 3}[ri["representation"]]) != rank:
                    continue
                chosen = sorted((le, ri), key=lambda x: x["source_index"])
                memory = _render(chosen)
                tokens = cost(memory)
                if 0 <= tokens <= cap:
                    representation_cost = sum({"whole": 0, "trim": 1, "rewrite": 2,
                                               "structured": 3}[x["representation"]] for x in chosen)
                    options.append((representation_cost, -tokens, chosen))
            if options:
                core = min(options, key=lambda x: x[:2])[2]
                break
        if core:
            break

    if not core:
        singles = [(u["score"], -u["index"], side, u)
                   for side, group in (("left", groups[0]), ("right", groups[1])) for u in group]
        singles.sort(key=lambda x: x[:2], reverse=True)
        for _, _, side, unit in singles:
            for rank in range(4):
                options = []
                for entry in variants(unit, side, rank):
                    if {"whole": 0, "trim": 1, "rewrite": 2,
                        "structured": 3}[entry["representation"]] != rank:
                        continue
                    tokens = cost(entry["text"])
                    if 0 <= tokens <= cap:
                        options.append((tokens, entry))
                if options:
                    core = [min(options, key=lambda x: x[0])[1]]
                    break
            if core:
                break

    supplements: list[dict] = []
    if budget >= 192 and len(core) == 2:
        used = {e["source_index"] for e in core}
        source_words = value._words(old_question)
        ranked = [u for u in units if u["index"] not in used and u["eligible"] and
                  "?" not in u["text"] and not value.LOW_VALUE.search(u["text"]) and
                  (any(branch.subject_match(s, u["text"]) for s in subjects) or
                   (u["fields"] and bool(u["words"] & source_words))) and
                  (bool(_numbers(u["text"])) or bool(_relations(u["text"])) or
                   (kind and bool(attr.explicit_values(u["text"], kind))))]
        ranked.sort(key=lambda u: (u["score"], -u["index"]), reverse=True)
        signatures = {(tuple(sorted(_relations(e["source_text"]))),
                       tuple(sorted(_numbers(e["source_text"]).items())))
                      for e in core}
        for unit in ranked:
            if unit["index"] in used:
                continue
            signature = (tuple(sorted(_relations(unit["text"]))),
                         tuple(sorted(_numbers(unit["text"]).items())))
            if signature in signatures:
                continue
            candidate_side = ("left" if branch.subject_match(subjects[0], unit["text"])
                              else "right" if branch.subject_match(subjects[1], unit["text"])
                              else "context")
            best = None
            for rank in range(4):
                for entry in variants(unit, candidate_side, rank):
                    if {"whole": 0, "trim": 1, "rewrite": 2,
                        "structured": 3}[entry["representation"]] != rank:
                        continue
                    current = _render(core + supplements + [entry])
                    tokens = cost(current)
                    if 0 <= tokens <= cap:
                        best = entry
                        break
                if best:
                    break
            if best:
                supplements.append(best)
                signatures.add(signature)
                used.add(unit["index"])

    text = _render(core + supplements)
    final_cost = cost(text) if text else 0
    if text and not 0 <= final_cost <= cap:
        raise AssertionError("V2 selection exceeded the full reader prompt cap")
    status = "selected" if len(core) == 2 else "single_side" if core else "no_core_fact_fits"
    return _new_record(budget=budget, cap=cap, empty_cost=empty_cost,
                       status=status, core=core, supplements=supplements,
                       attempts=attempts, cost=final_cost, subjects=subjects)
