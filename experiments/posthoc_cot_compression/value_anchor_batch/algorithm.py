from __future__ import annotations

import re
from functools import lru_cache

from experiments.posthoc_cot_compression.segmentation_batch.segmentation import sentence_spans


VERSION = "source_traced_value_anchor_joint_budget_v1"
CONDITIONS = ("value_quotes_b247", "value_flat_same_units_b247")
PLACEHOLDER = "What is the requested fact?"
# Reserve three tokens for tokenizer boundary changes in the two unseen questions.
SELECTION_CAP = 244
READBACK_CAP = 247

WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
PROPER = re.compile(r"\b[A-Z][A-Za-z0-9&.'-]*\b")
ENTITY = (r"[A-Z][A-Za-z0-9&.'-]*"
          r"(?:\s+(?:(?:of|the|and|&|de|van|von)\s+)*[A-Z][A-Za-z0-9&.'-]*)*")
POSSESSIVE = re.compile(
    rf"(?P<subject>{ENTITY})'s\s+"
    r"(?P<relation>(?i:birth date|death date|date of birth|date of death|"
    r"country of citizenship|nationality))\s+(?i:as|is|was)\s+"
    r"(?P<object>.+)",
)
CLAUSE = re.compile(
    rf"(?P<subject>{ENTITY})\s+"
    r"(?P<relation>(?i:is directed by|was directed by|is produced by|was produced by|"
    r"was born on|was born in|is born on|is born in|died on|died in|"
    r"is located in|was located in|is a|was a|is an|was an|"
    r"directed|produced|founded|visited|left|became|has|had|is|was|are|were))\s+"
    r"(?P<object>.+)",
)
LOW_VALUE = re.compile(
    r"\b(?:got it|let's see|the question is|we need to|i need to|let me|wait|"
    r"double.check|not relevant|not helpful|final answer|the answer should be|"
    r"the answer is|so yes|yes,? so|for example|yes that seems|what happened)\b", re.I,
)
FACT_CUE = re.compile(
    r"\b(?:is|was|are|were|born|died|directed|produced|founded|located|"
    r"citizenship|nationality|became|visited|left|released|married)\b", re.I,
)
DATE = re.compile(r"\b(?:\d{4}|January|February|March|April|May|June|July|August|"
                  r"September|October|November|December)\b", re.I)
FULL_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December)\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4})\b", re.I,
)
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*\b")
STOP = {
    "the", "this", "that", "these", "those", "from", "paragraph", "first", "then",
    "next", "however", "therefore", "finally", "question", "answer", "which", "what",
    "where", "when", "whose", "while", "after", "before", "with", "were", "was",
    "are", "is", "has", "had", "for", "and", "but", "not", "also", "says", "said",
    "states", "mentions", "looking", "according", "comparing", "film", "person",
    "director", "date", "country", "year", "birth", "death", "president",
}
PREFIXES = (
    re.compile(r"^(?:So|Then|Next|First|Finally|Thus|Therefore|However),?\s+"),
    re.compile(r"^For example,\s+"),
    re.compile(r"^(?:From|According to|Looking at)\s+paragraph\s*\[\d+\],?\s*", re.I),
    re.compile(r"^paragraph\s*\[\d+\]\s+(?:gives|states|says|mentions)\s+", re.I),
    re.compile(r"^it\s+(?:says|states|mentions)(?:\s+that)?\s+", re.I),
)


def _trimmed_field(text: str, start: int, end: int) -> tuple[str, tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ".!?;,"):
        end -= 1
    return text[start:end], (start, end)


def relation_fields(reasoning: str, span: tuple[int, int]) -> dict | None:
    """Copy three substrings from one source sentence; never synthesize a fact."""
    start, end = span
    sentence = reasoning[start:end]
    if ("?" in sentence or LOW_VALUE.search(sentence) or
            re.match(r"\s*(?:Since|If|Although|While|Because|Unless|Suppose)\b", sentence, re.I)):
        return None
    offset = 0
    while True:
        remainder = sentence[offset:]
        prefix = next((m for pattern in PREFIXES if (m := pattern.match(remainder))), None)
        if prefix is None:
            break
        offset += prefix.end()
    clause = sentence[offset:]
    for pattern in (POSSESSIVE, CLAUSE):
        match = pattern.match(clause)
        if match:
            subject, subject_span = _trimmed_field(sentence, offset + match.start("subject"),
                                                   offset + match.end("subject"))
            relation, relation_span = _trimmed_field(sentence, offset + match.start("relation"),
                                                     offset + match.end("relation"))
            obj, object_span = _trimmed_field(sentence, offset + match.start("object"),
                                              offset + match.end("object"))
            if not (subject and relation and obj) or len(subject) > 90 or len(obj) > 240:
                continue
            # Preserve the full sentence when one object also carries a second
            # person's independent relation or an elliptical second date.
            if (re.search(r"\b(?:and|but|whereas)\s+[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3}"
                          r"\s+(?:is|was|are|were|has|had|died|directed)\b", obj) or
                    re.search(r",\s+[A-Z][^,]{0,100}\b(?:is|was|are|were|has|had|died|born|directed)\b", obj) or
                    re.search(r",\s+[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3}\s+in\s+\d{4}\b", obj)):
                continue
            # A pronoun-only subject would become a misleading stand-alone card.
            if subject.lower() in {"i", "it", "he", "she", "they", "we", "this", "that"}:
                continue
            spans = {"subject": [start + x for x in subject_span],
                     "relation": [start + x for x in relation_span],
                     "object": [start + x for x in object_span]}
            fields = {"subject": subject, "relation": relation, "object": obj,
                      "field_spans": spans}
            for name in ("subject", "relation", "object"):
                a, b = spans[name]
                if reasoning[a:b] != fields[name] or not start <= a < b <= end:
                    raise AssertionError("Relation field lost source alignment")
            return fields
    return None


def _words(text: str) -> set[str]:
    return {w.lower() for w in WORD.findall(text) if len(w) >= 4 and w.lower() not in STOP}


def _anchors(text: str) -> set[str]:
    return {w.group().lower().strip(".'-") for w in PROPER.finditer(text)
            if len(w.group().strip(".'-")) >= 4 and w.group().lower() not in STOP}


def _relation_kind(text: str, fields: dict | None) -> str:
    lower = (fields["relation"] if fields else text).lower()
    for key, pattern in (("person", r"direct|produc|founded|married"),
                         ("date", r"birth|born|death|died"),
                         ("place", r"citizenship|nationality|located|visited|left")):
        if re.search(pattern, lower):
            return key
    return "other"


def source_units(reasoning: str, old_question: str) -> list[dict]:
    spans = sentence_spans(reasoning)
    question_words = _words(old_question)
    units = []
    for index, span in enumerate(spans):
        text = reasoning[span[0]:span[1]]
        fields = relation_fields(reasoning, span)
        words = _words(text)
        anchors = _anchors(text)
        eligible = bool(fields or (FACT_CUE.search(text) and anchors) or
                        (re.search(r"\[\d+\]", text) and anchors and len(text) >= 25))
        eligible = eligible and not LOW_VALUE.search(text) and "?" not in text
        score = 1.0 + (2.0 if fields else 0.0)
        score += 0.9 if FACT_CUE.search(text) else 0.0
        score += 0.5 if re.search(r"\[\d+\]", text) else 0.0
        score += 0.3 if DATE.search(text) else 0.0
        score += min(1.2, 0.35 * len(words & question_words))
        score += min(0.6, 0.2 * len(anchors))
        score -= 3.0 if LOW_VALUE.search(text) else 0.0
        score -= max(0.0, (len(text) - 250) / 120)
        if fields:
            card = f"[{index}] {fields['subject']}: {fields['relation']} {fields['object']}"
        else:
            card = f"[{index}] {text}"
        units.append({"index": index, "span": list(span), "text": text,
                      "quote": f"[{index}] {text}", "card": card,
                      "fields": fields, "eligible": eligible, "score": score, "words": words,
                      "anchors": anchors, "relation_kind": _relation_kind(text, fields),
                      "full_date": bool(FULL_DATE.search(text)),
                      "numeric_value": bool(NUMBER.search(text)),
                      "source_marker": bool(re.search(r"\[\d+\]", text))})
    return units


def candidate_groups(units: list[dict]) -> list[tuple[int, ...]]:
    """Pair distinct relation statements that share a source entity token."""
    groups = [(u["index"],) for u in units if u["eligible"]]
    if not groups:
        groups = [(u["index"],) for u in units if not LOW_VALUE.search(u["text"]) and "?" not in u["text"]]
    if not groups:
        groups = [(u["index"],) for u in units]
    for left in units:
        if not left["eligible"]:
            continue
        partners = []
        for right in units[left["index"] + 1:]:
            if not right["eligible"]:
                continue
            if not (left["anchors"] & right["anchors"]):
                continue
            if left["relation_kind"] == right["relation_kind"]:
                continue
            overlap = len(left["words"] & right["words"]) / max(1, min(len(left["words"]), len(right["words"])))
            if overlap >= 0.85:
                continue
            partners.append((right["score"] - 0.05 * (right["index"] - left["index"]), right["index"]))
        for _, partner in sorted(partners, reverse=True)[:2]:
            groups.append((left["index"], partner))
    return groups


def _render(units: list[dict], indices: frozenset[int], mode: str) -> str:
    key = "quote" if mode == "quotes" else "card"
    return "\n".join(units[i][key] for i in sorted(indices))


def select_pair(reasoning: str, old_question: str, old_answer: str,
                count_tokens) -> dict[str, dict]:
    """Pick one source-unit set for both formats under their larger true cost.

    The selector receives neither future questions nor future answers. Dates and
    numbers are only generic value cues; no target value is supplied.
    """
    units = source_units(reasoning, old_question)
    if not units:
        raise ValueError("Empty source reasoning")
    groups = candidate_groups(units)

    @lru_cache(maxsize=None)
    def measure(indices: frozenset[int], mode: str) -> int:
        return count_tokens(old_question, _render(units, indices, mode), old_answer)

    def joint_cost(indices: frozenset[int]) -> int:
        return max(measure(indices, "quotes"), measure(indices, "cards"))

    selected: frozenset[int] = frozenset()
    chosen_groups = []
    while True:
        choices = []
        current_tokens = joint_cost(selected)
        for group in groups:
            added = frozenset(group) - selected
            if not added:
                continue
            proposal = selected | added
            tokens = joint_cost(proposal)
            if tokens > SELECTION_CAP or tokens <= current_tokens:
                continue
            novelty = 0.0
            for index in added:
                unit = units[index]
                redundancy = max((len(unit["words"] & units[j]["words"]) /
                                  max(1, min(len(unit["words"]), len(units[j]["words"])))
                                  for j in selected), default=0.0)
                value_bonus = (2.2 if unit["full_date"] else
                               0.5 if unit["numeric_value"] else 0.0)
                relation_bonus = 0.8 if unit["relation_kind"] not in {
                    units[j]["relation_kind"] for j in selected} else 0.0
                novelty += max(0.1, unit["score"] + 0.6 + value_bonus + relation_bonus) * (
                    1.0 - 0.65 * redundancy)
            pair_bonus = 2.2 if len(group) == 2 and len(added) == 2 else 0.0
            value = (novelty + pair_bonus) / (tokens - current_tokens) ** 0.55
            choices.append((value, novelty + pair_bonus, -tokens, tuple(-i for i in group), group, proposal))
        if not choices:
            break
        *_, group, selected = max(choices)
        chosen_groups.append(list(group))
    if not selected:
        raise ValueError("No source sentence fits the fixed selection cap")
    selected_units = [units[i] for i in sorted(selected)]
    shared = {"method_version": VERSION,
            "selected_source_indices": sorted(selected),
            "selected_source_spans": [u["span"] for u in selected_units],
            "selection_groups": chosen_groups,
            "selected_relation_fields": [{"index": u["index"], **u["fields"]}
                                         for u in selected_units if u["fields"]],
            "relation_card_count": sum(bool(u["fields"]) for u in selected_units),
            "selected_full_date_units": sum(bool(u["full_date"]) for u in selected_units),
            "selected_numeric_value_units": sum(bool(u["numeric_value"]) for u in selected_units),
            "source_sentence_count": len(units), "candidate_group_count": len(groups),
            "joint_placeholder_tokens": joint_cost(selected),
            "selection_cap": SELECTION_CAP, "readback_cap": READBACK_CAP}
    return {condition: {**shared, "mode": mode,
                        "memory_text": _render(units, selected, mode),
                        "incremental_memory_tokens_placeholder": measure(selected, mode),
                        "fallback_quote_count": sum(not u["fields"] for u in selected_units)
                        if mode == "cards" else 0}
            for condition, mode in zip(CONDITIONS, ("quotes", "cards"))}
