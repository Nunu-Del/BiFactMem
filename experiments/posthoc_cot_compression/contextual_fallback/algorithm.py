"""Conservative, source-traced repair of the frozen comparison selector.

No future question, answer, or external evidence is accepted by this module.
The frozen selector always runs first; successful results are untouched.
"""
from __future__ import annotations

import re
from itertools import product

from experiments.posthoc_cot_compression.value_anchor_batch import algorithm as value
from experiments.posthoc_cot_compression.wiki_comparison_branch_balance import algorithm as base
from experiments.posthoc_cot_compression.comparison_attribute_extension import algorithm as attr

VERSION = 'contextual_fallback_development_v1'
CAP = 125
PRONOUN_FACT = re.compile(r'^(?:then,?\s+|next,?\s+)?(?:he|she|it)\s+(?:was|is|had|has|died|became|founded|released|published|belongs|belonged)\b', re.I)
CITATION = re.compile(r'\[\d+\]')
PREFIX = re.compile(r'^(?:According to|Looking at|From)\s+paragraph\s*\[\d+\],?\s+', re.I)


def _value(text: str, kind: str | None) -> bool:
    if kind:
        return len(attr.explicit_values(text, kind)) == 1
    return bool(value.NUMBER.search(CITATION.sub('', text)) and value.FACT_CUE.search(text))


def _pieces(unit: dict) -> list[dict]:
    """Return a whole sentence and, only for known neutral prefixes, a suffix.

    The suffix is an exact contiguous source span, including the entire predicate
    and trailing qualifiers. No subject, fact, or negation is rewritten.
    """
    text = unit['text']
    start, end = unit['span']
    result = [{'index': unit['index'], 'start': start, 'end': end,
               'text': text, 'fragment': False}]
    match = PREFIX.match(text)
    if match and match.end() < len(text):
        result.append({'index': unit['index'], 'start': start + match.end(),
                       'end': end, 'text': text[match.end():], 'fragment': True})
    return result


def select_memory(old_question: str, reasoning: str, old_answer: str, count_tokens,
                  *, use_attribute: bool = False) -> dict:
    selector = attr.select_memory if use_attribute else base.select_memory
    fallback_error = None
    try:
        old = selector(old_question, reasoning, old_answer, count_tokens)
    except ValueError as exc:
        if str(exc) != 'No source sentence fits the fixed selection cap':
            raise
        fallback_error = exc
        old = {'fallback_to_value_quotes': True, 'attribute_rule_applied': False}
    if not old.get('fallback_to_value_quotes'):
        return {**old, 'repair_stage': 'original_path', 'source_spans': None}

    kind = attr.attribute_kind(old_question) if use_attribute else None
    subjects = attr.compared_subjects(old_question) if kind else base.compared_subjects(old_question)
    if not subjects:
        if fallback_error:
            raise fallback_error
        return {**old, 'repair_stage': 'original_value_fallback', 'source_spans': None}
    units = value.source_units(reasoning, old_question)
    groups = [[], []]
    for side, subject in enumerate(subjects):
        other = subjects[1 - side]
        for u in units:
            if ('?' in u['text'] or value.LOW_VALUE.search(u['text']) or
                    base.subject_match(other, u['text'])):
                continue
            if base.subject_match(subject, u['text']) and _value(u['text'], kind):
                for part in _pieces(u):
                    if base.subject_match(subject, part['text']) and _value(part['text'], kind):
                        groups[side].append(([part], 'fragment' if part['fragment'] else 'direct', u['score']))
            # Only an immediately preceding sentence can supply the named subject.
            if u['index'] + 1 >= len(units) or not base.subject_match(subject, u['text']):
                continue
            nxt = units[u['index'] + 1]
            if (not PRONOUN_FACT.match(nxt['text'].strip()) or '?' in nxt['text'] or
                    value.LOW_VALUE.search(nxt['text']) or
                    base.subject_match(other, nxt['text']) or not _value(nxt['text'], kind)):
                continue
            # Refuse obvious additional named people/entities in the antecedent.
            tail = re.sub(re.escape(subject), '', u['text'], flags=re.I)
            tail = CITATION.sub('', tail)
            if (re.search(r'\b(?:and|with|alongside|married|met|versus|vs\.?|or)\b', tail, re.I) or
                    re.search(r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b', tail)):
                continue
            for antecedent, fact in product(_pieces(u), _pieces(nxt)):
                if base.subject_match(subject, antecedent['text']):
                    groups[side].append(([antecedent, fact], 'adjacent', u['score'] + nxt['score']))

    choices = []
    for left, right in product(*groups):
        parts = left[0] + right[0]
        if len({p['index'] for p in parts}) != len(parts):
            continue
        parts.sort(key=lambda p: p['index'])
        text = '\n'.join(f"[{p['index']}] {p['text']}" for p in parts)
        tokens = count_tokens(old_question, text, old_answer)
        if tokens > CAP:
            continue
        # Prefer full sentences and direct matches, then the original unit score.
        fragments = sum(p['fragment'] for p in parts)
        adjacent = sum(x[1] == 'adjacent' for x in (left, right))
        choices.append(((-adjacent, -fragments, left[2] + right[2], -tokens), parts, text, tokens, bool(adjacent)))
    if not choices:
        if fallback_error:
            raise fallback_error
        return {**old, 'repair_stage': 'original_value_fallback', 'source_spans': None}
    _, parts, text, tokens, adjacent_used = max(choices, key=lambda x: x[0])
    for part in parts:
        if reasoning[part['start']:part['end']] != part['text']:
            raise AssertionError('Source span is not an exact substring')
    fragment_used = any(p['fragment'] for p in parts)
    stage = ('adjacent_and_fragment' if adjacent_used and fragment_used else
             'adjacent' if adjacent_used else 'fragment' if fragment_used else 'direct_repair')
    return {**old, 'memory_text': text, 'selected_source_indices': [p['index'] for p in parts],
            'both_old_subjects_anchored': True, 'fallback_to_value_quotes': False,
            'placeholder_incremental_tokens': tokens, 'repair_stage': stage,
            'source_spans': parts, 'subject_binding_is_heuristic': True}
