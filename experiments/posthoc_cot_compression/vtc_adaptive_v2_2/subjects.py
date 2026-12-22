"""Recover question alternatives from old-question spans supported by source sentences."""
from __future__ import annotations
import re
from experiments.posthoc_cot_compression.value_anchor_batch import algorithm as value
from experiments.posthoc_cot_compression.wiki_comparison_branch_balance import algorithm as branch
from experiments.posthoc_cot_compression.comparison_attribute_extension import algorithm as attr

TOKEN = re.compile(r'[^\W_]+', re.UNICODE)
STOP = set('who which what whom is was are were did does do has have had born died first earlier later older younger before after more less most the of and or than between two both these those film films movie movies band bands group groups singer writer director person plant genus case university scientists documentary american british indian'.split())
BAD_START = set('who which what whom is was are were did does do has have had born died first earlier later older younger more less most of and or than between two both these those'.split())
BAD_END = BAD_START | set('formed founded released published established introduced decided ruled took contains contain in on by at v vs ex rel'.split())
MAX_NAME_TOKENS = 16
FACT_STATEMENT = re.compile(r'\b(?:born|died|formed|founded|released|published|established|contains?|has|had)\b', re.I)


def parse_subjects(question: str, reasoning: str, *, use_attribute=False) -> dict:
    units = value.source_units(reasoning, question)
    evidence = [u for u in units if (u['eligible'] or FACT_STATEMENT.search(u['text']))
                and '?' not in u['text'] and not value.LOW_VALUE.search(u['text'])]
    kind = attr.attribute_kind(question) if use_attribute else None
    prior = attr.compared_subjects(question) if kind else branch.compared_subjects(question)
    if prior and all(any(branch.subject_match(s, u['text']) for u in evidence) for s in prior):
        return {'subjects': list(prior), 'mode': 'original_source_supported', 'ambiguous': False}
    q = re.sub(r'^\s*Q:\s*', '', question, flags=re.I).strip()
    connectors = list(re.finditer(r'\s+or\s+', q, re.I))
    if not connectors:
        connectors = list(re.finditer(r'\s+and\s+', q, re.I))
    if not connectors:
        connectors = list(re.finditer(r'\s+(?:than|before|after)\s+', q, re.I))
    supported = set()
    evidence_texts = [u['text'] for u in evidence]
    evidence_indices = {u['index'] for u in evidence}
    # Sentence splitting can cut a case title at "v.". Join adjacent source
    # units only for lexical name validation, never for generated evidence.
    for start in range(len(units)):
        for size in (2, 3, 4):
            window = units[start:start+size]
            joined = ' '.join(u['text'] for u in window)
            if (len(window) == size and any(u['index'] in evidence_indices for u in window)
                    and '?' not in joined and not value.LOW_VALUE.search(joined)):
                evidence_texts.append(joined)
    for evidence_text in evidence_texts:
        ts = branch._tokens(evidence_text)
        for i in range(len(ts)):
            for end in range(i + 1, min(len(ts), i + MAX_NAME_TOKENS) + 1):
                supported.add(tuple(ts[i:end]))

    def alternatives(segment):
        spans = list(TOKEN.finditer(segment))
        legal_case = bool(re.search(r'\bv\.', segment))
        found = {}
        for start, token in enumerate(spans):
            first = token.group()
            if first.casefold() in BAD_START or not (first[0].isupper() or first[0].isdigit()):
                continue
            for end in range(start + 1, min(len(spans), start + MAX_NAME_TOKENS) + 1):
                ts = tuple(t.group().casefold() for t in spans[start:end])
                if ts not in supported or all(t in STOP or t.isdigit() for t in ts):
                    continue
                if ts[-1] in BAD_END:
                    continue
                if legal_case and 'v' not in ts:
                    continue
                if end < len(spans) and spans[end].group().casefold() in ('of', 'v', 'vs'):
                    continue
                name = segment[token.start():spans[end - 1].end()].strip(' ,;:"')
                # Keep the original question spelling and punctuation.
                found[ts] = (name, len(ts))
        return sorted(found.values(), key=lambda x: (-x[1], x[0].casefold()))[:8]

    pairs = {}
    for connector in connectors:
        for left, nl in alternatives(q[:connector.start()]):
            for right, nr in alternatives(q[connector.end():]):
                lt, rt = tuple(branch._tokens(left)), tuple(branch._tokens(right))
                if lt == rt or branch.subject_match(left, right) or branch.subject_match(right, left):
                    continue
                score = (nl + nr, min(nl, nr))
                pairs[(left, right)] = score
    if not pairs:
        return {'subjects': None, 'mode': 'unresolved', 'ambiguous': False}
    ranked = sorted(pairs, key=lambda p: (pairs[p], p), reverse=True)
    best = ranked[0]
    tied = [p for p in ranked if pairs[p] == pairs[best]]
    if len(tied) != 1:
        return {'subjects': None, 'mode': 'ambiguous_source_supported', 'ambiguous': True}
    return {'subjects': list(best), 'mode': 'question_spans_source_supported', 'ambiguous': False}
