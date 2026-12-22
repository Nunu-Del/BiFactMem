"""Source-only precision cards (A) and variable-granularity evidence (B).

Tokens are a feasibility constraint. Neither future questions, labels,
predictions nor extra model calls are accepted by this module.
"""
from copy import deepcopy
from itertools import product
import re
from experiments.posthoc_cot_compression.io_utils import digest
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization.algorithm import SCOPE, all_entries
from .protection import ev

SIDES = ('left', 'right')
LABELS = dict(birth='birth date', death='death date', publication='publication date',
              formation='formation date', case='decision date', battle='battle date')
MAX_BLOCKS_PER_SIDE = 8


def identity(question, reasoning, baseline, use_attribute):
    subjects, mode = ev.source_subjects(question, reasoning, baseline, use_attribute)
    return subjects, ev.relation(question, subjects, use_attribute) if subjects else None


def proofs(question, reasoning, baseline, use_attribute=False):
    """Keep only unambiguous source bindings actually supported in the memory."""
    found, diagnostic = ev.collect(question, reasoning, baseline, use_attribute)
    if not found:
        return {}, diagnostic
    selected = all_entries(baseline)
    result = {}
    for side, entries in found['groups'].items():
        supported = []
        for e in entries:
            a, b = e['binding_span']
            # The entire binding survives in a raw quote, or a selected source
            # expression covers the binding and still renders its exact value.
            kept = e['text'] in baseline['memory_text'] or any(
                x.get('side') == side
                and x['expression_source_span'][0] <= a < b <= x['expression_source_span'][1]
                and e['value_text'].casefold() in x['text'].casefold()
                and ev.subject_match(e['subject'], x['text'])
                for x in selected)
            if kept:
                supported.append(e)
        if supported:
            result[side] = max(supported, key=lambda e: (
                sum(v is not None for v in e['value_signature']['value'])
                if e['value_signature']['kind'] == 'date' else 1,
                e['quality'], e['score'], -e['source_span'][0]))
    return result, diagnostic


def initialize(baseline, direction):
    result = deepcopy(baseline)
    result.update(version='v22_precision_evidence_v1', ab_direction=direction,
        ab_baseline_memory_sha256=digest(baseline['memory_text']),
        ab_core_sha256=digest(baseline['core_facts']), ab_selected=[], ab_costs={},
        ab_status='unchanged', ab_new_model_calls=0)
    return result


def costs(question, answer, count_tokens, result):
    def count(text):
        key = digest(text)
        if key not in result['ab_costs']:
            result['ab_costs'][key] = count_tokens(question, text, answer) if text else 0
        return result['ab_costs'][key]
    return count


def finish(result, baseline, text, selected, n, status):
    if digest(result['core_facts']) != digest(baseline['core_facts']):
        raise AssertionError('Core facts changed')
    result.update(memory_text=text, placeholder_incremental_tokens=n,
        budget_utilization=n / result['budget'], use_no_memory_prompt=not bool(text),
        ab_selected=selected, ab_status=status)
    return result


def precision_candidates(question, reasoning, baseline, use_attribute=False):
    selected, diagnostic = proofs(question, reasoning, baseline, use_attribute)
    result = []
    for side in SIDES:
        e = selected.get(side)
        if not e:
            continue
        v = e['value_signature']
        if (v['kind'] != 'date' or v['relation'] not in LABELS or v['modifiers']
                or SCOPE.search(e['source_text'])):
            continue
        # A does not recover missing source facts or discard qualifiers.
        # Modified/era dates are left in their original selected expression.
        precision = ('day' if v['value'][2] is not None else
                     'month' if v['value'][1] is not None else 'year only')
        card = f"{e['subject']} | {LABELS[v['relation']]}: {e['value_text']} | source precision: {precision}."
        result.append(dict(side=side, subject=e['subject'], text=card,
            source_span=e['source_span'], binding_span=e['binding_span'],
            value_span=e['value_span'], value_text=e['value_text'],
            value_signature=v, source_text=e['source_text'], type='precision_card',
            precision=precision, rule='selected_source_binding_and_unmodified_date'))
    return result, diagnostic


def select_precision(question, reasoning, answer, count_tokens, *, baseline, budget, use_attribute=False):
    if budget != baseline['budget']:
        raise ValueError('Same-budget baseline required')
    result = initialize(baseline, 'A_precision')
    count = costs(question, answer, count_tokens, result)
    n0 = count(baseline['memory_text'])
    if not 0 <= n0 <= budget - 3:
        raise ValueError('Protected baseline exceeds placeholder cap')
    pool, diagnostic = precision_candidates(question, reasoning, baseline, use_attribute)
    result['ab_diagnostic'] = diagnostic
    choices = [((0, 0, -n0), baseline['memory_text'], [], n0)]
    for flags in product((False, True), repeat=len(pool)):
        chosen = [e for e, yes in zip(pool, flags) if yes]
        if not chosen:
            continue
        text = baseline['memory_text'] + '\n' + '\n'.join(e['text'] for e in chosen)
        n = count(text)
        if 0 <= n <= budget - 3:
            # Explicit precision on both sides before compactness.
            key = (len(chosen), sum(e['precision'] == 'year only' for e in chosen), -n)
            choices.append((key, text, chosen, n))
    _, text, chosen, n = max(choices, key=lambda c: c[0])
    return finish(result, baseline, text, chosen, n, 'precision_added' if chosen else 'unchanged')


def validate_selected(entry, reasoning):
    a, b = entry['source_span']
    if not 0 <= a < b <= len(reasoning) or reasoning[a:b] != entry['source_text']:
        raise ValueError('Selected source provenance differs')
    if entry['type'] == 'precision_card':
        x, y = entry['value_span']
        if not a <= x < y <= b or reasoning[x:y] != entry['value_text']:
            raise ValueError('Precision value provenance differs')
        v = entry['value_signature']
        if v['kind'] != 'date' or v['modifiers'] or not ev.subject_match(entry['subject'], entry['source_text']):
            raise ValueError('Invalid precision proof')
        precision = 'day' if v['value'][2] is not None else 'month' if v['value'][1] is not None else 'year only'
        expected = f"{entry['subject']} | {LABELS[v['relation']]}: {entry['value_text']} | source precision: {precision}."
        if entry['text'] != expected:
            raise ValueError('Precision rendering differs')
    elif entry['text'] != reasoning[a:b]:
        raise ValueError('Evidence must be an exact continuous source quote')


def block_candidates(question, reasoning, baseline, use_attribute=False):
    subjects, kind = identity(question, reasoning, baseline, use_attribute)
    if not subjects or not kind:
        return {}, dict(reason='unresolved_subjects_or_relation')
    units, protected = ev.protected_sentences(reasoning, subjects)
    known, _ = proofs(question, reasoning, baseline, use_attribute)
    full, diagnostic = ev.collect(question, reasoning, baseline, use_attribute)
    if full and full['conflicts']:
        # No unresolved detected source-value conflict is added.
        return {}, dict(reason='detected_source_conflict', conflicts=full['conflicts'])
    confirmed = baseline.get('coverage_status') == 'both'
    by_side = {s: [] for s in SIDES}
    for i, unit in enumerate(units):
        for side, subject in zip(SIDES, subjects):
            if not ev.mentions(subject, unit['text']):
                continue
            for lo, hi in ((i, i+1), (max(0, i-1), i+1), (i, min(len(units), i+2)),
                           (max(0, i-1), min(len(units), i+2))):
                chosen = units[lo:hi]
                if not all(ev.clean_fact(u, protected) for u in chosen):
                    continue
                a, b = chosen[0]['start'], chosen[-1]['end']
                text = reasoning[a:b]
                if text in baseline['memory_text'] or len(text) > 1800 or ev.UNCERTAIN.search(ev.masked(text, subjects)):
                    continue
                binding = [e for e in (full['groups'][side] if full else [])
                           if a <= e['binding_span'][0] < e['binding_span'][1] <= b]
                scopes = sorted({m.group().casefold() for m in SCOPE.finditer(text)})
                upgrade = False
                if confirmed:
                    # A confirmed side may gain precision or a source qualifier,
                    # but not a repeated value-only statement or conflicting date.
                    old = known.get(side)
                    if not old or not binding:
                        continue
                    if any(not ev.compatible(old['value_signature'], e['value_signature']) for e in binding):
                        continue
                    upgrade = any(e['value_signature']['kind'] == 'date'
                        and sum(v is not None for v in e['value_signature']['value'])
                        > sum(v is not None for v in old['value_signature']['value']) for e in binding)
                    novel_scope = any(s not in baseline['memory_text'].casefold() for s in scopes)
                    if not upgrade and not novel_scope:
                        continue
                else:
                    # Retrieval mode keeps verbatim context without claiming a
                    # confirmed entity-value binding from mere name co-occurrence.
                    t = ev.masked(text, subjects)
                    has_relation = bool(re.search(ev.RELATIONS[kind], t, re.I)) if kind in ev.RELATIONS else bool(ev.old.attr.explicit_values(t, kind))
                    has_value = bool(ev.date_values(t)) if kind in ev.DATE_KINDS else bool(ev.old.value.NUMBER.search(t)) or bool(ev.old.attr.explicit_values(t, kind))
                    if not has_relation or not has_value:
                        continue
                quality = (int(upgrade), len(scopes), int(bool(binding)),
                           min(3, len(chosen)), ev.score(text, question))
                by_side[side].append(dict(side=side, subject=subject, text=text, source_text=text,
                    source_span=[a,b], type='continuous_evidence_block', quality=list(quality),
                    precision_upgrade=upgrade, qualifiers=scopes,
                    binding_confirmed=bool(binding), sentence_indices=list(range(lo,hi))))
    for side, entries in by_side.items():
        unique = {tuple(e['source_span']): e for e in entries}
        ranked = sorted(unique.values(), key=lambda e: (
            *(-v for v in e['quality']), e['source_span'][0], e['source_span'][1]))
        # Preserve compact alternatives alongside rich context for smaller caps.
        compact = sorted(unique.values(), key=lambda e: (
            len(e['text']),e['source_span'][0],e['source_span'][1]))[:2]
        retained = ranked[:MAX_BLOCKS_PER_SIDE-len(compact)]
        for e in compact:
            if e not in retained:
                retained.append(e)
        for e in ranked:
            if len(retained)>=MAX_BLOCKS_PER_SIDE:
                break
            if e not in retained:
                retained.append(e)
        by_side[side] = retained
    return by_side, dict(reason='source_blocks', relation=kind, confirmed_core=confirmed,
        candidate_counts={s: len(es) for s, es in by_side.items()}, source_diagnostic=diagnostic)


def select_evidence(question, reasoning, answer, count_tokens, *, baseline, budget, use_attribute=False):
    if budget != baseline['budget']:
        raise ValueError('Same-budget baseline required')
    result = initialize(baseline, 'B_evidence')
    count = costs(question, answer, count_tokens, result)
    n0 = count(baseline['memory_text'])
    if not 0 <= n0 <= budget - 3:
        raise ValueError('Protected baseline exceeds placeholder cap')
    # The original full reasoning already contains each source-backed core.
    # Use it only as a failed-source fallback, never as a claim of confirmation.
    if baseline.get('coverage_status') != 'both':
        subjects, kind = identity(question, reasoning, baseline, use_attribute)
        full, _ = ev.collect(question, reasoning, baseline, use_attribute)
        if subjects and kind and not (full and full['conflicts']) and all(ev.mentions(s, reasoning) for s in subjects):
            n = count(reasoning)
            if 0 <= n <= budget - 3:
                e = dict(side='both_context', source_span=[0,len(reasoning)], source_text=reasoning,
                         text=reasoning, type='full_source_fallback', binding_confirmed=False)
                result['ab_diagnostic'] = dict(reason='failed_source_full_trace_fits',
                    prior_coverage_status=baseline['coverage_status'], semantic_confirmation=False)
                return finish(result, baseline, reasoning, [e], n, 'full_source_fallback')
    pool, diagnostic = block_candidates(question, reasoning, baseline, use_attribute)
    result['ab_diagnostic'] = diagnostic
    choices = [((0,0,0,0,0,0,-n0), baseline['memory_text'], [], n0)]
    if not pool:
        return finish(result, baseline, baseline['memory_text'], [], n0, 'unchanged')
    for left, right in product([None]+pool['left'], [None]+pool['right']):
        selected = [e for e in (left,right) if e]
        if not selected:
            continue
        # Merge overlapping source blocks and render them in source order.
        spans = []
        for a,b in sorted(e['source_span'] for e in selected):
            if spans and a <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a,b])
        addition = '\n'.join(reasoning[a:b] for a,b in spans)
        # Preserve every selected core and existing supplement literally.
        text = baseline['memory_text'] + ('\n' if baseline['memory_text'] else '') + addition
        n = count(text)
        if not 0 <= n <= budget - 3:
            continue
        # Coverage, precision/qualifiers, grounded binding, then context depth.
        # Avoid adding the same evidence twice merely to increase its score.
        unique = {tuple(e['source_span']): e for e in selected}
        values = list(unique.values())
        key = (len(selected), sum(e['precision_upgrade'] for e in values),
               len({q for e in values for q in e['qualifiers']}),
               sum(e['binding_confirmed'] for e in values),
               sum(min(3,len(e['sentence_indices'])) for e in values),
               sum(e['quality'][-1] for e in values), -n)
        choices.append((key,text,selected,n))
    _,text,selected,n = max(choices,key=lambda c:c[0])
    return finish(result,baseline,text,selected,n,'evidence_blocks_added' if selected else 'unchanged')
