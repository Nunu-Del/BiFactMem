"""Keep successful V2.1 cores; repair unsupported questions and source fallbacks."""
from __future__ import annotations
from contextlib import ExitStack
from unittest.mock import patch

from experiments.posthoc_cot_compression.vtc_adaptive_v2_1 import algorithm as legacy
from experiments.posthoc_cot_compression.contextual_fallback import algorithm as contextual
from experiments.posthoc_cot_compression.value_anchor_batch import algorithm as value
from experiments.posthoc_cot_compression.wiki_comparison_branch_balance import algorithm as branch
from experiments.posthoc_cot_compression.comparison_attribute_extension import algorithm as attr
from .subjects import parse_subjects

VERSION = 'vtc_adaptive_v2_2_source_repair_v1'
BUDGETS = (128, 192, 256)


def _fallback(question, reasoning, answer, count, budget, use_attribute, subjects):
    with ExitStack() as stack:
        for module, name, v in ((contextual, 'CAP', budget-3), (branch, 'SELECTION_CAP', budget-3),
                                (branch, 'READBACK_CAP', budget), (attr, 'SELECTION_CAP', budget-3),
                                (attr, 'READBACK_CAP', budget)):
            stack.enter_context(patch.object(module, name, v))
        if subjects:
            stack.enter_context(patch.object(branch, 'compared_subjects', return_value=tuple(subjects)))
            stack.enter_context(patch.object(attr, 'compared_subjects', return_value=tuple(subjects)))
        try:
            return contextual.select_memory(question, reasoning, answer, count, use_attribute=use_attribute)
        except ValueError as exc:
            if str(exc) in ('No source sentence fits the fixed selection cap', 'Empty source reasoning'):
                return None
            raise


def fallback_entries(record, reasoning, question):
    units = value.source_units(reasoning, question)
    parts = record.get('source_spans')
    if not parts:
        parts = [{'index': i, 'start': units[i]['span'][0], 'end': units[i]['span'][1],
                  'text': units[i]['text']} for i in record['selected_source_indices']]
    result = []
    for part in parts:
        unit = units[part['index']]
        if reasoning[part['start']:part['end']] != part['text']:
            raise ValueError('Fallback is not a source substring')
        result.append({'source_index': part['index'], 'source_span': unit['span'],
                       'expression_source_span': [part['start'], part['end']],
                       'source_text': unit['text'], 'text': f"[{part['index']}] {part['text']}",
                       'representation': 'whole' if part['text'] == unit['text'] else 'fragment_quote',
                       'validation': 'exact_source_span', 'side': 'fallback', 'subject': '',
                       'score': unit['score'], 'relation_kind': unit['relation_kind']})
    if '\n'.join(e['text'] for e in result) != record['memory_text']:
        raise ValueError('Fallback rendering differs from traced source parts')
    return result


def fallback_coverage(entries, subjects, question, use_attribute):
    if not subjects:
        return set()
    kind = attr.attribute_kind(question) if use_attribute else None
    covered = set()
    for e in entries:
        text = e['text']
        for side, subject in enumerate(subjects):
            if (branch.subject_match(subject, text) and not branch.subject_match(subjects[1-side], text)
                    and contextual._value(text.split('] ', 1)[-1], kind)):
                covered.add(side)
    return covered


def select_memory(old_question, reasoning, old_answer, count_tokens, *, budget,
                  use_attribute=False, rewrite=None):
    if budget not in BUDGETS:
        raise ValueError('V2.2 runs only 128, 192, 256 Token budgets')
    callback_cache = {}
    def bounded_rewrite(text, **kwargs):
        key = (text, tuple(sorted(kwargs.items())))
        if key not in callback_cache:
            if len(callback_cache) >= legacy.MAX_REWRITE_CALLS:
                return {'text': '', 'rewrite_status': 'v22_total_request_cap'}
            callback_cache[key] = rewrite(text, **kwargs)
        return callback_cache[key]
    callback = bounded_rewrite if rewrite is not None else None
    original = legacy.select_memory(old_question, reasoning, old_answer, count_tokens,
                                    budget=budget, use_attribute=use_attribute, rewrite=callback)
    def finish(rec, route, parsed=None):
        return {**rec, 'version': VERSION, 'repair_route': route,
                'prior_selection_status': original['selection_status'],
                'prior_coverage_status': original['coverage_status'],
                'subject_parse': parsed or {'subjects': original['old_subjects'], 'mode': 'original'},
                'fallback_facts': rec.get('fallback_facts', []),
                'rewrite_model_calls': sum(a.get('called', False) for a in rec['rewrite_attempts']),
                'unique_rewrite_requests_in_selector': len(callback_cache)}
    if original['coverage_status'] == 'both' or original['selection_status'] == 'wrapper_exceeds_placeholder_cap':
        return finish(original, 'original_v21')
    parsed = parse_subjects(old_question, reasoning, use_attribute=use_attribute)
    subjects = parsed['subjects']
    chosen = original
    if subjects and subjects != original['old_subjects']:
        with patch.object(branch, 'compared_subjects', return_value=tuple(subjects)), patch.object(
                attr, 'compared_subjects', return_value=tuple(subjects)):
            repaired = legacy.select_memory(old_question, reasoning, old_answer, count_tokens,
                                            budget=budget, use_attribute=use_attribute, rewrite=callback)
        repaired['rewrite_attempts'] = original['rewrite_attempts'] + repaired['rewrite_attempts']
        if repaired['coverage_status'] == 'both':
            return finish(repaired, 'expanded_subject_pair', parsed)
        chosen = {**original, 'rewrite_attempts': repaired['rewrite_attempts']}
        if repaired['memory_text']:
            chosen = repaired
    fallback = _fallback(old_question, reasoning, old_answer, count_tokens, budget, use_attribute, subjects)
    if not fallback or not fallback['memory_text']:
        return finish(chosen, 'retained_adaptive_single_or_empty', parsed)
    entries = fallback_entries(fallback, reasoning, old_question)
    covered = fallback_coverage(entries, subjects, old_question, use_attribute)
    # A known one-sided fact is replaced only by a fallback covering both sides.
    if chosen['memory_text'] and len(covered) < 2:
        return finish(chosen, 'retained_adaptive_single', parsed)
    tokens = count_tokens(old_question, fallback['memory_text'], old_answer)
    if not 0 <= tokens <= budget-3:
        raise ValueError('Fallback exceeds full reader prompt cap')
    rec = {**chosen, 'memory_text': fallback['memory_text'], 'core_facts': [],
           'supplement_facts': [], 'fallback_facts': entries,
           'selection_status': 'source_quote_fallback',
           'coverage_status': 'both' if len(covered) == 2 else 'single' if covered else 'unverified',
           'old_subjects': subjects, 'both_old_subjects_anchored': len(covered) == 2,
           'use_no_memory_prompt': False, 'placeholder_incremental_tokens': tokens,
           'budget_utilization': tokens/budget, 'fallback_stage': fallback['repair_stage'],
           'selected_source_indices': [e['source_index'] for e in entries],
           'source_spans': [e['source_span'] for e in entries]}
    return finish(rec, 'source_quote_fallback', parsed)
