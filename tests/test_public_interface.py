"""CPU checks. All counters and predictions here are synthetic, not paper measurements."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from bifactmem import construct_memory, seal_memory, validate_memory
from bifactmem.records import source_record
from bifactmem.evaluation import audit_questions, score_prediction, summarize

ROOT = Path(__file__).resolve().parents[1]


def synthetic_count(question, memory, answer):
    return 20 + len(memory.split())


def fixture():
    return source_record(json.loads((ROOT / 'examples/source.json').read_text('utf-8')))


def build(budget=128):
    s = fixture()
    selected = construct_memory(s['old_question'], s['old_answer'], s['reasoning'],
                                budget=budget, count_tokens=synthetic_count)
    return s, selected


class CompositionTests(unittest.TestCase):
    def test_same_frozen_composition_at_all_budgets(self):
        from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import algorithm as core
        from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization import algorithm as utilization
        from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence import protection, algorithm as precision
        from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_joint_budget import algorithm as final
        s = fixture(); q, a, r = s['old_question'], s['old_answer'], s['reasoning']
        for b in (128, 192, 256):
            with self.subTest(budget=b):
                opts = dict(budget=b, use_attribute=False)
                c = core.select_memory(q, r, a, synthetic_count, rewrite=None, **opts)
                u = utilization.select_memory(q, r, a, synthetic_count, baseline=c, **opts)
                p = protection.select(q, r, a, synthetic_count, controls={'v22_budget': u}, **opts)
                anchor = precision.select_precision(q, r, a, synthetic_count, baseline=p, **opts)
                expected = final.select_combined(q, r, a, synthetic_count, baseline=p, precision=anchor, **opts)
                actual = construct_memory(q, a, r, budget=b, count_tokens=synthetic_count)
                self.assertEqual(actual, expected)
                self.assertEqual(actual['core_facts'], p['core_facts'])
                self.assertEqual(actual['combo_precision_cards'], anchor['ab_selected'])
                self.assertLessEqual(actual['placeholder_incremental_tokens'], b - 3)

    def test_future_fields_never_enter_source_interface(self):
        s = fixture()
        for key in ('future_questions', 'facts', 'gold', 'answers', 'predictions'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                source_record({**s, key: ['hidden evaluation']})

    def test_non_boolean_relation_routing_rejected(self):
        with self.assertRaises(TypeError): source_record({**fixture(), 'use_attribute': 'false'})

    def test_unsupported_budget_rejected(self):
        s = fixture()
        with self.assertRaises(ValueError): construct_memory(s['old_question'], s['old_answer'], s['reasoning'], count_tokens=synthetic_count, budget=129)

    def test_seal_round_trip_and_change_detection(self):
        s, selection = build()
        memory = seal_memory(s, selection, counter={'kind': 'synthetic_software_test'})
        validate_memory(json.loads(json.dumps(memory)))
        changed = deepcopy(memory); changed['memory_text'] += ' unsupported statement'
        with self.assertRaises(ValueError): validate_memory(changed)

    def test_empty_memory_cost_is_zero_on_true_no_record_path(self):
        s = fixture()
        result = construct_memory(s['old_question'], s['old_answer'], s['reasoning'],
                                  count_tokens=lambda q, t, a: 1000 + len(t.split()), budget=128)
        self.assertEqual(result['memory_text'], '')
        self.assertEqual(result['placeholder_incremental_tokens'], 0)
        memory = seal_memory(s, result, counter={'kind': 'synthetic_software_test'})
        questions = [{'id': 'A', 'question': 'A future question'}, {'id': 'B', 'question': 'B future question'}]
        rows = audit_questions(memory, questions, FakeReader())
        self.assertEqual([r['added_tokens'] for r in rows], [0, 0])
        changed = deepcopy(memory); changed['budget'] = 256
        with self.assertRaises(ValueError): validate_memory(changed)


class FakeReader:
    def __init__(self, added=70, total=100): self.added = added; self.total = total
    def make_prompt(self, q, old, memory, answer): return 'with-record' if memory else 'no-record'
    def count_prompt(self, prompt): return self.total if prompt == 'with-record' else self.total - self.added


class AuditAndMetricTests(unittest.TestCase):
    def setUp(self):
        s, selected = build()
        self.memory = seal_memory(s, selected, counter={'kind': 'synthetic_software_test'})
        self.questions = [{'id': 'A', 'question': 'First future question'}, {'id': 'B', 'question': 'Second future question'}]

    def test_full_prompt_increment_is_audited_after_sealing(self):
        rows = audit_questions(self.memory, self.questions, FakeReader(added=70, total=150))
        self.assertEqual([r['added_tokens'] for r in rows], [70, 70])
        self.assertEqual([r['prompt_tokens'] for r in rows], [150, 150])
        self.assertTrue(all(r['memory_sha256'] == self.memory['memory_sha256'] for r in rows))

    def test_actual_overbudget_stops_without_mutating_memory(self):
        before = deepcopy(self.memory)
        with self.assertRaises(ValueError): audit_questions(self.memory, self.questions, FakeReader(added=129, total=200))
        self.assertEqual(self.memory, before)

    def test_total_input_ceiling_and_negative_increment(self):
        for reader in (FakeReader(added=70, total=8193), FakeReader(added=-1, total=100)):
            with self.subTest(reader=reader), self.assertRaises(ValueError): audit_questions(self.memory, self.questions, reader)

    def test_exactly_two_unique_questions_required(self):
        for q in (self.questions[:1], [self.questions[0], self.questions[0]]):
            with self.assertRaises(ValueError): audit_questions(self.memory, q, FakeReader())

    def test_strict_alias_f1_and_empty_prediction(self):
        self.assertEqual(score_prediction('The Amber Harbor!', ['Amber Harbor']), (1, 1))
        self.assertEqual(score_prediction('', ['1953']), (0, 0))
        self.assertEqual(score_prediction('1943', ['1943', 'January 22, 1943']), (1, 1))
        em, f1 = score_prediction('January 22 1943', ['1943'])
        self.assertEqual(em, 0); self.assertEqual(f1, .5)

    def test_question_and_source_denominators(self):
        rows = [{'source_id': 'one', 'question_id': 'A', 'em': 1, 'f1': 1, 'added_tokens': 10},
                {'source_id': 'one', 'question_id': 'B', 'em': 0, 'f1': .5, 'added_tokens': 20},
                {'source_id': 'two', 'question_id': 'A', 'em': 1, 'f1': 1, 'added_tokens': 30},
                {'source_id': 'two', 'question_id': 'B', 'em': 1, 'f1': 1, 'added_tokens': 40}]
        result = summarize(rows)
        self.assertEqual(result, {'sources': 2, 'questions': 4, 'strict_em': .75, 'f1': .875, 'joint': .5, 'mean_added_tokens': 25})
        with self.assertRaises(ValueError): summarize(rows[:3])
        with self.assertRaises(ValueError): summarize(rows + [rows[0]])


if __name__ == '__main__': unittest.main()
