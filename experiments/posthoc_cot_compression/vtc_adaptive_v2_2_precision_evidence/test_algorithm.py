"""Regression/grounding/budget tests. Synthetic token counts are not model scores."""
from copy import deepcopy
import unittest
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair import evidence as original_ev
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair.test_repair import baseline
from . import algorithm as a, protection


Q='Who was born first, Alice Example or Bob Example?'
R='Alice Example was born in 1900.\nBob Example was born on 5 May 1910.'


def dual(reasoning=R,question=Q,budget=192):
    b=baseline(reasoning,question,budget=budget)
    return protection.repair.select_memory(question,reasoning,'Alice',lambda *args:60,baseline=b,budget=budget)


class AlgorithmTests(unittest.TestCase):
    def test_shared_fixes_are_isolated_and_so_is_not_a_name(self):
        text='So Bob Example was born in 1910.'
        val,_=protection.ev.extract_value(text,['Alice Example','Bob Example'],'birth')
        self.assertTrue(protection.ev.directly_bound(text,'Bob Example',val))
        self.assertFalse(original_ev.directly_bound(text,'Bob Example',val))
        wrong='Johann Bob Example was born in 1910.'
        wrong_val,_=protection.ev.extract_value(wrong,['Alice Example','Bob Example'],'birth')
        self.assertFalse(protection.ev.directly_bound(wrong,'Bob Example',wrong_val))
        self.assertNotIn('so',original_ev.old.value.STOP)

    def test_made_available_full_date_locked_before_pairing(self):
        q='Which film was released first, Alice Example or Bob Example?'
        r='So Alice Example was made available on 16 August 1900.\nBob Example was released in 1910.'
        b=baseline(r,q)
        old=deepcopy(b)
        x=protection.select(q,r,'Alice',lambda *args:70,controls={'v22_budget':b},budget=192)
        self.assertTrue(x['repair_preserved_single'])
        self.assertTrue(x['memory_text'].startswith(b['memory_text']))
        self.assertEqual(x['core_facts'][0],b['core_facts'][0])
        self.assertIn('16 August 1900',x['memory_text'])
        self.assertEqual(b,old)

    def test_precision_keeps_full_date_and_year_only_no_fabrication(self):
        b=dual()
        x=a.select_precision(Q,R,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(len(x['ab_selected']),2)
        self.assertIn('1900 | source precision: year only',x['memory_text'])
        self.assertIn('5 May 1910 | source precision: day',x['memory_text'])
        self.assertNotIn('1900-01-01',x['memory_text'])
        self.assertEqual(x['core_facts'],b['core_facts'])
        for e in x['ab_selected']:a.validate_selected(e,R)

    def test_precision_never_recovers_unselected_or_modified_fact(self):
        b=baseline(R,Q)
        pool,_=a.precision_candidates(Q,R,b)
        self.assertEqual([p['side'] for p in pool],['left'])
        r='Alice Example was born in 1900.\nBob Example was born on 5 May 1910 Julian.'
        pool,_=a.precision_candidates(Q,r,dual(r))
        self.assertNotIn('right',[p['side'] for p in pool])

    def test_budget_no_truncation_or_low_value_filler(self):
        b=dual(budget=128)
        def count(q,t,ans):return 100 if t==b['memory_text'] else 126
        x=a.select_precision(Q,R,'Alice',count,baseline=b,budget=128)
        self.assertEqual(x['memory_text'],b['memory_text'])
        x=a.select_evidence(Q,R,'Alice',lambda *args:100,baseline=b,budget=128)
        self.assertEqual(x['memory_text'],b['memory_text'])
        self.assertEqual(x['ab_selected'],[])

    def test_failed_source_full_trace_fallback_and_no_false_confirmation(self):
        b=baseline(R,Q,single=False)
        x=a.select_evidence(Q,R,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['memory_text'],R)
        self.assertEqual(x['ab_status'],'full_source_fallback')
        self.assertEqual(x['coverage_status'],b['coverage_status'])
        self.assertEqual(x['core_facts'],b['core_facts'])
        self.assertFalse(x['ab_selected'][0]['binding_confirmed'])
        a.validate_selected(x['ab_selected'][0],R)

    def test_failed_full_trace_over_budget_uses_blocks(self):
        r=R+'\n'+'Unrelated context. '*100
        b=baseline(r,Q,single=False)
        def count(q,t,ans):return 300 if t==r else 90
        x=a.select_evidence(Q,r,'Alice',count,baseline=b,budget=192)
        self.assertEqual(x['ab_status'],'evidence_blocks_added')
        self.assertTrue(x['memory_text'].startswith(b['memory_text']))
        self.assertEqual({e['side'] for e in x['ab_selected']},{'left','right'})
        for e in x['ab_selected']:a.validate_selected(e,r)

    def test_confirmed_core_may_gain_precision_with_same_year(self):
        r='Alice Example was born in 1900.\nBob Example was born in 1910.\nAlice Example was born on 8 June 1900.'
        # Model a baseline that selected the year, not the later precise sentence.
        b=dual(r.split('\nAlice Example was born on')[0])
        x=a.select_evidence(Q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['ab_status'],'evidence_blocks_added')
        self.assertIn('8 June 1900',x['memory_text'])
        self.assertEqual(x['core_facts'],b['core_facts'])

    def test_conflicting_source_not_used_even_if_more_budget(self):
        r=R+'\nBob Example was born in 1911.'
        b=baseline(r,Q,single=False)
        x=a.select_evidence(Q,r,'Alice',lambda *args:40,baseline=b,budget=192)
        self.assertEqual(x['memory_text'],b['memory_text'])

    def test_source_tamper_is_rejected(self):
        x=a.select_precision(Q,R,'Alice',lambda *args:100,baseline=dual(),budget=192)
        e=deepcopy(x['ab_selected'][0])
        e['value_text']='1901'
        with self.assertRaises(ValueError):a.validate_selected(e,R)


if __name__=='__main__':
    unittest.main()
