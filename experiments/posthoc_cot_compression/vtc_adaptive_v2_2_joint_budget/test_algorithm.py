"""Calendar, binding, locked-precision and budget regression tests."""
from copy import deepcopy
import unittest
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair.test_repair import baseline
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence import algorithm as old,run_batch as previous
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence.protection import repair
from . import algorithm as a,evidence as e

Q='Who was born first, Alice Example or Bob Example?'
R='Alice Example was born in 1900.\nThen, paragraph [7] is about Bob Example. It states that he was born on 2 September [O.S. 20 August] 1910.'


def controls(reasoning=R,question=Q,budget=192,count=lambda *args:80):
    b=baseline(reasoning,question,budget=budget)
    p=repair.select_memory(question,reasoning,'Alice',count,baseline=b,budget=budget)
    A=old.select_precision(question,reasoning,'Alice',count,baseline=p,budget=budget)
    B=old.select_evidence(question,reasoning,'Alice',count,baseline=p,budget=budget)
    return dict(v22_repair=p,v22_protected=p,v22_precision=A,v22_evidence=B)


def block_counter(q,text,answer):
    return 300 if text==R or text.startswith(R+'\n') else 100


class RegressionTests(unittest.TestCase):
    def test_calendar_sentence_preserves_full_value_and_parent_stays_frozen(self):
        before=previous.code_identity()
        old_units,_=e.old_ev.protected_sentences(R,['Alice Example','Bob Example'])
        new_units,_=e.ev.protected_sentences(R,['Alice Example','Bob Example'])
        self.assertTrue(any(u['text'].endswith('O.S.') for u in old_units))
        self.assertTrue(any('2 September [O.S. 20 August] 1910' in u['text'] for u in new_units))
        found,_=e.ev.collect(Q,R,{'old_subjects':['Alice Example','Bob Example']})
        p=found['groups']['right'][0]
        self.assertEqual(p['value_text'],'2 September [O.S. 20 August] 1910')
        self.assertEqual(p['value_signature']['modifiers'],['dual_calendar'])
        self.assertEqual(before,previous.code_identity())

    def test_fixed_blocks_contain_target_year_and_balanced_calendar(self):
        cs=controls()
        b=a.select_fixed(Q,R,'Alice',block_counter,baseline=cs['v22_protected'],budget=192)
        self.assertEqual(b['ab_status'],'evidence_blocks_added')
        self.assertIn('1910',b['memory_text'])
        self.assertEqual(b['core_facts'],cs['v22_protected']['core_facts'])
        for block in b['ab_selected']:
            e.validate_selected(block,R)
            for p in block['complete_value_proofs']:
                self.assertIn('1910' if p['side']=='right' else '1900',p['value_text'])

    def test_other_subject_year_does_not_validate_missing_target_value(self):
        r='Alice Example was born in 1900.\nBob Example is mentioned. It says he was born on 2 September.'
        cs=controls(r)
        pool,info=e.block_candidates(Q,r,cs['v22_protected'])
        self.assertFalse(pool.get('right'))
        for block in pool.get('left',[]):
            self.assertEqual(block['subject'],'Alice Example')

    def test_open_calendar_fragment_is_rejected(self):
        self.assertFalse(e.balanced('Bob Example was born on 2 September [O.S.'))
        self.assertTrue(e.balanced('Bob Example was born on 2 September [O.S. 20 August] 1910.'))
        r='Alice Example was born in 1900.\nBob Example was born in 1910 (Gregorian.'
        cs=controls(r)
        pool,_=e.block_candidates(Q,r,cs['v22_protected'])
        self.assertFalse(pool.get('right'))

    def test_combination_keeps_every_A_card_and_adds_complete_evidence(self):
        cs=controls()
        A=cs['v22_precision'];b=cs['v22_protected']
        x=a.select_combined(Q,R,'Alice',block_counter,baseline=b,precision=A,budget=192)
        self.assertEqual(x['ab_status'],'combined_blocks')
        self.assertTrue(x['memory_text'].startswith(A['memory_text']))
        self.assertEqual(x['combo_precision_cards'],A['ab_selected'])
        self.assertEqual(x['core_facts'],b['core_facts'])
        self.assertIn('2 September [O.S. 20 August] 1910',x['memory_text'])

    def test_no_room_keeps_A_instead_of_discarding_precision(self):
        for budget in (128,192,256):
            cs=controls(budget=budget)
            A=cs['v22_precision']
            def count(q,t,answer):
                return budget-10 if t==A['memory_text'] else budget-2
            x=a.select_combined(Q,R,'Alice',count,baseline=cs['v22_protected'],precision=A,budget=budget)
            self.assertEqual(x['ab_status'],'A_preserved')
            self.assertEqual(x['memory_text'],A['memory_text'])

    def test_full_trace_keeps_locked_cards_without_false_confirmation(self):
        cs=controls()
        x=a.select_combined(Q,R,'Alice',lambda *args:100,baseline=cs['v22_protected'],precision=cs['v22_precision'],budget=192)
        self.assertEqual(x['ab_status'],'full_source_with_precision')
        self.assertTrue(x['memory_text'].startswith(R))
        for card in cs['v22_precision']['ab_selected']:
            self.assertIn(card['text'],x['memory_text'])
        self.assertEqual(x['coverage_status'],cs['v22_protected']['coverage_status'])

    def test_a_year_card_does_not_accept_an_unlabeled_precision_upgrade(self):
        cs=controls()
        card=cs['v22_precision']['ab_selected'][0]
        proof=dict(side=card['side'],value_signature={**card['value_signature'],'value':[1900,5,8]})
        self.assertFalse(a.precision_compatible([card],[proof]))
        bad=deepcopy(proof)
        bad['value_signature']['value']=[1901,None,None]
        self.assertFalse(a.precision_compatible([card],[bad]))

    def test_unbound_conflicting_release_year_is_not_context_filler(self):
        q='Which film was released first, Alice Example or Bob Example?'
        r='Alice Example was released in 1900.\nBob Example is a 1910 film.\nIt premiered in 1910 and was released in theaters in 1911.'
        cs=controls(r,q)
        pool,_=e.block_candidates(q,r,cs['v22_protected'])
        self.assertFalse(any('1911' in x['text'] for es in pool.values() for x in es))

    def test_numeric_title_and_citation_do_not_substitute_for_a_value(self):
        q='Which film was released first, Alice Example or Bob Example 2?'
        r='Alice Example was released in 1900.\nBob Example 2 is mentioned in paragraph [7].'
        b=baseline(r,q,right='Bob Example 2')
        pool,_=e.block_candidates(q,r,b)
        self.assertFalse(pool.get('right'))

    def test_whole_or_block_proof_tamper_is_rejected(self):
        cs=controls()
        x=a.select_fixed(Q,R,'Alice',block_counter,baseline=cs['v22_protected'],budget=192)
        block=deepcopy(x['ab_selected'][0])
        block['complete_value_proofs'][0]['value_text']='9999'
        with self.assertRaises(ValueError):
            e.validate_selected(block,R)

    def test_same_person_birth_and_death_in_pronoun_sentence(self):
        q='Who died first, Alice Example or Bob Example?'
        r='Alice Example died in 1900.\nParagraph [3] mentions Bob Example. The paragraph states he was born on 5 May 1850, and died on 7 June 1910.'
        found,_=e.ev.collect(q,r,{'old_subjects':['Alice Example','Bob Example']})
        self.assertTrue(found['groups']['right'])
        self.assertTrue(all(p['value_text']=='7 June 1910' for p in found['groups']['right']))

    def test_director_clause_does_not_steal_film_release_binding(self):
        q='Which film was released first, Alice Example or Bob Example?'
        r='Alice Example was released in 1900.\nBob Example is a film directed by Charles Other and released in 1910.'
        found,_=e.ev.collect(q,r,{'old_subjects':['Alice Example','Bob Example']})
        self.assertTrue(any(p['value_text']=='1910' for p in found['groups']['right']))

    def test_nominal_case_fact_has_an_explicit_relation(self):
        q='Which case came first, Alice Example or Bob Example?'
        r='Alice Example was decided in 1900.\nParagraph [3] mentions Bob Example as a case decided in 1910.'
        found,_=e.ev.collect(q,r,{'old_subjects':['Alice Example','Bob Example']})
        self.assertTrue(any(p['value_text']=='1910' for p in found['groups']['right']))


if __name__=='__main__':
    unittest.main()
