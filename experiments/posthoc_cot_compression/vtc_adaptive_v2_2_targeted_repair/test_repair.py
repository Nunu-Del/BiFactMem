"""Source-binding and preservation tests; counters here are software fixtures only."""
import unittest
from copy import deepcopy
from . import evidence as ev
from . import algorithm as a


def baseline(reasoning,question,budget=192,left='Alice Example',right='Bob Example',single=True):
    units=ev.old.value.source_units(reasoning,question)
    core=[]
    if single:
        u=next(x for x in units if left in x['text'] and '1900' in x['text'])
        core=[ev.old._entry(u,'left',left,u['quote'],'whole',u['span'],'exact_source_sentence')]
    text=core[0]['text'] if core else 'Past reasoning is incomplete.'
    return dict(budget=budget,coverage_status='single' if single else 'unverified',
        selection_status='single_side' if single else 'source_quote_fallback',
        core_facts=core,supplement_facts=[],fallback_facts=[],
        old_subjects=[left,right],memory_text=text,use_no_memory_prompt=False,
        selected_source_indices=[x['source_index'] for x in core],source_spans=[x['source_span'] for x in core],
        placeholder_incremental_tokens=60)


class EvidenceTests(unittest.TestCase):
    def test_unicode_name_and_direct_fact(self):
        q='Who was born first, Alice Example or György Bárdy?'
        r='Alice Example was born in 1900.\nThen paragraph [8] talks about György Bárdy, stating he was born on 26 May 1921.'
        b=baseline(r,q,right='György Bárdy')
        old=deepcopy(b)
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['repair_status'],'paired_repair')
        self.assertIn('26 May 1921',x['memory_text'])
        self.assertEqual(x['core_facts'][0],b['core_facts'][0])
        self.assertEqual(b,old)

    def test_title_internal_punctuation(self):
        q='Which film came out first, Alice Example or George Who??'
        r='Alice Example was released in 1900.\nParagraph [2] says "George Who? is a 1973 French film."'
        b=baseline(r,q,right='George Who')
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['repair_status'],'paired_repair')
        self.assertIn('George Who?',x['memory_text'])
        self.assertTrue(any(e['route']=='title_protected_direct' for e in x['repair_facts']))

    def test_strict_adjacent_pronoun_binding(self):
        q='Who was born first, Alice Example or Bob Example?'
        r='Alice Example was born in 1900.\nLooking at paragraph [2], Bob Example is mentioned. It says he was born on 5 May 1910.'
        b=baseline(r,q)
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['repair_status'],'paired_repair')
        self.assertTrue(any(e['route']=='adjacent_binding' for e in x['repair_facts']))
        for e in x['repair_facts']:ev.validate_entry(e,r)

    def test_publication_heading_and_classification(self):
        q='Which film was released first, Alice Example or One More Time With Feeling?'
        r="Alice Example was released in 1900.\nNow, for One More Time With Feeling. The relevant paragraph is [3], which says it's a 2016 British documentary film."
        b=baseline(r,q,right='One More Time With Feeling')
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['repair_status'],'paired_repair')

    def test_do_not_use_title_digit_or_citation_as_value(self):
        q='Which film was released earlier, Alice Example or Basic Instinct 2?'
        r='Alice Example was released in 1900.\nBasic Instinct 2 is mentioned in paragraph [6].'
        b=baseline(r,q,right='Basic Instinct 2')
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertNotEqual(x['repair_status'],'paired_repair')
        self.assertEqual(x['memory_text'],b['memory_text'])

    def test_joint_explicit_and_elliptical_bindings(self):
        q='Who was born first, Alice Example or Bob Example?'
        r="Alice Example's birth date is 1900, and Bob Example's is 1910."
        b=baseline(r,q,single=False)
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['repair_status'],'paired_repair')
        self.assertEqual(len(x['repair_facts']),2)
        self.assertEqual(x['memory_text'].count(r),1)

    def test_conflict_and_ambiguous_antecedent_are_not_repaired(self):
        q='Who was born first, Alice Example or Bob Example?'
        for extra in ('Bob Example was born in 1910. Bob Example was born in 1911.',
                      'Bob Example met Charles Other. He was born in 1910.',
                      'Alice Example and Bob Example are mentioned. He was born in 1910.'):
            r='Alice Example was born in 1900.\n'+extra;b=baseline(r,q)
            x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
            self.assertNotEqual(x['repair_status'],'paired_repair')
            self.assertEqual(x['memory_text'],b['memory_text'])

    def test_no_room_does_not_discard_confirmed_single(self):
        q='Who was born first, Alice Example or Bob Example?'
        r='Alice Example was born in 1900.\nBob Example was born in 1910.';b=baseline(r,q,budget=128)
        x=a.select_memory(q,r,'Alice',lambda *args:126,baseline=b,budget=128)
        self.assertEqual(x['memory_text'],b['memory_text'])
        self.assertEqual(x['core_facts'],b['core_facts'])

    def test_confirmed_dual_is_always_preserved(self):
        q='Who was born first, Alice Example or Bob Example?'
        r='Alice Example was born in 1900.\nBob Example was born in 1910.';b=baseline(r,q);b['coverage_status']='both'
        x=a.select_memory(q,r,'Alice',lambda *args:9999,baseline=b,budget=192)
        self.assertEqual(x['memory_text'],b['memory_text'])
        self.assertEqual(x['core_facts'],b['core_facts'])
        self.assertEqual(x['repair_status'],'confirmed_dual_preserved')

    def test_suffix_in_old_subject_parser_is_not_part_of_name(self):
        q='Which astronaut, Alice Example or Bob Example, was born first?'
        r='Alice Example was born in 1900.\nBob Example was born in 1910.';b=baseline(r,q)
        b['old_subjects'][1]='Bob Example, was born first'
        x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
        self.assertEqual(x['repair_status'],'paired_repair')
        self.assertEqual(x['old_subjects'][1],'Bob Example')

    def test_another_person_or_later_comparison_is_not_bound(self):
        q='Who was born first, Alice Example or Bob Example?'
        for extra in ('Bob Example is mentioned, and Charles Other was born in 1910.',
                      'Charles Other was born in 1910, earlier than Bob Example.',
                      'Johann Bob Example was born in 1910.'):
            r='Alice Example was born in 1900.\n'+extra;b=baseline(r,q)
            x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
            self.assertNotEqual(x['repair_status'],'paired_repair')

    def test_incidental_after_about_do_not_make_date_conflict(self):
        ss=['Alice Example','Bob Example']
        x,_=ev.extract_value('Paragraph [4] is about Bob Example, which is a 1910 film.',ss,'publication')
        y,_=ev.extract_value('Bob Example was released in 1910.',ss,'publication')
        self.assertTrue(ev.compatible(x,y))
        x,_=ev.extract_value('Bob Example was formed in 1910 after a previous band dissolved.',ss,'formation')
        y,_=ev.extract_value('Bob Example was formed in 1910.',ss,'formation')
        self.assertTrue(ev.compatible(x,y))

    def test_citation_switch_and_relatives_are_not_bound(self):
        q='Who was born first, Alice Example or Bob Example?'
        for extra in ('From paragraph [2], Bob Example is mentioned. Paragraph [3] states he was born in 1910.',
                      "Bob Example's son Charles was born in 1910."):
            r='Alice Example was born in 1900.\n'+extra;b=baseline(r,q)
            x=a.select_memory(q,r,'Alice',lambda *args:100,baseline=b,budget=192)
            self.assertNotEqual(x['repair_status'],'paired_repair')

    def test_legal_title_abbreviation_keeps_fact_attached(self):
        subjects=['Craig v. Boren','United States v. Paramount Pictures, Inc']
        r='United States v. Paramount Pictures, Inc. was decided in 1948.'
        units,_=ev.protected_sentences(r,subjects)
        self.assertEqual(len(units),1)

    def test_count_precedes_relation_and_range_is_not_simplified(self):
        ss=['Alice Example','Bob Example']
        x,_=ev.extract_value('Bob Example contains over 120 species.',ss,'species')
        self.assertEqual(x['value'],'120')
        self.assertEqual(x['modifiers'],['over'])
        x,_=ev.extract_value('Bob Example contains between 80 and 123 species.',ss,'species')
        self.assertIsNone(x)

    def test_age_is_not_a_formation_year(self):
        x,_=ev.extract_value('Bob Example formed a band at 13.', ['Alice Example','Bob Example'],'formation')
        self.assertIsNone(x)


if __name__=='__main__':unittest.main()
