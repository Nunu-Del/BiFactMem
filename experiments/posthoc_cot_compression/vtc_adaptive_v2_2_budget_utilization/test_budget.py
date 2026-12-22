"""Behavioral checks. Toy counters test software only, never experiment tokens."""
from copy import deepcopy
from pathlib import Path
import tempfile,unittest
from experiments.posthoc_cot_compression.io_utils import digest,atomic_json,file_digest
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_save,sealed_load
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from . import algorithm as a
from . import run_batch as run
from .audit_download import audit,RecordedTemplate


def fixture(extra='',budget=192,old_supplement=False):
    q='Was Alice Example or Bob Example born earlier?'
    r=('Alice Example was born in 1900 according to paragraph [1].\n'
       'Bob Example was born in 1910 according to paragraph [2].\n'+extra)
    units=a.original.value.source_units(r,q)
    entries=[]
    for side,u,subject in zip(('left','right'),units,('Alice Example','Bob Example')):
        entries.append(a.original._entry(u,side,subject,u['quote'],'whole',u['span'],'exact_source_sentence'))
    supplements=[]
    if old_supplement:
        u=units[2];supplements=[a.original._entry(u,'left','Alice Example',u['quote'],'whole',u['span'],'exact_source_sentence')]
    all_selected=entries+supplements
    b=dict(budget=budget,coverage_status='both',selection_status='selected',core_facts=entries,supplement_facts=supplements,
           fallback_facts=[],old_subjects=['Alice Example','Bob Example'],memory_text='\n'.join(e['text'] for e in all_selected),
           use_no_memory_prompt=False,placeholder_incremental_tokens=80,selected_source_indices=[e['source_index'] for e in all_selected],
           source_spans=[e['source_span'] for e in all_selected])
    return q,r,b


EXTRA=('Alice Example was appointed in 1920.\n'
       'According to paragraph [3], Alice Example was a professor at Paris University in 1930.\n'
       'Alice Example became director at London College in 1940.\n'
       'Bob Example died in 1980.\n')


class BudgetTests(unittest.TestCase):
    def test_complete_original_memory_and_supplements_preserved(self):
        q,r,b=fixture(EXTRA,old_supplement=True);before=deepcopy(b)
        x=a.select_memory(q,r,'Alice',lambda q,t,s:len(t.split())+20,baseline=b,budget=192)
        self.assertEqual(b,before)
        self.assertTrue(x['memory_text'].startswith(b['memory_text']))
        self.assertEqual(x['core_facts'],b['core_facts']);self.assertEqual(x['supplement_facts'],b['supplement_facts'])
        self.assertTrue(x['budget_added_facts'])
        self.assertTrue(all(e['source_index'] not in b['selected_source_indices'] for e in x['budget_added_facts']))

    def test_use_128_remaining_budget_and_multiple_facts_same_side(self):
        q,r,b=fixture(EXTRA,budget=128)
        count=lambda q,t,s:60+15*(len(t.splitlines())-2)
        x=a.select_memory(q,r,'Alice',count,baseline=b,budget=128)
        self.assertGreaterEqual(sum(e['side']=='left' for e in x['budget_added_facts']),2)
        self.assertLessEqual(x['placeholder_incremental_tokens'],125)

    def test_budget_is_a_constraint_not_a_minimum_length_objective(self):
        q,r,b=fixture(EXTRA,budget=128)
        count=lambda q,t,s:90+30*(len(t.splitlines())-2)
        low=a.select_memory(q,r,'Alice',count,baseline=b,budget=128)
        b['budget']=256
        high=a.select_memory(q,r,'Alice',count,baseline=b,budget=256)
        self.assertGreater(len(high['budget_added_facts']),len(low['budget_added_facts']))
        self.assertGreater(high['placeholder_incremental_tokens'],low['placeholder_incremental_tokens'])
        self.assertGreater(high['budget_estimated_added_value'],low['budget_estimated_added_value'])

    def test_no_fit_preserves_all_baseline_information(self):
        q,r,b=fixture(EXTRA,old_supplement=True)
        x=a.select_memory(q,r,'Alice',lambda q,t,s:180 if t==b['memory_text'] else 999,baseline=b,budget=192)
        self.assertEqual(x['memory_text'],b['memory_text']);self.assertEqual(x['budget_added_facts'],[])

    def test_new_qualifier_not_eliminated_by_numeric_only_signature(self):
        q,r,b=fixture('Alice Example was born in 1900 (Gregorian calendar).\n')
        pool,stats=a.candidates(q,r,b)
        self.assertTrue(pool);self.assertEqual(stats['recovered_from_coarse_signature'],1)

    def test_duplicates_and_value_free_conclusions_are_not_filler(self):
        q,r,b=fixture('Alice Example was born in 1900 according to paragraph [1].\nTherefore Alice Example was born first.\n')
        x=a.select_memory(q,r,'Alice',lambda *args:80,baseline=b,budget=192)
        self.assertEqual(x['budget_added_facts'],[])

    def test_skip_unconfirmed_core_and_invalid_budget(self):
        q,r,b=fixture(EXTRA);b['coverage_status']='single'
        x=a.select_memory(q,r,'Alice',lambda *args:80,baseline=b,budget=192)
        self.assertEqual(x['memory_text'],b['memory_text'])
        with self.assertRaises(ValueError):a.select_memory(q,r,'Alice',lambda *args:80,baseline=b,budget=128)

    def test_trim_and_structured_entries_remain_source_traced(self):
        q,r,b=fixture(EXTRA);pool,_=a.candidates(q,r,b)
        for c in pool:
            for e in c['variants']:a.validate_entry(e,r)
        self.assertTrue(any(e['representation']=='trim' for c in pool for e in c['variants']))


class Ids:
    def __init__(self,t):self.ids=[[int(digest(w)[:6],16) for w in t.split()]];self.shape=(1,len(self.ids[0]))
    def tolist(self):return self.ids


class ToyProcessor(RecordedTemplate):
    def __call__(self,*,text,**kwargs):return {'input_ids':Ids(text[0])}


class PipelineTest(unittest.TestCase):
    def test_seal_resume_plan_raw_regrade_and_audit(self):
        q,r,b=fixture(EXTRA);processor=ToyProcessor()
        b['placeholder_incremental_tokens']=incremental_tokens(processor,q,b['memory_text'],'Alice')
        s=dict(id='toy',cohort='toy',dataset='2Wiki',old_question=q,old_answer='Alice',reasoning=r,
               source_sha256=digest(r),reasoning_sha256=digest(r),use_attribute=False)
        labels=[dict(id='toy',cohort='toy',relation_stratum='birth',facts=[dict(fact_id=f'toy_{i}',question=f'Year of {who}?',answer=y)
            for i,(who,y) in enumerate((('Alice','1900'),('Bob','1910')))])]
        with tempfile.TemporaryDirectory() as t:
            output=Path(t)
            sealed_save(dict(records={run.ident(s,192):dict(record=b,reference_file='toy',reference_file_sha256='toy')}),output/'baseline_memories.json')
            cfg=dict(version=run.VERSION,conditions=list(run.CONDITIONS),budgets=[192],source_hash=digest([s]),
                evaluation_hash=digest(labels),model_identity={},code_identity={},reader_max_input_tokens=8192,
                reader_max_answer_tokens=64,max_input_tokens=8192,max_new_tokens=64,budget_code_identity=run.code_identity(),
                baseline_memories_sha256=file_digest(output/'baseline_memories.json'))
            atomic_json(cfg,output/'run_config.json');atomic_json([s],output/'source_only.json');atomic_json(labels,output/'evaluation.json')
            run.compress(output,cfg,[s],processor,float('inf'),0);run.compress(output,cfg,[s],processor,float('inf'),0)
            p=run.plan(output,cfg,[s],labels,processor);self.assertEqual(p['logical_rows'],4)
            for j in p['jobs']:
                inference=dict(prompt_tokens=j['prompt_tokens'],decoded=j['fact']['answer']+'</answer>')
                dest=output/'responses'/f'{j["key"]}.json'
                if not dest.exists():sealed_save(dict(key=j['key'],config_sha256=digest(cfg),inference=inference),dest)
                sealed_save(run.reader._scored_row(j,inference),run.reader.row_path(output,j))
            report=run.report(output,cfg,[s],p);self.assertTrue(report['all_scored']);audit(output)
            rec=sealed_load(run.memory_path(output,s,192));rec['variants']['v22_budget']['supplement_facts']=[{'tampered':True}]
            sealed_save(rec,run.memory_path(output,s,192))
            with self.assertRaises(ValueError):audit(output)


if __name__=='__main__':unittest.main()
