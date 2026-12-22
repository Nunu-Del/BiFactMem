"""Sealing, exact-input cache, raw scoring and read-only audit without a GPU."""
from copy import deepcopy
from pathlib import Path
import tempfile,unittest

from experiments.posthoc_cot_compression.io_utils import digest,atomic_json,file_digest
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_save,sealed_load
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization.audit_download import RecordedTemplate
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair.test_repair import baseline
from . import run_batch as run
from .cache import ReferenceCache
from .audit_download import audit


class Ids:
    def __init__(self,text):
        self.ids=[[int(digest(w)[:6],16) for w in text.split()]];self.shape=(1,len(self.ids[0]))
    def tolist(self):return self.ids


class ToyProcessor(RecordedTemplate):
    def __call__(self,*,text,**kwargs):return {'input_ids':Ids(text[0])}


class PipelineTests(unittest.TestCase):
    def test_reference_cache_plan_regrade_audit_and_tamper(self):
        q='Who was born first, Alice Example or Bob Example?'
        reasoning='Alice Example was born in 1900.\nBob Example was born in 1910.'
        old=baseline(reasoning,q);processor=ToyProcessor()
        old['placeholder_incremental_tokens']=incremental_tokens(processor,q,old['memory_text'],'Alice')
        budget=deepcopy(old);budget.update(budget_added_facts=[],version='toy_budget')
        source=[dict(id='toy',cohort='toy',dataset='2Wiki',old_question=q,old_answer='Alice',reasoning=reasoning,
                     source_sha256=digest(reasoning),reasoning_sha256=digest(reasoning),use_attribute=False)]
        labels=[dict(id='toy',cohort='toy',relation_stratum='birth',facts=[
            dict(fact_id=f'toy_{i}',question=f'What year was {who} born?',answer=year)
            for i,(who,year) in enumerate((('Alice','1900'),('Bob','1910')))])]
        with tempfile.TemporaryDirectory() as tmp:
            ref=Path(tmp)/'reference';output=Path(tmp)/'new';analysis=Path(tmp)/'audit'
            ref.mkdir();output.mkdir()
            parent_cfg=dict(version=run.parent.VERSION,model_identity={'config_hashes':{}},code_identity={},
                source_hash=digest(source),evaluation_hash=digest(labels),reader_max_input_tokens=8192,
                reader_max_answer_tokens=64,max_input_tokens=8192,max_new_tokens=64)
            atomic_json(parent_cfg,ref/'run_config.json')
            weights=dict(sha256={'toy':'fake'});atomic_json(weights,ref/'vtc_weights_sha256.json')
            runtime=dict(weight_sha256=weights['sha256'],processor_hashes={})
            atomic_json(runtime,ref/'reader_runtime.json')
            parent_case=ref/'cases/b192/toy/toy.json';controls=dict(v22=old,v22_budget=budget,v22_repair=old)
            sealed_save(dict(variants=controls),parent_case)
            refs={run.ident(source[0],192):dict(controls=controls,reference_case=parent_case.relative_to(ref).as_posix(),
                                               reference_case_sha256=file_digest(parent_case))}
            sealed_save(dict(records=refs),output/'reference_memories.json')
            cfg={**parent_cfg,'version':run.VERSION,'budgets':[192],'conditions':list(run.CONDITIONS),
                 'ab_code_identity':run.code_identity(),'repair_reference_config_sha256':file_digest(ref/'run_config.json'),
                 'reference_memories_sha256':file_digest(output/'reference_memories.json')}
            atomic_json(cfg,output/'run_config.json');atomic_json(source,output/'source_only.json');atomic_json(labels,output/'evaluation.json')
            atomic_json(weights,output/'vtc_weights_sha256.json');atomic_json(runtime,output/'reader_runtime.json')
            parent_jobs=[]
            for f in labels[0]['facts']:
                prompt=run.prompt_for(processor,source[0],f['question'],old['memory_text'],False)
                key,n=run.input_identity(processor,prompt,parent_cfg)
                job=dict(key=key,prompt=prompt,prompt_tokens=n)
                parent_jobs.append(job)
                sealed_save(dict(key=key,config_sha256=digest(parent_cfg),origin='toy_parent',
                    inference=dict(prompt_tokens=n,decoded=f['answer']+'</answer>')),ref/'responses'/f'{key}.json')
            sealed_save(dict(config_sha256=digest(parent_cfg),jobs=parent_jobs),ref/'job_plan.json')
            run.compress(output,cfg,source,processor,float('inf'),0)
            run.compress(output,cfg,source,processor,float('inf'),0)
            plan=run.plan(output,cfg,source,labels,processor)
            self.assertEqual(plan['logical_rows'],8)
            cache=ReferenceCache(ref,cfg,weights)
            self.assertEqual(cache.import_responses(output,plan,processor),2)
            self.assertEqual(cache.import_responses(output,plan,processor),0)
            for job in plan['jobs']:
                path=output/'responses'/f'{job["key"]}.json'
                if not path.exists():
                    sealed_save(dict(key=job['key'],config_sha256=digest(cfg),origin='fresh_generation',
                        inference=dict(prompt_tokens=job['prompt_tokens'],decoded=job['fact']['answer']+'</answer>')),path)
                inference=sealed_load(path)['inference']
                sealed_save(run.reader._scored_row(job,inference),run.reader.row_path(output,job))
            result=run.report(output,cfg,source,plan);self.assertTrue(result['all_scored'])
            audited=audit(output,ref,analysis);self.assertTrue(audited['complete'])
            self.assertEqual(audited['unique_responses'],6)
            self.assertEqual(audited['response_origins']['verified_budget_reference_reuse'],2)
            parent_plan=sealed_load(ref/'job_plan.json')
            parent_plan['jobs'][0]['prompt']+=' tampered'
            sealed_save(parent_plan,ref/'job_plan.json')
            with self.assertRaises(ValueError):cache.import_responses(output/'bad_cache',plan,processor)
            r=sealed_load(run.memory_path(output,source[0],192))
            r['variants']['v22_precision']['core_facts'][0]['text']='tampered'
            sealed_save(r,run.memory_path(output,source[0],192))
            with self.assertRaises(ValueError):audit(output,ref,analysis)


if __name__=='__main__':unittest.main()
