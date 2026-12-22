"""Sealed controls, new inputs, response reuse, replay audit and tamper rejection."""
from pathlib import Path
import tempfile,unittest
from experiments.posthoc_cot_compression.io_utils import digest,atomic_json,file_digest
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_save,sealed_load
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence.test_pipeline import ToyProcessor
from .test_algorithm import controls,Q,R
from . import run_batch as run
from .cache import ReferenceCache
from .audit_download import audit


class PipelineTests(unittest.TestCase):
    def test_locked_precision_cache_replay_scoring_and_tamper(self):
        processor=ToyProcessor()
        count=lambda q,t,a:incremental_tokens(processor,q,t,a)
        cs=controls(count=count)
        source=[dict(id='toy',cohort='toy',dataset='2Wiki',old_question=Q,old_answer='Alice',reasoning=R,
            source_sha256=digest(R),reasoning_sha256=digest(R),use_attribute=False)]
        labels=[dict(id='toy',cohort='toy',relation_stratum='birth',facts=[
            dict(fact_id=f'toy_{i}',question=f'What year was {who} born?',answer=year)
            for i,(who,year) in enumerate((('Alice','1900'),('Bob','1910')))])]
        with tempfile.TemporaryDirectory() as tmp:
            ref=Path(tmp)/'reference';output=Path(tmp)/'new';analysis=Path(tmp)/'audit'
            ref.mkdir();output.mkdir()
            pc=dict(version=run.parent.VERSION,model_identity={'config_hashes':{}},code_identity={},
                source_hash=digest(source),evaluation_hash=digest(labels),reader_max_input_tokens=8192,
                reader_max_answer_tokens=64,max_input_tokens=8192,max_new_tokens=64)
            atomic_json(pc,ref/'run_config.json')
            weights=dict(sha256={'toy':'fake'});atomic_json(weights,ref/'vtc_weights_sha256.json')
            runtime=dict(weight_sha256=weights['sha256'],processor_hashes={})
            atomic_json(runtime,ref/'reader_runtime.json')
            case=ref/'cases/b192/toy/toy.json'
            sealed_save(dict(variants=cs),case)
            refs={run.ident(source[0],192):dict(controls=cs,reference_case=case.relative_to(ref).as_posix(),
                reference_case_sha256=file_digest(case))}
            sealed_save(dict(records=refs),output/'reference_memories.json')
            cfg={**pc,'version':run.VERSION,'budgets':[192],'conditions':list(run.CONDITIONS),
                'joint_code_identity':run.code_identity(),'ab_reference_config_sha256':file_digest(ref/'run_config.json'),
                'reference_memories_sha256':file_digest(output/'reference_memories.json')}
            for name,value in (('run_config.json',cfg),('source_only.json',source),('evaluation.json',labels),
                               ('vtc_weights_sha256.json',weights),('reader_runtime.json',runtime)):
                atomic_json(value,output/name)
            parent_jobs={}
            for f in labels[0]['facts']:
                for method in run.CONDITIONS[:3]:
                    mem=cs[method]
                    prompt=run.prompt_for(processor,source[0],f['question'],mem['memory_text'],mem['use_no_memory_prompt'])
                    key,n=run.input_identity(processor,prompt,pc)
                    parent_jobs[key]=dict(key=key,prompt=prompt,prompt_tokens=n)
                    sealed_save(dict(key=key,config_sha256=digest(pc),origin='fixture_only',
                        inference=dict(prompt_tokens=n,decoded=f['answer']+'</answer>')),ref/'responses'/f'{key}.json')
            sealed_save(dict(config_sha256=digest(pc),jobs=list(parent_jobs.values())),ref/'job_plan.json')
            run.compress(output,cfg,source,processor,float('inf'),0)
            run.compress(output,cfg,source,processor,float('inf'),0)
            plan=run.plan(output,cfg,source,labels,processor)
            self.assertEqual(plan['logical_rows'],10)
            cache=ReferenceCache(ref,cfg,weights)
            reused=cache.import_responses(output,plan,processor)
            self.assertEqual(reused,6)
            self.assertEqual(cache.import_responses(output,plan,processor),0)
            for job in plan['jobs']:
                path=output/'responses'/f'{job["key"]}.json'
                if not path.exists():
                    sealed_save(dict(key=job['key'],config_sha256=digest(cfg),origin='fresh_generation',
                        inference=dict(prompt_tokens=job['prompt_tokens'],decoded=job['fact']['answer']+'</answer>')),path)
                inference=sealed_load(path)['inference']
                sealed_save(run.reader._scored_row(job,inference),run.reader.row_path(output,job))
            self.assertTrue(run.report(output,cfg,source,plan)['all_scored'])
            result=audit(output,ref,analysis)
            self.assertTrue(result['complete'])
            self.assertEqual(result['unique_responses'],8)
            self.assertEqual(result['response_origins']['verified_budget_reference_reuse'],6)
            pp=sealed_load(ref/'job_plan.json')
            pp['jobs'][0]['prompt']+=' tampered'
            sealed_save(pp,ref/'job_plan.json')
            with self.assertRaises(ValueError):
                cache.import_responses(output/'bad_cache',plan,processor)
            rec=sealed_load(run.memory_path(output,source[0],192))
            rec['variants']['v22_combined']['combo_precision_cards'][0]['text']='tampered'
            sealed_save(rec,run.memory_path(output,source[0],192))
            with self.assertRaises(ValueError):
                audit(output,ref,analysis)


if __name__=='__main__':
    unittest.main()
