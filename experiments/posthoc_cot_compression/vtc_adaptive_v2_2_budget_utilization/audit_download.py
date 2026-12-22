"""Reconstruct budget selection and raw-response grades using sealed counts."""
import argparse
from pathlib import Path
from experiments.posthoc_cot_compression.io_utils import digest,file_digest,atomic_json
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load,prompt_for
from . import run_batch as run
from . import algorithm


class RecordedTemplate:
    def apply_chat_template(self,messages,**kwargs):
        system,user=[m['content'][0]['text'] for m in messages]
        return '[gMASK]<sop><|system|>\n'+system+'<|user|>\n'+user+'<|assistant|>\n'


def audit(output):
    cfg,source,labels=run.frozen(output,evaluation=True);refs=run.snapshot(output,cfg)
    for s in source:
        for b in cfg['budgets']:
            rec=sealed_load(run.memory_path(output,s,b));run.check_record(rec,cfg,s,b)
            old=refs[run.ident(s,b)]['record'];new=rec['variants']['v22_budget']
            if rec['variants']['v22']!=old:raise ValueError('Full baseline snapshot differs')
            costs=new['budget_evaluations']
            def count(q,t,a):
                if t==old['memory_text']:return old['placeholder_incremental_tokens']
                return costs[digest(t)]
            rebuilt=algorithm.select_memory(s['old_question'],s['reasoning'],s['old_answer'],count,
                baseline=old,budget=b,use_attribute=s['use_attribute'])
            if rebuilt!=new:raise ValueError('Reconstructed V2.2 budget selection differs')
            for e in new['budget_added_facts']:algorithm.validate_entry(e,s['reasoning'])
    p=sealed_load(output/'job_plan.json')
    if p['config_sha256']!=digest(cfg):raise ValueError('Plan config differs')
    by_id={(s['cohort'],s['id']):s for s in source}
    facts={(e['cohort'],e['id'],f['fact_id']):f for e in labels for f in e['facts']}
    expected={(e['cohort'],e['id'],f['fact_id'],b,m) for e in labels for f in e['facts'] for b in cfg['budgets'] for m in run.CONDITIONS}
    seen=[]
    for j in p['jobs']:
        s=by_id[j['cohort'],j['id']];fact=facts[j['cohort'],j['id'],j['fact']['fact_id']]
        r=sealed_load(run.memory_path(output,s,j['budget']))['variants'][j['method']]
        if j['fact']!=fact or j['prompt']!=prompt_for(RecordedTemplate(),s,fact['question'],r['memory_text'],r['use_no_memory_prompt']):
            raise ValueError('Actual prompt body or future fact differs')
        if j['memory_text_sha256']!=digest(r['memory_text']) or not 0<=j['incremental_memory_tokens']<=j['budget']:
            raise ValueError('Memory hash/recorded real-question budget differs')
        seen.append((j['cohort'],j['id'],j['fact']['fact_id'],j['budget'],j['method']))
    if len(seen)!=len(expected) or set(seen)!=expected:raise ValueError('Incomplete or duplicate logical plan')
    r=run.report(output,cfg,source,p)
    result=dict(complete=r['all_scored'],logical_rows=len(seen),raw_regrade=True,local_retokenization=False,
        original_core_and_supplements_preserved=True,plan_sha256=file_digest(output/'job_plan.json'))
    atomic_json(result,output/'offline_audit.json');print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output_dir',type=Path,default=run.OUTPUT)
    audit(p.parse_args().output_dir.resolve())
