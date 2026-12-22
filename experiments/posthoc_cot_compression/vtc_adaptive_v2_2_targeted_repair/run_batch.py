"""Original V2.2, verified budget V2.2, and failed-source repair on the same items."""
from __future__ import annotations
import argparse,csv,time
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT,RunLock,atomic_json,digest,file_digest,freeze_json,load_json
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load,sealed_save,input_identity,prompt_for
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization import run_batch as budget_run
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import run_batch as original
from experiments.posthoc_cot_compression.model_io import load_processor
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.wiki_comparison_text_gate import run_gate as reader
from . import algorithm
from .cache import ReferenceCache

BASE=PROJECT_ROOT/'outputs/posthoc_cot_compression'
OUTPUT=BASE/'vtc_adaptive_v2_2_targeted_repair_v1'
REFERENCE=BASE/'vtc_adaptive_v2_2_budget_utilization_v1'
VERSION='v22_targeted_failed_source_development_v1'
CONDITIONS=('v22','v22_budget','v22_repair')


def code_identity():
    result=budget_run.code_identity()
    root=PROJECT_ROOT/'experiments/posthoc_cot_compression'
    for p in (root/'vtc_adaptive_v2_2_targeted_repair').glob('*.py'):
        result[p.relative_to(root).as_posix()]=file_digest(p)
    return result


def ident(s,b):return budget_run.ident(s,b)
def memory_path(output,s,b):return budget_run.memory_path(output,s,b)


def prepare(reference,output,budgets):
    prior,source,labels=budget_run.frozen(reference,evaluation=True)
    report=load_json(reference/'final_report.json')
    if not report['all_scored'] or report['finished_rows']!=report['logical_rows']:
        raise ValueError('Require the completed budget-utilization experiment')
    if not set(budgets)<=set(prior['budgets']):raise ValueError('Missing same-budget completed reference')
    if len(source)!=2198 or len(labels)!=2198 or Counter(s['dataset'] for s in source)!={'2Wiki':1108,'HotpotQA':1090}:
        raise ValueError('Use the original development cohort')
    records={}
    for s in source:
        for b in budgets:
            path=budget_run.memory_path(reference,s,b);rec=sealed_load(path)
            budget_run.check_record(rec,prior,s,b)
            records[ident(s,b)]=dict(controls=rec['variants'],reference_case=path.relative_to(reference).as_posix(),
                                    reference_case_sha256=file_digest(path))
    budget_run.seal(dict(records=records),output/'reference_memories.json')
    cfg={**prior,'version':VERSION,'budgets':budgets,'conditions':list(CONDITIONS),
        'repair_code_identity':code_identity(),'budget_reference_config_sha256':file_digest(reference/'run_config.json'),
        'reference_memories_sha256':file_digest(output/'reference_memories.json'),
        'scope':'Viewed original development cohort. Preserve confirmed dual budget memories; repair only failed source evidence without future facts or model calls.'}
    freeze_json(output/'run_config.json',cfg)
    freeze_json(output/'source_only.json',source);freeze_json(output/'evaluation.json',labels)
    freeze_json(output/'vtc_weights_sha256.json',load_json(reference/'vtc_weights_sha256.json'))
    print(f'Frozen {len(source)} sources, budgets={budgets}, logical rows={len(source)*2*len(budgets)*3}')


def frozen(output,evaluation=False):
    cfg=load_json(output/'run_config.json')
    if cfg['version']!=VERSION or cfg['repair_code_identity']!=code_identity() or cfg['conditions']!=list(CONDITIONS):
        raise ValueError('Targeted repair code changed after freezing; use a new output directory')
    source=load_json(output/'source_only.json')
    if digest(source)!=cfg['source_hash']:raise ValueError('Frozen source changed')
    if not evaluation:return cfg,source
    labels=load_json(output/'evaluation.json')
    if digest(labels)!=cfg['evaluation_hash']:raise ValueError('Frozen future facts changed')
    return cfg,source,labels


def references(output,cfg):
    if file_digest(output/'reference_memories.json')!=cfg['reference_memories_sha256']:raise ValueError('Reference snapshot changed')
    return sealed_load(output/'reference_memories.json')['records']


def preflight(output):
    cfg,source=frozen(output);refs=references(output,cfg);stats={}
    for b in cfg['budgets']:
        counts=Counter();examples=[]
        for s in source:
            old=refs[ident(s,b)]['controls']['v22_budget'];ds=s['dataset']
            counts[ds+'/sources']+=1
            if not algorithm.targeted(old):
                counts[ds+'/confirmed_dual_preserved']+=1;continue
            counts[ds+'/targets']+=1
            proposed,info=algorithm.proposals(s['old_question'],s['reasoning'],old,s['use_attribute'])
            counts[ds+'/'+info['reason']]+=1
            if proposed:
                counts[ds+'/preserve_valid_single']+=bool(proposed['locked'])
                for es in proposed['groups'].values():
                    for e in es:
                        if e:counts[ds+'/candidate_route/'+e['route']]+=1
                if sum(e['dataset']==ds for e in examples)<8:
                    examples.append(dict(id=s['id'],dataset=ds,old_question=s['old_question'],
                        old_memory=old['memory_text'],proposed=proposed,diagnostic=info))
        stats[str(b)]=dict(counts=counts,examples=examples)
    result=dict(stage='source_only_repair_preflight',stats=stats,token_checked=False,accuracy_measured=False,
                note='Pairs have source evidence; no actual tokenizer fit or model score measured here.')
    atomic_json(result,output/'rule_preflight.json')
    print({b:s['counts'] for b,s in stats.items()})


def check_record(rec,cfg,s,b,reference=None):
    if (rec['config_sha256']!=digest(cfg) or rec['source_sha256']!=s['source_sha256']
            or rec['source_reasoning_sha256']!=s['reasoning_sha256'] or rec['budget']!=b):
        raise ValueError('Repair memory identity differs')
    vs=rec['variants'];old=vs['v22_budget'];new=vs['v22_repair']
    if reference and any(vs[k]!=reference[k] for k in ('v22','v22_budget')):raise ValueError('Reference control changed')
    if not algorithm.targeted(old):
        for k,v in old.items():
            if new.get(k)!=v and k!='version':raise ValueError(f'Confirmed dual record changed: {k}')
        if new['memory_text']!=old['memory_text']:raise ValueError('Confirmed dual memory changed')
    if new['repair_status']!='paired_repair':
        if new['memory_text']!=old['memory_text'] or new['core_facts']!=old['core_facts']:raise ValueError('Unrepaired source changed')
    for e in new['repair_facts']:algorithm.ev.validate_entry(e,s['reasoning'])
    if new.get('repair_preserved_single'):
        if old['core_facts'][0] not in new['core_facts'] or not new['memory_text'].startswith(old['memory_text']):
            raise ValueError('Previously confirmed single was not preserved')
    if rec['new_selection_model_calls']!=0 or new['repair_new_model_calls']!=0:raise ValueError('Unexpected selection model call')


def compress(output,cfg,source,processor,deadline,max_new):
    refs=references(output,cfg);created=0
    def priority(s):
        target=any(algorithm.targeted(refs[ident(s,b)]['controls']['v22_budget']) for b in cfg['budgets'])
        return (not target,s['cohort'],s['id'])
    # Small server smoke runs must exercise a failed-source route rather than
    # spend all requested records on already-confirmed dual controls.
    for s in sorted(source,key=priority):
        @lru_cache(maxsize=None)
        def count(q,t,a):return incremental_tokens(processor,q,t,a)
        for b in cfg['budgets']:
            path=memory_path(output,s,b);controls=refs[ident(s,b)]['controls']
            if path.exists():check_record(sealed_load(path),cfg,s,b,controls);continue
            if time.monotonic()>=deadline or (max_new and created>=max_new):
                print('Compression paused; repeat command');return
            prior=controls['v22_budget'];start=time.perf_counter()
            n=count(s['old_question'],prior['memory_text'],s['old_answer']) if prior['memory_text'] else 0
            if n!=prior['placeholder_incremental_tokens']:raise ValueError('Reference tokenizer count changed')
            repaired=algorithm.select_memory(s['old_question'],s['reasoning'],s['old_answer'],count,
                        baseline=prior,budget=b,use_attribute=s['use_attribute'])
            record=dict(id=s['id'],cohort=s['cohort'],dataset=s['dataset'],budget=b,
                source_sha256=s['source_sha256'],source_reasoning_sha256=s['reasoning_sha256'],config_sha256=digest(cfg),
                variants={**controls,'v22_repair':repaired},new_selection_model_calls=0,
                selection_seconds=time.perf_counter()-start)
            check_record(record,cfg,s,b,controls);sealed_save(record,path);created+=1
            if max_new or created%200==0:print(f'{created}: {s["id"]}/b{b} {repaired["repair_status"]}',flush=True)
    print(f'Memories complete: {len(source)*len(cfg["budgets"])}')


def plan(output,cfg,source,labels,processor):
    records={};hashes={};refs=references(output,cfg)
    for s in source:
        for b in cfg['budgets']:
            path=memory_path(output,s,b);rec=sealed_load(path);check_record(rec,cfg,s,b,refs[ident(s,b)]['controls'])
            records[ident(s,b)]=rec;hashes[path.relative_to(output).as_posix()]=file_digest(path)
    destination=output/'job_plan.json'
    if destination.exists():
        old=sealed_load(destination)
        if old['config_sha256']!=digest(cfg) or old['memory_hashes']!=hashes:raise ValueError('Existing plan changed')
        return old
    by_id={(s['cohort'],s['id']):s for s in source};jobs=[]
    for e in labels:
        s=by_id[e['cohort'],e['id']]
        for f in e['facts']:
            _,n0=input_identity(processor,prompt_for(processor,s,f['question'],'',True),cfg)
            for b in cfg['budgets']:
                for method,rec in records[ident(s,b)]['variants'].items():
                    prompt=prompt_for(processor,s,f['question'],rec['memory_text'],rec['use_no_memory_prompt'])
                    key,n=input_identity(processor,prompt,cfg)
                    if not 0<=n-n0<=b or n>cfg['max_input_tokens']:
                        raise ValueError(f'Actual future-question budget violation: {s["id"]}/{method}/b{b}; no reselection')
                    jobs.append(dict(key=key,cohort=s['cohort'],dataset=s['dataset'],id=s['id'],fact=f,
                        relation_stratum=e['relation_stratum'],budget=b,method=method,condition=f'b{b}_{method}',
                        prompt=prompt,prompt_tokens=n,incremental_memory_tokens=n-n0,
                        source_sha256=s['source_sha256'],memory_text_sha256=digest(rec['memory_text'])))
    result=dict(config_sha256=digest(cfg),memory_hashes=hashes,jobs=jobs,logical_rows=len(jobs),unique_inputs=len({j['key'] for j in jobs}))
    sealed_save(result,destination);return result


def report(output,cfg,source,p):
    rows=[]
    for path,h in p['memory_hashes'].items():
        if file_digest(output/path)!=h:raise ValueError('Memory changed after plan')
    for j in p['jobs']:
        path=reader.row_path(output,j)
        if not path.exists():continue
        row=sealed_load(path);raw=sealed_load(output/'responses'/f'{j["key"]}.json')
        if raw['key']!=j['key'] or raw['config_sha256']!=digest(cfg) or row!=reader._scored_row(j,raw['inference']):
            raise ValueError('Raw response identity or regrade differs')
        rows.append(dict(**row,dataset=j['dataset'],cohort=j['cohort'],budget=j['budget'],method=j['method']))
    grouped=defaultdict(list)
    for r in rows:
        for ds in (r['dataset'],'Overall'):grouped[f'{ds}/b{r["budget"]}/{r["method"]}'].append(r)
    indexed={(r['cohort'],r['fact_id'],r['budget'],r['method']):r for r in rows};paired={}
    for ds in ('2Wiki','HotpotQA','Overall'):
        for b in cfg['budgets']:
            for control in ('v22','v22_budget'):
                counts=Counter(wins=0,ties=0,losses=0)
                for r in rows:
                    if r['method']!='v22_repair' or r['budget']!=b or (ds!='Overall' and r['dataset']!=ds):continue
                    old=indexed.get((r['cohort'],r['fact_id'],b,control))
                    if old:counts['wins' if r['em']>old['em'] else 'losses' if r['em']<old['em'] else 'ties']+=1
                paired[f'{ds}/b{b}/repair_vs_{control}']=dict(counts)
    selection=Counter()
    for s in source:
        for b in cfg['budgets']:
            rec=sealed_load(memory_path(output,s,b));new=rec['variants']['v22_repair'];old=rec['variants']['v22_budget'];prefix=f'{s["dataset"]}/b{b}'
            selection[prefix+'/status/'+new['repair_status']]+=1
            selection[prefix+'/changed_sources']+=new['memory_text']!=old['memory_text']
            selection[prefix+'/new_paired_evidence_sources']+=new['repair_status']=='paired_repair'
            if new['repair_status']=='paired_repair':
                selection[prefix+'/preserved_confirmed_single']+=bool(new['repair_preserved_single'])
                for entry in new['repair_facts']:selection[prefix+'/selected_route/'+entry['route']]+=1
    result=dict(version=VERSION,all_scored=len(rows)==p['logical_rows'],finished_rows=len(rows),logical_rows=p['logical_rows'],
        metrics={k:budget_run.metric(v) for k,v in grouped.items()},paired=paired,selection=dict(selection),new_selection_model_calls=0)
    atomic_json(result,output/'final_report.json')
    if rows:
        with (output/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# V2.2 失败来源定向修复对照','',f'完成 {len(rows)}/{p["logical_rows"]}；all_scored={result["all_scored"]}。','',
        '| 数据集/预算/条件 | Strict EM | F1 | 双题全对 | 平均新增 Token |','|---|---:|---:|---:|---:|']
    for key,m in sorted(result['metrics'].items()):
        lines.append(f'| {key} | {m["correct"]:.0f}/{m["facts"]} ({m["strict_em"]:.2%}) | {m["f1"]:.4f} | {m["both_correct"]}/{m["sources"]} | {m["mean_incremental_tokens"]:.2f} |')
    lines+=['','| 对照 | 错转对 | 平 | 对转错 |','|---|---:|---:|---:|']
    for k,v in paired.items():lines.append(f'| {k} | {v["wins"]} | {v["ties"]} | {v["losses"]} |')
    lines+=['','规则确认双侧不等于语义正确或真实提分，完整预测与原始响应需另行核验。']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Scored {len(rows)}/{p["logical_rows"]}; complete={result["all_scored"]}');return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('prepare','preflight','compress','plan','score','report'))
    ap.add_argument('--reference_dir',type=Path,default=REFERENCE)
    ap.add_argument('--output_dir',type=Path,default=OUTPUT)
    ap.add_argument('--budgets',type=int,nargs='+',default=[128,192,256])
    ap.add_argument('--model_path',type=Path,default=PROJECT_ROOT.parent/'models/VTC-R1-Glyph')
    ap.add_argument('--max_runtime_hours',type=float,default=2)
    ap.add_argument('--max_new_memories',type=int,default=0);ap.add_argument('--max_new_calls',type=int,default=0)
    ap.add_argument('--retry_errors',action='store_true');a=ap.parse_args()
    if a.max_runtime_hours<=0 or min(a.max_new_memories,a.max_new_calls)<0 or any(b<4 for b in a.budgets):ap.error('Invalid limit')
    output=a.output_dir.resolve()
    with RunLock(output):
        if a.stage=='prepare':prepare(a.reference_dir.resolve(),output,sorted(set(a.budgets)));return
        if a.stage=='preflight':preflight(output);return
        if a.stage=='compress':cfg,source=frozen(output)
        else:cfg,source,labels=frozen(output,evaluation=True)
        if a.stage=='report':report(output,cfg,source,sealed_load(output/'job_plan.json'));return
        model=a.model_path.resolve();original.processor_check(cfg,model);weights=original.weight_hashes(model,output)
        if weights['sha256']!=cfg['expected_vtc_weight_sha256']:raise ValueError('VTC weights differ')
        processor=load_processor(model);deadline=time.monotonic()+a.max_runtime_hours*3600
        if a.stage=='compress':compress(output,cfg,source,processor,deadline,a.max_new_memories);return
        cache=ReferenceCache(a.reference_dir.resolve(),cfg,weights);runtime=cache.check_runtime()
        p=plan(output,cfg,source,labels,processor);cache.import_responses(output,p,processor)
        keys={j['key'] for j in p['jobs']};cached=sum((output/'responses'/f'{k}.json').exists() for k in keys)
        atomic_json(dict(logical_rows=p['logical_rows'],unique_inputs=p['unique_inputs'],cached_responses=cached,
            remaining_gpu_calls_upper_bound=len(keys)-cached),output/'plan_summary.json')
        if a.stage=='plan':print(load_json(output/'plan_summary.json'));return
        freeze_json(output/'reader_runtime.json',runtime)
        try:reader.score(output,cfg,p,processor,model,deadline=deadline,max_new_calls=a.max_new_calls,retry_errors=a.retry_errors)
        finally:report(output,cfg,source,p)


if __name__=='__main__':main()
