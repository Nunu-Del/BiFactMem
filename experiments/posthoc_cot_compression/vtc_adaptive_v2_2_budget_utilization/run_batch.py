"""Compare complete frozen V2.2 against V2.2 with additional budgeted facts."""
from __future__ import annotations
import argparse,csv,time
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT,RunLock,atomic_json,digest,file_digest,freeze_json,load_json
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load,sealed_save,prompt_for,input_identity
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import run_batch as v22
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_ablation.cache import Cache
from experiments.posthoc_cot_compression.model_io import load_processor
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.wiki_comparison_text_gate import run_gate as reader
from . import algorithm

BASE=PROJECT_ROOT/'outputs/posthoc_cot_compression'
OUTPUT=BASE/'vtc_adaptive_v2_2_budget_utilization_v1'
VERSION='v22_budget_utilization_development_v1'
CONDITIONS=('v22','v22_budget')


def code_identity():
    result=v22.code_identity()
    root=PROJECT_ROOT/'experiments/posthoc_cot_compression'
    for p in (root/'vtc_adaptive_v2_2_budget_utilization').glob('*.py'):
        result[p.relative_to(root).as_posix()]=file_digest(p)
    result['vtc_adaptive_v2_2_ablation/cache.py']=file_digest(root/'vtc_adaptive_v2_2_ablation/cache.py')
    return result


def ident(s,b):return f"b{b}/{s['cohort']}/{s['id']}"


def memory_path(output,s,b):return output/'cases'/f'b{b}'/s['cohort']/f"{s['id']}.json"


def seal(data,path):
    if path.exists():
        if sealed_load(path)!=data:raise ValueError(f'Frozen data changed: {path}')
    else:sealed_save(data,path)


def prepare(reference,output,budgets):
    old=load_json(reference/'run_config.json')
    if old['version']!=v22.VERSION or old['v2_code_identity']!=v22.code_identity():
        raise ValueError('Require the unchanged frozen V2.2 baseline')
    if not set(budgets)<=set(old['budgets']):raise ValueError('Missing same-budget frozen V2.2 baseline')
    source=load_json(reference/'source_only.json');labels=load_json(reference/'evaluation.json')
    if (digest(source)!=old['source_hash'] or digest(labels)!=old['evaluation_hash'] or len(source)!=2198
            or Counter(s['dataset'] for s in source)!={'2Wiki':1108,'HotpotQA':1090}
            or [(s['cohort'],s['id']) for s in source]!=[(e['cohort'],e['id']) for e in labels]
            or len({(s['cohort'],s['id']) for s in source})!=2198
            or any(digest(s['reasoning'])!=s['reasoning_sha256'] for s in source)
            or any(len(e['facts'])!=2 for e in labels)):
        raise ValueError('Use the aligned complete original development cohort')
    records={}
    for s in source:
        for b in budgets:
            p=v22.memory_path(reference,s,b);r=sealed_load(p)
            if (r['config_sha256']!=digest(old) or r['source_sha256']!=s['source_sha256']
                    or r['source_reasoning_sha256']!=s['reasoning_sha256'] or r['budget']!=b):
                raise ValueError(f'Sealed V2.2 reference changed: {p}')
            for e in algorithm.all_entries(r):algorithm.validate_entry(e,s['reasoning'])
            records[ident(s,b)]=dict(record=r,reference_file=p.relative_to(reference).as_posix(),reference_file_sha256=file_digest(p))
    seal(dict(records=records),output/'baseline_memories.json')
    cfg={**old,'version':VERSION,'budgets':budgets,'conditions':list(CONDITIONS),
        'budget_code_identity':code_identity(),'reference_config_sha256':file_digest(reference/'run_config.json'),
        'baseline_memories_sha256':file_digest(output/'baseline_memories.json'),
        'expected_vtc_weight_sha256':load_json(reference/'vtc_weights_sha256.json')['sha256'],
        'scope':'Viewed development sources; preserve complete same-budget V2.2 memory, maximize original-score proxy of additional source facts within ceiling. No V2.3 selection or new LLM calls.'}
    freeze_json(output/'run_config.json',cfg);freeze_json(output/'source_only.json',source);freeze_json(output/'evaluation.json',labels)
    print(f'Frozen {len(source)} sources; budgets={budgets}; logical rows={len(source)*2*len(budgets)*2}')


def frozen(output,evaluation=False):
    cfg=load_json(output/'run_config.json')
    if cfg['version']!=VERSION or cfg['budget_code_identity']!=code_identity() or cfg['conditions']!=list(CONDITIONS):
        raise ValueError('Frozen V2.2 budget experiment code changed; use a new output directory')
    source=load_json(output/'source_only.json')
    if digest(source)!=cfg['source_hash']:raise ValueError('Source-only input changed')
    if not evaluation:return cfg,source
    labels=load_json(output/'evaluation.json')
    if digest(labels)!=cfg['evaluation_hash']:raise ValueError('Evaluation input changed')
    return cfg,source,labels


def snapshot(output,cfg):
    if file_digest(output/'baseline_memories.json')!=cfg['baseline_memories_sha256']:raise ValueError('Baseline snapshot changed')
    return sealed_load(output/'baseline_memories.json')['records']


def preflight(output):
    cfg,source=frozen(output);refs=snapshot(output,cfg);stats={}
    for b in cfg['budgets']:
        counts=Counter();lengths=defaultdict(list);examples=[]
        for s in source:
            r=refs[ident(s,b)]['record'];ds=s['dataset']
            pool,reject=algorithm.candidates(s['old_question'],s['reasoning'],r,s['use_attribute'])
            lengths[ds].append(r['placeholder_incremental_tokens'])
            counts[ds+'/sources']+=1;counts[ds+'/old_supplement_sources']+=bool(r['supplement_facts'])
            counts[ds+'/sources_with_addition_candidates']+=bool(pool)
            counts[ds+'/addition_candidates']+=len(pool)
            for k,n in reject.items():
                if isinstance(n,int) and k!='candidate_search_limit':counts[ds+'/'+k]+=n
            if pool and len(examples)<12:
                examples.append(dict(id=s['id'],dataset=ds,original_memory=r['memory_text'],candidates=pool))
        stats[str(b)]=dict(counts=dict(counts),
            baseline={ds:dict(mean_recorded_placeholder=sum(v)/len(v),mean_remaining_to_selection_cap=b-3-sum(v)/len(v)) for ds,v in lengths.items()},examples=examples)
    result=dict(stage='source_only_preflight',stats=stats,search_limits=dict(max_candidates=algorithm.MAX_CANDIDATES,beam_width=algorithm.BEAM_WIDTH),
                local_token_verified=False,accuracy_measured=False)
    atomic_json(result,output/'rule_preflight.json')
    print({b:{'counts':s['counts'],'baseline':s['baseline']} for b,s in stats.items()})


def check_record(rec,cfg,s,b):
    if (rec['config_sha256']!=digest(cfg) or rec['source_sha256']!=s['source_sha256']
            or rec['source_reasoning_sha256']!=s['reasoning_sha256'] or rec['budget']!=b):
        raise ValueError('Memory identity changed')
    old,new=rec['variants']['v22'],rec['variants']['v22_budget']
    for k in ('core_facts','supplement_facts','fallback_facts'):
        if old.get(k,[])!=new.get(k,[]):raise ValueError(f'Frozen V2.2 {k} changed')
    expected=algorithm.render(old['memory_text'],new['budget_added_facts'])
    if new['memory_text']!=expected:raise ValueError('Original full memory was edited or added text differs')
    if rec['new_model_calls']!=0:raise ValueError('Unexpected model calls during selection')


def compress(output,cfg,source,processor,deadline,max_new):
    refs=snapshot(output,cfg);created=0
    for s in source:
        @lru_cache(maxsize=None)
        def count(q,t,a):return incremental_tokens(processor,q,t,a)
        for b in cfg['budgets']:
            path=memory_path(output,s,b)
            if path.exists():check_record(sealed_load(path),cfg,s,b);continue
            if time.monotonic()>=deadline or (max_new and created>=max_new):
                print('Compression paused; repeat the same command');return
            old=refs[ident(s,b)]['record'];start=time.perf_counter()
            n=count(s['old_question'],old['memory_text'],s['old_answer']) if old['memory_text'] else 0
            if n!=old['placeholder_incremental_tokens']:raise ValueError('Baseline tokenizer count differs')
            new=algorithm.select_memory(s['old_question'],s['reasoning'],s['old_answer'],count,
                baseline=old,budget=b,use_attribute=s['use_attribute'])
            rec=dict(cohort=s['cohort'],dataset=s['dataset'],id=s['id'],budget=b,
                source_sha256=s['source_sha256'],source_reasoning_sha256=s['reasoning_sha256'],
                config_sha256=digest(cfg),variants=dict(v22=old,v22_budget=new),new_model_calls=0,
                compression_seconds=time.perf_counter()-start,
                baseline_provenance={k:v for k,v in refs[ident(s,b)].items() if k!='record'})
            check_record(rec,cfg,s,b);sealed_save(rec,path);created+=1
            if created%100==0 or max_new:print(f'{created}: {s["id"]}/b{b} added={len(new["budget_added_facts"])}',flush=True)
    print(f'Memories complete: {len(source)*len(cfg["budgets"])}')


def plan(output,cfg,source,labels,processor):
    records={};hashes={}
    for s in source:
        for b in cfg['budgets']:
            path=memory_path(output,s,b);r=sealed_load(path);check_record(r,cfg,s,b)
            records[ident(s,b)]=r;hashes[path.relative_to(output).as_posix()]=file_digest(path)
    destination=output/'job_plan.json'
    if destination.exists():
        old=sealed_load(destination)
        if old['config_sha256']!=digest(cfg) or old['memory_hashes']!=hashes:raise ValueError('Existing plan changed')
        return old
    source_by_id={(s['cohort'],s['id']):s for s in source};jobs=[]
    for e in labels:
        s=source_by_id[e['cohort'],e['id']]
        for f in e['facts']:
            _,n0=input_identity(processor,prompt_for(processor,s,f['question'],'',True),cfg)
            for b in cfg['budgets']:
                for method,r in records[ident(s,b)]['variants'].items():
                    prompt=prompt_for(processor,s,f['question'],r['memory_text'],r['use_no_memory_prompt'])
                    key,n=input_identity(processor,prompt,cfg)
                    if not 0<=n-n0<=b or n>cfg['max_input_tokens']:
                        raise ValueError(f'Sealed memory over real-question limit: {s["id"]}/{method}/b{b}; do not reselect')
                    jobs.append(dict(key=key,cohort=s['cohort'],dataset=s['dataset'],id=s['id'],
                        fact=f,relation_stratum=e['relation_stratum'],condition=f'b{b}_{method}',method=method,budget=b,
                        prompt=prompt,prompt_tokens=n,incremental_memory_tokens=n-n0,
                        source_sha256=s['source_sha256'],memory_text_sha256=digest(r['memory_text'])))
    result=dict(config_sha256=digest(cfg),memory_hashes=hashes,jobs=jobs,logical_rows=len(jobs),unique_inputs=len({j['key'] for j in jobs}))
    sealed_save(result,destination);return result


def metric(rows):
    g=defaultdict(list)
    for r in rows:g[r['cohort'],r['id']].append(r['em'])
    return dict(facts=len(rows),sources=len(g),correct=sum(r['em'] for r in rows),
        strict_em=sum(r['em'] for r in rows)/len(rows),f1=sum(r['f1'] for r in rows)/len(rows),
        both_correct=sum(len(v)==2 and all(v) for v in g.values()),
        both_correct_rate=sum(len(v)==2 and all(v) for v in g.values())/len(g),
        mean_incremental_tokens=sum(r['incremental_memory_tokens'] for r in rows)/len(rows))


def report(output,cfg,source,p):
    for path,sha in p['memory_hashes'].items():
        if file_digest(output/path)!=sha:raise ValueError('Memory changed after planning')
    rows=[]
    for j in p['jobs']:
        path=reader.row_path(output,j)
        if not path.exists():continue
        row=sealed_load(path);raw=sealed_load(output/'responses'/f'{j["key"]}.json')
        if raw['key']!=j['key'] or raw['config_sha256']!=digest(cfg):raise ValueError('Raw response identity changed')
        if row!=reader._scored_row(j,raw['inference']):raise ValueError('Raw regrade differs')
        rows.append(dict(**row,dataset=j['dataset'],cohort=j['cohort'],method=j['method'],budget=j['budget']))
    groups=defaultdict(list)
    for r in rows:
        for ds in (r['dataset'],'Overall'):groups[f'{ds}/b{r["budget"]}/{r["method"]}'].append(r)
    indexed={(r['cohort'],r['fact_id'],r['budget'],r['method']):r for r in rows};paired={}
    for ds in ('2Wiki','HotpotQA','Overall'):
        for b in cfg['budgets']:
            c=Counter(wins=0,ties=0,losses=0)
            for r in rows:
                if r['budget']!=b or r['method']!='v22_budget' or (ds!='Overall' and r['dataset']!=ds):continue
                old=indexed.get((r['cohort'],r['fact_id'],b,'v22'))
                if old:c['wins' if r['em']>old['em'] else 'losses' if r['em']<old['em'] else 'ties']+=1
            paired[f'{ds}/b{b}']=dict(c)
    selection=Counter()
    for s in source:
        for b in cfg['budgets']:
            r=sealed_load(memory_path(output,s,b));new=r['variants']['v22_budget'];prefix=f'{s["dataset"]}/b{b}'
            selection[prefix+'/changed_sources']+=new['memory_text']!=r['variants']['v22']['memory_text']
            selection[prefix+'/added_entries']+=len(new['budget_added_facts'])
            for e in new['budget_added_facts']:selection[prefix+'/representation/'+e['representation']]+=1
    result=dict(version=VERSION,all_scored=len(rows)==p['logical_rows'],finished_rows=len(rows),logical_rows=p['logical_rows'],
        metrics={k:metric(v) for k,v in groups.items()},paired=paired,selection=dict(selection),new_selection_model_calls=0)
    atomic_json(result,output/'final_report.json')
    if rows:
        with (output/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# V2.2 预算内信息补充对照','',f'完成 {len(rows)}/{p["logical_rows"]}；all_scored={result["all_scored"]}。',
        '','| 数据集/预算/条件 | Strict EM | F1 | 双题全对 | 平均新增 Token |','|---|---:|---:|---:|---:|']
    for k,m in sorted(result['metrics'].items()):
        lines.append(f'| {k} | {m["correct"]:.0f}/{m["facts"]} ({m["strict_em"]:.2%}) | {m["f1"]:.4f} | {m["both_correct"]}/{m["sources"]} | {m["mean_incremental_tokens"]:.2f} |')
    lines+=['','主要评价同上限下的读回准确率和事实保留；Token 更少不是成功标准。','',
            '| 配对：补充后相对原 V2.2 | 错转对 | 平 | 对转错 |','|---|---:|---:|---:|']
    for k,v in paired.items():lines.append(f'| {k} | {v["wins"]} | {v["ties"]} | {v["losses"]} |')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Scored {len(rows)}/{p["logical_rows"]}; complete={result["all_scored"]}');return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('prepare','preflight','compress','plan','score','report'))
    ap.add_argument('--reference_dir',type=Path,default=BASE/'vtc_adaptive_v2_2')
    ap.add_argument('--output_dir',type=Path,default=OUTPUT)
    ap.add_argument('--budgets',type=int,nargs='+',default=[128,192,256])
    ap.add_argument('--model_path',type=Path,default=PROJECT_ROOT.parent/'models/VTC-R1-Glyph')
    ap.add_argument('--max_runtime_hours',type=float,default=2)
    ap.add_argument('--max_new_memories',type=int,default=0);ap.add_argument('--max_new_calls',type=int,default=0)
    ap.add_argument('--retry_errors',action='store_true');a=ap.parse_args()
    if a.max_runtime_hours<=0 or min(a.max_new_memories,a.max_new_calls)<0 or any(b<4 for b in a.budgets):ap.error('Invalid limit or budget')
    output=a.output_dir.resolve()
    with RunLock(output):
        if a.stage=='prepare':prepare(a.reference_dir.resolve(),output,sorted(set(a.budgets)));return
        if a.stage=='preflight':preflight(output);return
        if a.stage=='compress':cfg,source=frozen(output)
        else:cfg,source,labels=frozen(output,evaluation=True)
        if a.stage=='report':report(output,cfg,source,sealed_load(output/'job_plan.json'));return
        model=a.model_path.resolve();v22.processor_check(cfg,model);weights=v22.weight_hashes(model,output)
        if weights['sha256']!=cfg['expected_vtc_weight_sha256']:raise ValueError('VTC weight shards changed')
        processor=load_processor(model);deadline=time.monotonic()+a.max_runtime_hours*3600
        if a.stage=='compress':compress(output,cfg,source,processor,deadline,a.max_new_memories);return
        cache=Cache(a.reference_dir.resolve(),cfg,weights);runtime=cache.check_runtime()
        p=plan(output,cfg,source,labels,processor);cache.import_responses(output,p,processor)
        keys={j['key'] for j in p['jobs']};cached=sum((output/'responses'/f'{k}.json').exists() for k in keys)
        atomic_json(dict(logical_rows=p['logical_rows'],unique_inputs=p['unique_inputs'],cached_responses=cached,
            remaining_gpu_calls_upper_bound=len(keys)-cached),output/'plan_summary.json')
        if a.stage=='plan':print(load_json(output/'plan_summary.json'));return
        freeze_json(output/'reader_runtime.json',runtime)
        try:reader.score(output,cfg,p,processor,model,deadline=deadline,max_new_calls=a.max_new_calls,retry_errors=a.retry_errors)
        finally:report(output,cfg,source,p)


if __name__=='__main__':main()
