"""Four-way sealed V2.2 development experiment: baseline, protection, A, B."""
from __future__ import annotations
import argparse, csv, time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT, RunLock, atomic_json, digest, file_digest, freeze_json, load_json
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load, sealed_save, input_identity, prompt_for
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair import run_batch as parent
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import run_batch as original
from experiments.posthoc_cot_compression.model_io import load_processor
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.wiki_comparison_text_gate import run_gate as reader
from . import algorithm, protection
from .cache import ReferenceCache

BASE = PROJECT_ROOT/'outputs/posthoc_cot_compression'
OUTPUT = BASE/'vtc_adaptive_v2_2_precision_evidence_v1'
REFERENCE = BASE/'vtc_adaptive_v2_2_targeted_repair_v1'
VERSION = 'v22_precision_evidence_independent_ab_development_v1'
CONDITIONS = ('v22_repair','v22_protected','v22_precision','v22_evidence')
ident = parent.ident
memory_path = parent.memory_path
budget_run = parent.budget_run


def code_identity():
    result = parent.code_identity()
    root = PROJECT_ROOT/'experiments/posthoc_cot_compression'
    for path in (root/'vtc_adaptive_v2_2_precision_evidence').glob('*.py'):
        result[path.relative_to(root).as_posix()] = file_digest(path)
    return result


def prepare(reference, output, budgets):
    prior, source, labels = parent.frozen(reference, evaluation=True)
    report = load_json(reference/'final_report.json')
    if not report['all_scored'] or report['finished_rows'] != report['logical_rows']:
        raise ValueError('Require the completed targeted-repair reference')
    if not set(budgets) <= set(prior['budgets']):
        raise ValueError('Need completed same-budget controls')
    if len(source) != 2198 or len(labels) != 2198 or Counter(s['dataset'] for s in source) != {'2Wiki':1108,'HotpotQA':1090}:
        raise ValueError('Require the unchanged development cohort')
    if [(s['cohort'],s['id']) for s in source] != [(e['cohort'],e['id']) for e in labels]:
        raise ValueError('Source/evaluation alignment differs')
    refs = parent.references(reference,prior)
    records = {}
    for s in source:
        for b in budgets:
            path = memory_path(reference,s,b)
            rec = sealed_load(path)
            parent.check_record(rec,prior,s,b,refs[ident(s,b)]['controls'])
            records[ident(s,b)] = dict(controls=rec['variants'],
                reference_case=path.relative_to(reference).as_posix(),reference_case_sha256=file_digest(path))
    budget_run.seal(dict(records=records),output/'reference_memories.json')
    cfg = {**prior,'version':VERSION,'budgets':budgets,'conditions':list(CONDITIONS),
        'ab_code_identity':code_identity(),'repair_reference_config_sha256':file_digest(reference/'run_config.json'),
        'reference_memories_sha256':file_digest(output/'reference_memories.json'),
        'scope':'Viewed development cohort; shared rule fixes, independent selected-value precision A and variable-granularity evidence B; no new selection LLM calls.',
        'ab_protocol':dict(placeholder_reserve=3,precision='selected_unmodified_source_date',
            evidence_max_blocks_per_side=algorithm.MAX_BLOCKS_PER_SIDE,combined_ab=False)}
    freeze_json(output/'run_config.json',cfg)
    freeze_json(output/'source_only.json',source)
    freeze_json(output/'evaluation.json',labels)
    freeze_json(output/'vtc_weights_sha256.json',load_json(reference/'vtc_weights_sha256.json'))
    print(f'Frozen {len(source)} sources; budgets={budgets}; logical rows={len(source)*2*len(budgets)*4}')


def frozen(output,evaluation=False):
    cfg = load_json(output/'run_config.json')
    if cfg['version'] != VERSION or cfg['ab_code_identity'] != code_identity() or cfg['conditions'] != list(CONDITIONS):
        raise ValueError('Frozen A/B code changed; use a new experiment directory')
    source = load_json(output/'source_only.json')
    if digest(source) != cfg['source_hash']:
        raise ValueError('Frozen source changed')
    if not evaluation:
        return cfg, source
    labels = load_json(output/'evaluation.json')
    if digest(labels) != cfg['evaluation_hash']:
        raise ValueError('Frozen future facts changed')
    return cfg,source,labels


def references(output,cfg):
    if file_digest(output/'reference_memories.json') != cfg['reference_memories_sha256']:
        raise ValueError('Reference snapshot changed')
    return sealed_load(output/'reference_memories.json')['records']


def preflight(output):
    cfg,source = frozen(output)
    refs = references(output,cfg)
    stats = {}
    for b in cfg['budgets']:
        counts = Counter()
        examples = []
        for s in source:
            controls = refs[ident(s,b)]['controls']
            old = controls['v22_repair']
            prefix = s['dataset']+'/'
            counts[prefix+'sources'] += 1
            proposed, diag = protection.repair.proposals(s['old_question'],s['reasoning'],controls['v22_budget'],s['use_attribute'])
            counts[prefix+'protection/'+diag['reason']] += 1
            cards,_ = algorithm.precision_candidates(s['old_question'],s['reasoning'],old,s['use_attribute'])
            blocks,info = algorithm.block_candidates(s['old_question'],s['reasoning'],old,s['use_attribute'])
            counts[prefix+'precision_sources'] += bool(cards)
            counts[prefix+'precision_cards'] += len(cards)
            counts[prefix+'year_only_cards'] += sum(e['precision']=='year only' for e in cards)
            counts[prefix+'block_sources'] += bool(blocks and any(blocks.values()))
            counts[prefix+'block_candidates'] += sum(map(len,blocks.values()))
            counts[prefix+'unconfirmed_full_trace_to_token_check'] += old['coverage_status'] != 'both'
            if len(examples)<8 and (cards or blocks and any(blocks.values())):
                examples.append(dict(id=s['id'],dataset=s['dataset'],old_question=s['old_question'],
                    precision_cards=cards,block_diagnostic=info,protection_diagnostic=diag))
        stats[str(b)] = dict(counts=dict(counts),examples=examples)
    result = dict(stage='source_only_rules_before_server_tokenization',stats=stats,token_checked=False,accuracy_measured=False,
        note='Counts use the current repaired baseline before shared protection reselection. Final adopted counts require the exact server tokenizer. No predicted gains.')
    atomic_json(result,output/'rule_preflight.json')
    print({b:v['counts'] for b,v in stats.items()})


def select_all(s, b, controls, count):
    kwargs = dict(budget=b,use_attribute=s['use_attribute'])
    protected = protection.select(s['old_question'],s['reasoning'],s['old_answer'],count,controls=controls,**kwargs)
    return dict(v22_repair=controls['v22_repair'],v22_protected=protected,
        v22_precision=algorithm.select_precision(s['old_question'],s['reasoning'],s['old_answer'],count,baseline=protected,**kwargs),
        v22_evidence=algorithm.select_evidence(s['old_question'],s['reasoning'],s['old_answer'],count,baseline=protected,**kwargs))


def check_record(rec,cfg,s,b,reference=None):
    if (rec['config_sha256'] != digest(cfg) or rec['source_sha256'] != s['source_sha256']
        or rec['source_reasoning_sha256'] != s['reasoning_sha256'] or rec['budget'] != b
        or set(rec['variants']) != set(CONDITIONS) or rec['new_selection_model_calls'] != 0):
        raise ValueError('A/B memory identity differs')
    vs = rec['variants']
    if reference is not None and vs['v22_repair'] != reference['v22_repair']:
        raise ValueError('Audited baseline changed')
    protected = vs['v22_protected']
    for method in CONDITIONS[2:]:
        v = vs[method]
        if v['core_facts'] != protected['core_facts'] or v['ab_core_sha256'] != digest(protected['core_facts']):
            raise ValueError('Protected core changed')
        if v['ab_baseline_memory_sha256'] != digest(protected['memory_text']) or v['ab_new_model_calls'] != 0:
            raise ValueError('Invalid A/B baseline or model calls')
        if v['ab_status'] != 'full_source_fallback' and not v['memory_text'].startswith(protected['memory_text']):
            raise ValueError('Existing memory prefix was lost')
        for entry in v['ab_selected']:
            algorithm.validate_selected(entry,s['reasoning'])
        if not 0 <= v['placeholder_incremental_tokens'] <= b-3:
            raise ValueError('Placeholder budget exceeded')
    if protected['repair_new_model_calls'] != 0:
        raise ValueError('Unexpected protection model call')


def compress(output,cfg,source,processor,deadline,max_new):
    refs = references(output,cfg)
    created = 0
    # Smoke runs start on failed-source cases so they exercise the new paths.
    ordered = sorted(source,key=lambda s:(all(refs[ident(s,b)]['controls']['v22_repair']['coverage_status']=='both'
        for b in cfg['budgets']),s['cohort'],s['id']))
    for s in ordered:
        @lru_cache(maxsize=None)
        def count(q,t,a):
            return incremental_tokens(processor,q,t,a)
        for b in cfg['budgets']:
            path = memory_path(output,s,b)
            controls = refs[ident(s,b)]['controls']
            if path.exists():
                check_record(sealed_load(path),cfg,s,b,controls)
                continue
            if time.monotonic()>=deadline or max_new and created>=max_new:
                print('Compression paused; repeat the command')
                return
            prior = controls['v22_repair']
            if (count(s['old_question'],prior['memory_text'],s['old_answer']) if prior['memory_text'] else 0) != prior['placeholder_incremental_tokens']:
                raise ValueError('Reference tokenizer count changed')
            start = time.perf_counter()
            variants = select_all(s,b,controls,count)
            rec = dict(id=s['id'],cohort=s['cohort'],dataset=s['dataset'],budget=b,variants=variants,
                source_sha256=s['source_sha256'],source_reasoning_sha256=s['reasoning_sha256'],
                config_sha256=digest(cfg),new_selection_model_calls=0,selection_seconds=time.perf_counter()-start)
            check_record(rec,cfg,s,b,controls)
            sealed_save(rec,path)
            created += 1
            if max_new or created%200==0:
                print(f'{created}: {s["id"]}/b{b} A={variants["v22_precision"]["ab_status"]} B={variants["v22_evidence"]["ab_status"]}',flush=True)
    print(f'Memories complete: {len(source)*len(cfg["budgets"])}')


# The parent plan function resolves check_record/references through its globals.
# A private clone reuses that exact uniform prompt/budget verification without
# mutating the parent module or accepting future questions during compression.
def plan(output,cfg,source,labels,processor):
    runner = protection.fork(parent,check_record=check_record,references=references)
    return runner.plan(output,cfg,source,labels,processor)


def paired_stats(rows,budgets):
    index = {(r['cohort'],r['fact_id'],r['budget'],r['method']):r for r in rows}
    pairs = {}
    for ds in ('2Wiki','HotpotQA','Overall'):
        for b in budgets:
            for method,control in (('v22_protected','v22_repair'),('v22_precision','v22_protected'),
                                  ('v22_evidence','v22_protected'),('v22_precision','v22_repair'),('v22_evidence','v22_repair')):
                counts = Counter(wins=0,ties=0,losses=0)
                for row in rows:
                    if row['method']!=method or row['budget']!=b or ds!='Overall' and row['dataset']!=ds:
                        continue
                    old = index.get((row['cohort'],row['fact_id'],b,control))
                    if old:
                        counts['wins' if row['em']>old['em'] else 'losses' if row['em']<old['em'] else 'ties'] += 1
                pairs[f'{ds}/b{b}/{method}_vs_{control}'] = dict(counts)
    return pairs


def selection_stats(source,budgets,records):
    counts = Counter()
    for s in source:
        for b in budgets:
            vs = records[ident(s,b)]['variants']
            prefix = f'{s["dataset"]}/b{b}'
            counts[prefix+'/protection_changed'] += vs['v22_protected']['memory_text']!=vs['v22_repair']['memory_text']
            for method in CONDITIONS[2:]:
                v = vs[method]
                counts[prefix+'/'+method+'/status/'+v['ab_status']] += 1
                counts[prefix+'/'+method+'/changed_sources'] += v['memory_text']!=vs['v22_protected']['memory_text']
                for e in v['ab_selected']:
                    counts[prefix+'/'+method+'/selected_type/'+e['type']] += 1
                    counts[prefix+'/'+method+'/selected_side/'+e['side']] += 1
    return dict(counts)


def report(output,cfg,source,p):
    records = {}
    for path,h in p['memory_hashes'].items():
        if file_digest(output/path)!=h:
            raise ValueError('Memory changed after sealing plan')
        r = sealed_load(output/path)
        records[ident(r,r['budget'])] = r
    rows = []
    for j in p['jobs']:
        path = reader.row_path(output,j)
        if not path.exists():
            continue
        row = sealed_load(path)
        raw = sealed_load(output/'responses'/f'{j["key"]}.json')
        if raw['key']!=j['key'] or raw['config_sha256']!=digest(cfg) or row!=reader._scored_row(j,raw['inference']):
            raise ValueError('Raw response or regrade differs')
        rows.append(dict(**row,dataset=j['dataset'],cohort=j['cohort'],budget=j['budget'],method=j['method']))
    grouped = defaultdict(list)
    for row in rows:
        for ds in (row['dataset'],'Overall'):
            grouped[f'{ds}/b{row["budget"]}/{row["method"]}'].append(row)
    result = dict(version=VERSION,all_scored=len(rows)==p['logical_rows'],finished_rows=len(rows),logical_rows=p['logical_rows'],
        metrics={k:budget_run.metric(v) for k,v in grouped.items()},paired=paired_stats(rows,cfg['budgets']),
        selection=selection_stats(source,cfg['budgets'],records),new_selection_model_calls=0)
    atomic_json(result,output/'final_report.json')
    if rows:
        with (output/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# V2.2 precision / evidence independent experiment','',
        f'Finished {len(rows)}/{p["logical_rows"]}; all_scored={result["all_scored"]}.','',
        '| Dataset / budget / method | Strict EM | F1 | Both correct | Mean added tokens |',
        '|---|---:|---:|---:|---:|']
    for k,m in sorted(result['metrics'].items()):
        lines.append(f'| {k} | {m["correct"]:.0f}/{m["facts"]} ({m["strict_em"]:.2%}) | {m["f1"]:.4f} | {m["both_correct"]}/{m["sources"]} | {m["mean_incremental_tokens"]:.2f} |')
    lines += ['','| Paired comparison | Wrong to right | Ties | Right to wrong |','|---|---:|---:|---:|']
    for k,v in result['paired'].items():
        lines.append(f'| {k} | {v["wins"]} | {v["ties"]} | {v["losses"]} |')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Scored {len(rows)}/{p["logical_rows"]}; complete={result["all_scored"]}')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('prepare','preflight','compress','plan','score','report'))
    ap.add_argument('--reference_dir',type=Path,default=REFERENCE)
    ap.add_argument('--output_dir',type=Path,default=OUTPUT)
    ap.add_argument('--budgets',type=int,nargs='+',default=[192,256])
    ap.add_argument('--model_path',type=Path,default=PROJECT_ROOT.parent/'models/VTC-R1-Glyph')
    ap.add_argument('--max_runtime_hours',type=float,default=2)
    ap.add_argument('--max_new_memories',type=int,default=0)
    ap.add_argument('--max_new_calls',type=int,default=0)
    ap.add_argument('--retry_errors',action='store_true')
    a = ap.parse_args()
    if a.max_runtime_hours<=0 or min(a.max_new_memories,a.max_new_calls)<0 or any(b<4 for b in a.budgets):
        ap.error('Invalid limit')
    output = a.output_dir.resolve()
    with RunLock(output):
        if a.stage=='prepare':
            prepare(a.reference_dir.resolve(),output,sorted(set(a.budgets)))
            return
        if a.stage=='preflight':
            preflight(output)
            return
        if a.stage=='compress':
            cfg,source = frozen(output)
        else:
            cfg,source,labels = frozen(output,evaluation=True)
        if a.stage=='report':
            report(output,cfg,source,sealed_load(output/'job_plan.json'))
            return
        model = a.model_path.resolve()
        original.processor_check(cfg,model)
        weights = original.weight_hashes(model,output)
        if weights['sha256']!=cfg['expected_vtc_weight_sha256']:
            raise ValueError('VTC weights changed')
        processor = load_processor(model)
        deadline = time.monotonic()+a.max_runtime_hours*3600
        if a.stage=='compress':
            compress(output,cfg,source,processor,deadline,a.max_new_memories)
            return
        cache = ReferenceCache(a.reference_dir.resolve(),cfg,weights)
        runtime = cache.check_runtime()
        p = plan(output,cfg,source,labels,processor)
        cache.import_responses(output,p,processor)
        keys = {j['key'] for j in p['jobs']}
        cached = sum((output/'responses'/f'{k}.json').exists() for k in keys)
        atomic_json(dict(logical_rows=p['logical_rows'],unique_inputs=p['unique_inputs'],cached_responses=cached,
            remaining_gpu_calls_upper_bound=len(keys)-cached),output/'plan_summary.json')
        if a.stage=='plan':
            print(load_json(output/'plan_summary.json'))
            return
        freeze_json(output/'reader_runtime.json',runtime)
        try:
            reader.score(output,cfg,p,processor,model,deadline=deadline,max_new_calls=a.max_new_calls,retry_errors=a.retry_errors)
        finally:
            report(output,cfg,source,p)


if __name__=='__main__':
    main()
