"""Read-only audit; write derived reports separately from downloaded results."""
import argparse,csv,math
from collections import Counter,defaultdict
from pathlib import Path

from experiments.posthoc_cot_compression.io_utils import digest,file_digest,load_json,atomic_json,PROJECT_ROOT
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load,prompt_for
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization.audit_download import RecordedTemplate
from . import run_batch as run
from . import algorithm
from .cache import ReferenceCache

ANALYSIS=PROJECT_ROOT/'outputs/posthoc_cot_compression/vtc_adaptive_v2_2_targeted_repair_analysis_v1'


def need(ok,message):
    if not ok:raise ValueError(message)


def audit(root,reference,out):
    root,reference,out=map(lambda p:Path(p).resolve(),(root,reference,out))
    need(not out.is_relative_to(root),'Analysis destination must be outside downloaded result directory')
    cfg,source,labels=run.frozen(root,evaluation=True);refs=run.references(root,cfg)
    weights=load_json(root/'vtc_weights_sha256.json');cache=ReferenceCache(reference,cfg,weights)
    need(load_json(root/'reader_runtime.json')==cache.runtime,'Frozen reader environment differs')
    before={f.name:file_digest(f) for f in root.iterdir() if f.is_file()}
    records={};hashes={};selection=Counter()
    for s in source:
        for b in cfg['budgets']:
            key=run.ident(s,b);ref=refs[key];path=run.memory_path(root,s,b)
            refpath=reference/ref['reference_case']
            need(file_digest(refpath)==ref['reference_case_sha256'],'Reference case hash differs')
            need(sealed_load(refpath)['variants']==ref['controls'],'Reference control content differs')
            r=sealed_load(path);run.check_record(r,cfg,s,b,ref['controls'])
            prior=r['variants']['v22_budget'];new=r['variants']['v22_repair']
            costs=new['repair_costs']
            rebuilt=algorithm.select_memory(s['old_question'],s['reasoning'],s['old_answer'],
                lambda q,t,a:costs[digest(t)],baseline=prior,budget=b,use_attribute=s['use_attribute'])
            need(rebuilt==new,'Source-repair replay differs')
            records[key]=r;hashes[path.relative_to(root).as_posix()]=file_digest(path)
            prefix=f'{s["dataset"]}/b{b}'
            selection[prefix+'/status/'+new['repair_status']]+=1
            selection[prefix+'/changed_sources']+=new['memory_text']!=prior['memory_text']
            selection[prefix+'/new_paired_evidence_sources']+=new['repair_status']=='paired_repair'
            if new['repair_status']=='paired_repair':
                selection[prefix+'/preserved_confirmed_single']+=bool(new['repair_preserved_single'])
                for e in new['repair_facts']:selection[prefix+'/selected_route/'+e['route']]+=1
    need(len(list((root/'cases').rglob('*.json')))==len(records),'Extra or missing case files')
    p=sealed_load(root/'job_plan.json')
    need(p['config_sha256']==digest(cfg) and p['memory_hashes']==hashes,'Plan identity differs')
    expected={(e['cohort'],e['id'],f['fact_id'],b,m) for e in labels for f in e['facts'] for b in cfg['budgets'] for m in run.CONDITIONS}
    facts={(e['cohort'],e['id'],f['fact_id']):f for e in labels for f in e['facts']}
    by_id={(s['cohort'],s['id']):s for s in source}
    old_plan=sealed_load(reference/'job_plan.json');old_jobs={j['key']:j for j in old_plan['jobs']}
    seen=set();responses={};origins=Counter();rows=[];expected_csv={};factpaths=set()
    for j in p['jobs']:
        row_id=(j['cohort'],j['id'],j['fact']['fact_id'],j['budget'],j['method'])
        need(row_id in expected and row_id not in seen,'Invalid or duplicated logical job');seen.add(row_id)
        s=by_id[j['cohort'],j['id']];f=facts[j['cohort'],j['id'],j['fact']['fact_id']]
        r=records[run.ident(s,j['budget'])]['variants'][j['method']]
        need(j['fact']==f and j['source_sha256']==s['source_sha256'],'Frozen future fact/source differs')
        need(j['prompt']==prompt_for(RecordedTemplate(),s,f['question'],r['memory_text'],r['use_no_memory_prompt']),'Prompt differs')
        need(digest(r['memory_text'])==j['memory_text_sha256'] and 0<=j['incremental_memory_tokens']<=j['budget'],'Memory hash or recorded budget violation')
        need(j['prompt_tokens']<=cfg['max_input_tokens'],'Recorded total input limit exceeded')
        key=j['key']
        if key not in responses:
            raw=sealed_load(root/'responses'/f'{key}.json')
            need(raw['key']==key and raw['config_sha256']==digest(cfg) and raw['inference']['prompt_tokens']==j['prompt_tokens'],'Raw response identity differs')
            origin=raw['origin'];origins[origin]+=1
            if origin=='verified_budget_reference_reuse':
                prov=raw['reuse_provenance'];original_path=reference/prov['relative_file']
                need(prov['relative_file']==f'responses/{key}.json' and file_digest(original_path)==prov['file_sha256'],'Reuse provenance differs')
                need(prov['old_config_sha256']==digest(cache.old),'Reuse configuration differs')
                prior=sealed_load(original_path)
                need(prior['inference']==raw['inference'] and prior['key']==key and prior['config_sha256']==digest(cache.old),'Reused generation differs')
                need(old_jobs[key]['prompt']==j['prompt'] and old_jobs[key]['prompt_tokens']==j['prompt_tokens'],'Reused actual prompt differs')
            else:need(origin=='fresh_generation','Unknown response origin')
            responses[key]=raw
        grade=run.reader._scored_row(j,responses[key]['inference'])
        path=run.reader.row_path(root,j);need(sealed_load(path)==grade,'Raw short-answer regrade differs')
        factpaths.add(path.relative_to(root).as_posix())
        row=dict(**grade,dataset=j['dataset'],cohort=j['cohort'],budget=j['budget'],method=j['method'])
        rows.append(row);expected_csv[j['cohort'],j['fact']['fact_id'],j['condition']]=row
    need(seen==expected and len(seen)==p['logical_rows'],'Missing jobs')
    need(len(responses)==p['unique_inputs'] and {f.stem for f in (root/'responses').glob('*.json')}==set(responses),'Response count differs')
    need({f.relative_to(root).as_posix() for f in (root/'facts').rglob('*.json')}==factpaths,'Fact file set differs')
    with (root/'results.csv').open(encoding='utf-8-sig',newline='') as f:csv_rows=list(csv.DictReader(f))
    need(len(csv_rows)==len(expected_csv),'CSV count differs');seen_csv=set()
    for c in csv_rows:
        k=c['cohort'],c['fact_id'],c['condition'];need(k in expected_csv and k not in seen_csv,'CSV job key differs');seen_csv.add(k)
        for key,value in expected_csv[k].items():
            ok=(math.isclose(float(c[key]),float(value),abs_tol=1e-10,rel_tol=1e-10) if isinstance(value,(float,int)) and not isinstance(value,bool) else c[key]==str(value))
            need(ok,'CSV value differs')
    grouped=defaultdict(list)
    for r in rows:
        for ds in (r['dataset'],'Overall'):grouped[f'{ds}/b{r["budget"]}/{r["method"]}'].append(r)
    calculated={k:run.budget_run.metric(v) for k,v in grouped.items()};report=load_json(root/'final_report.json')
    need(report['all_scored'] and report['finished_rows']==len(rows),'Incomplete report')
    need(report['metrics'].keys()==calculated.keys(),'Metric groups differ')
    for k,metrics in calculated.items():
        need(all(math.isclose(v,report['metrics'][k][name],rel_tol=1e-10,abs_tol=1e-10) for name,v in metrics.items()),'Aggregate metrics differ')
    need(report['selection']==dict(selection) and report['new_selection_model_calls']==0,'Selection statistics differ')
    idx={(r['cohort'],r['fact_id'],r['budget'],r['method']):r for r in rows};paired={}
    for ds in ('2Wiki','HotpotQA','Overall'):
        for b in cfg['budgets']:
            for method in ('v22','v22_budget'):
                c=Counter(wins=0,ties=0,losses=0)
                for r in rows:
                    if r['method']!='v22_repair' or r['budget']!=b or (ds!='Overall' and r['dataset']!=ds):continue
                    old=idx[r['cohort'],r['fact_id'],b,method]
                    c['wins' if r['em']>old['em'] else 'losses' if r['em']<old['em'] else 'ties']+=1
                paired[f'{ds}/b{b}/repair_vs_{method}']=dict(c)
    need(paired==report['paired'],'Paired win/loss statistics differ')
    need(before=={f.name:file_digest(f) for f in root.iterdir() if f.is_file()},'Downloaded files changed during read-only audit')
    out.mkdir(parents=True,exist_ok=True)
    result=dict(complete=True,download_directory=str(root),memory_cases=len(records),logical_rows=len(rows),
        unique_responses=len(responses),response_origins=origins,metrics=calculated,paired=paired,
        selection=selection,raw_grade_mismatches=0,csv_mismatches=0,recorded_budget_violations=0,
        local_retokenization=False,downloaded_files_modified=False,downloaded_top_level_sha256=before)
    atomic_json(result,out/'download_audit.json')
    with (out/'verified_rows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(dict(complete=True,logical_rows=len(rows),unique_responses=len(responses),response_origins=origins))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output_dir',type=Path,default=run.OUTPUT);p.add_argument('--reference_dir',type=Path,default=run.REFERENCE)
    p.add_argument('--analysis_dir',type=Path,default=ANALYSIS)
    a=p.parse_args();audit(a.output_dir,a.reference_dir,a.analysis_dir)
