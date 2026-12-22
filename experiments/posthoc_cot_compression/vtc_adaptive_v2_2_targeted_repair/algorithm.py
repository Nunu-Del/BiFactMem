"""Repair failed source memories; preserve every already-confirmed dual record."""
from copy import deepcopy
from itertools import product

from experiments.posthoc_cot_compression.io_utils import digest
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization import algorithm as budgeted
from . import evidence as ev

VERSION='v22_failed_source_evidence_repair_v1'


def targeted(baseline):
    # Includes confirmed dual source fallbacks in the unchanged success group.
    return baseline.get('coverage_status')!='both'


def proposals(question,reasoning,baseline,use_attribute=False):
    if not targeted(baseline):return None,dict(reason='confirmed_dual_preserved')
    result,info=ev.collect(question,reasoning,baseline,use_attribute)
    if result is None:return None,info
    locked=None
    if len(baseline['core_facts'])==1:
        core=baseline['core_facts'][0]
        val,why=ev.extract_value(core['source_text'],result['subjects'],result['relation'])
        if val and ev.directly_bound(core['source_text'],core['subject'],val) and core.get('side') in ('left','right'):
            side=core['side']
            # Keep its complete selected expression, not a newly rewritten form.
            locked=dict(side=side,entry=core,value_signature=val)
            if side in result['conflicts']:
                return None,{**info,'reason':'conflict_with_retained_single'}
            if any(not ev.compatible(val,c['value_signature']) for c in result['groups'][side]):
                return None,{**info,'reason':'conflict_with_retained_single'}
    result['locked']=locked
    if locked:result['groups'][locked['side']]=[None]
    if not all(result['groups'].values()):
        return None,{**info,'reason':'two_unique_sides_not_recovered','subjects':result['subjects'],
                     'conflicts':result['conflicts'],
                     'side_counts':{k:len(v) for k,v in result['groups'].items()}}
    return result,{**info,'reason':'paired_candidates_available'}


def variants(entry,reasoning,subjects):
    if entry is None:return [None]
    result=[entry]
    unit=dict(text=entry['text'],span=entry['source_span'])
    trim=budgeted.original._trimmed(unit)
    if trim:
        text,span=trim
        bstart,bend=entry['binding_span']
        bstart=max(bstart,span[0])
        vstart,vend=entry['value_span']
        if bstart<=vstart<vend<=bend and ev.subject_match(entry['subject'],reasoning[span[0]:span[1]]):
            x=deepcopy(entry)
            x.update(source_span=span,expression_source_span=span,source_text=text,text=text,
                     binding_span=[bstart,bend],representation='repair_trimmed_quote')
            x['value_signature']['relative_span']=[vstart-bstart,vend-bstart]
            if x['value_signature'].get('relation_span'):
                delta=bstart-entry['binding_span'][0]
                x['value_signature']['relation_span']=[v-delta for v in x['value_signature']['relation_span']]
            try:ev.validate_entry(x,reasoning)
            except ValueError:pass
            else:result.append(x)
    return result


def render_entries(entries):
    unique={}
    for e in entries:
        if e is not None:unique[tuple(e['source_span'])]=e['text']
    return '\n'.join(unique[k] for k in sorted(unique))


def disjoint_or_joint(left,right):
    if left is None or right is None:return True
    a,b=left['source_span'];c,d=right['source_span']
    if b<=c or d<=a:return True
    if (a,b)==(c,d) and left['route']==right['route']=='joint_binding':
        x,y=left['binding_span'];u,v=right['binding_span']
        return y<=u or v<=x
    return False


def select_memory(question,reasoning,answer,count_tokens,*,baseline,budget,use_attribute=False):
    if not isinstance(budget,int) or budget<4 or baseline['budget']!=budget:
        raise ValueError('Require same-budget reference')
    result=deepcopy(baseline)
    result.update(version=VERSION,repair_status='unchanged',repair_facts=[],repair_core_proofs=[],
        repair_new_model_calls=0,repair_costs={},repair_baseline_memory_sha256=digest(baseline['memory_text']),
        repair_prior_coverage_status=baseline['coverage_status'],repair_prior_selection_status=baseline['selection_status'])
    if not targeted(baseline):
        result['repair_status']='confirmed_dual_preserved';return result
    proposed,info=proposals(question,reasoning,baseline,use_attribute)
    result['repair_diagnostics']=info
    if proposed is None:
        result['repair_status']='insufficient_unambiguous_source_evidence';return result
    locked=proposed['locked'];cache={}
    def cost(text):
        key=digest(text)
        if key not in cache:cache[key]=count_tokens(question,text,answer)
        return cache[key]
    choices=[]
    for left,right in product(proposed['groups']['left'],proposed['groups']['right']):
        for le,ri in product(variants(left,reasoning,proposed['subjects']),variants(right,reasoning,proposed['subjects'])):
            if not disjoint_or_joint(le,ri):continue
            new_entries=[e for e in (le,ri) if e is not None]
            if locked:
                old_entry=locked['entry']
                # A new joint quote may overlap the old evidence but is kept
                # verbatim so the other entity's binding remains explicit.
                addition=render_entries(new_entries)
                text=baseline['memory_text']+('\n'+addition if addition and addition not in baseline['memory_text'] else '')
                core=deepcopy(baseline['core_facts'])+deepcopy(new_entries)
            else:
                text=render_entries(new_entries)
                core=deepcopy(sorted(new_entries,key=lambda e:(e['source_span'][0],e['binding_span'][0])))
            n=cost(text)
            if not 0<=n<=budget-3:continue
            quality=sum(e['quality'] for e in new_entries)
            score=sum(e['score'] for e in new_entries)
            trim_count=sum(e['representation']=='repair_trimmed_quote' for e in new_entries)
            stable=tuple(-e['source_span'][0] for e in new_entries)
            # Facts and original context before compactness; tokens constrain
            # admissibility but do not constitute an accuracy objective.
            choices.append(((quality,score,-trim_count,stable),text,core,new_entries,n))
    result['repair_costs']=cache
    if not choices:
        result['repair_status']='no_pair_fits_preserving_confirmed_single' if locked else 'no_pair_fits'
        return result
    _,text,core,new_entries,n=max(choices,key=lambda c:c[0])
    if locked and locked['entry'] not in core:raise AssertionError('Confirmed single fact changed')
    for e in new_entries:ev.validate_entry(e,reasoning)
    result.update(memory_text=text,core_facts=core,
        supplement_facts=deepcopy(baseline['supplement_facts']) if locked else [],
        fallback_facts=deepcopy(baseline.get('fallback_facts',[])) if locked else [],
        old_subjects=proposed['subjects'],coverage_status='both',selection_status='targeted_repair',
        both_old_subjects_anchored=True,use_no_memory_prompt=False,placeholder_incremental_tokens=n,
        budget_utilization=n/budget,repair_status='paired_repair',repair_facts=new_entries,
        repair_preserved_single=bool(locked),repair_core_proofs=[dict(side=e['side'],subject=e['subject'],
            binding_span=e['binding_span'],value_span=e['value_span'],value_signature=e['value_signature'],route=e['route']) for e in new_entries])
    # These original-index fields remain as provenance for pre-existing facts;
    # new segmentation/clauses use explicit character ranges, not fake indices.
    result['repair_source_spans']=[e['source_span'] for e in new_entries]
    result['repair_prior_selected_source_indices']=deepcopy(baseline['selected_source_indices'])
    previous_indices=set(baseline['selected_source_indices']) if locked else set()
    result['selected_source_indices']=sorted(previous_indices|{i for e in new_entries for i in e['original_source_indices']})
    result['source_spans']=(deepcopy(baseline['source_spans']) if locked else [])+[e['source_span'] for e in new_entries]
    if result['repair_new_model_calls']!=0:raise AssertionError('Unexpected model call')
    return result
