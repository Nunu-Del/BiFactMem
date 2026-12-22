"""Preserve frozen A precision; spend remaining ceiling on grounded evidence."""
from copy import deepcopy
from itertools import product
from experiments.posthoc_cot_compression.io_utils import digest
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence import algorithm as prior
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence.protection import fork
from . import evidence as evidence

VERSION='v22_joint_precision_evidence_budget_v1'
ev=evidence.ev


def select_fixed(question,reasoning,answer,count_tokens,*,baseline,budget,use_attribute=False):
    local=fork(prior,ev=ev,block_candidates=evidence.block_candidates)
    result=local.select_evidence(question,reasoning,answer,count_tokens,
        baseline=baseline,budget=budget,use_attribute=use_attribute)
    result['version']='v22_evidence_complete_value_fix_v1'
    result['ab_direction']='B_fixed'
    return result


def merged_text(reasoning,entries):
    ranges=[]
    for a,b in sorted(e['source_span'] for e in entries):
        if ranges and a<=ranges[-1][1]:
            ranges[-1][1]=max(b,ranges[-1][1])
        else:
            ranges.append([a,b])
    return '\n'.join(reasoning[a:b] for a,b in ranges)


def precision_compatible(cards,proofs):
    """Do not introduce a contradictory value/precision beside a locked card."""
    for card in cards:
        known=card['value_signature']
        for e in proofs:
            if e['side']!=card['side']:
                continue
            value=e['value_signature']
            if not ev.compatible(known,value):
                return False
            if value['kind']=='date' and sum(x is not None for x in value['value'])>sum(x is not None for x in known['value']):
                return False
    return True


def full_compatible(cards,reasoning,subjects,found):
    # A full-trace candidate contains more than the short proof pool: inspect
    # every protected sentence mentioning a locked subject, including calendar
    # modifiers, so an unselected precise value is not hidden by a top-k cap.
    proofs=[e for group in found['groups'].values() for e in group] if found else []
    if not precision_compatible(cards,proofs):
        return False
    units,_=ev.protected_sentences(reasoning,subjects)
    for card in cards:
        for u in units:
            if not ev.mentions(card['subject'],u['text']):
                continue
            value,_=ev.extract_value(u['text'],subjects,card['value_signature']['relation'])
            if value and ev.directly_bound(u['text'],card['subject'],value):
                if not precision_compatible([card],[dict(side=card['side'],value_signature=value)]):
                    return False
    return True


def select_combined(question,reasoning,answer,count_tokens,*,baseline,precision,budget,use_attribute=False):
    if budget!=baseline['budget'] or budget!=precision['budget'] or precision['core_facts']!=baseline['core_facts']:
        raise ValueError('Same-budget unchanged-core A reference required')
    result=prior.initialize(baseline,'AB_combined')
    result['version']=VERSION
    result.update(combo_anchor_memory_sha256=digest(precision['memory_text']),
        combo_precision_cards=deepcopy(precision['ab_selected']),
        combo_precision_sha256=digest(precision['ab_selected']))
    cards=result['combo_precision_cards']
    for card in cards:
        prior.validate_selected(card,reasoning)
    count=prior.costs(question,answer,count_tokens,result)
    anchor=precision['memory_text']
    n0=count(anchor)
    if not 0<=n0<=budget-3:
        raise ValueError('Frozen A exceeds placeholder budget')
    pool,info=evidence.block_candidates(question,reasoning,baseline,use_attribute)
    found,_=ev.collect(question,reasoning,baseline,use_attribute)
    result['ab_diagnostic']=dict(evidence=info,locked_precision_cards=len(cards),
        strategy='lock_actual_A_then_select_evidence_with_actual_complete_prompt_counts')
    subjects,kind=prior.identity(question,reasoning,baseline,use_attribute)
    if (baseline['coverage_status']!='both' and subjects and kind
            and all(ev.mentions(s,reasoning) for s in subjects)
            and not (found and found['conflicts'])
            and full_compatible(cards,reasoning,subjects,found)):
        text=reasoning+('\n'+'\n'.join(e['text'] for e in cards) if cards else '')
        n=count(text)
        if 0<=n<=budget-3:
            e=dict(side='both_context',source_span=[0,len(reasoning)],source_text=reasoning,
                   text=reasoning,type='full_source_fallback',binding_confirmed=False)
            result['combo_anchor_mode']='full_source_and_locked_precision'
            return prior.finish(result,baseline,text,[e],n,'full_source_with_precision')
    choices=[((0,0,0,0,0,-n0),anchor,[],n0)]
    known,_=prior.proofs(question,reasoning,baseline,use_attribute)
    rejected=0
    if pool:
        for left,right in product([None]+pool['left'],[None]+pool['right']):
            chosen=[e for e in (left,right) if e]
            if not chosen:
                continue
            proofs=[p for e in chosen for p in e['context_value_proofs']]
            if not precision_compatible(cards,proofs):
                rejected+=1
                continue
            text=anchor+'\n'+merged_text(reasoning,chosen)
            n=count(text)
            if not 0<=n<=budget-3:
                continue
            # Grounded missing-side coverage precedes qualified context.
            # A card is never dropped to make room for a lower-priority block.
            sides={e['side'] for e in chosen}
            unique={tuple(e['source_span']):e for e in chosen}
            values=list(unique.values())
            key=(sum(s not in known for s in sides),len(sides),
                 len({q for e in values for q in e['qualifiers']}),
                 sum(min(3,len(e['sentence_indices'])) for e in values),
                 sum(e['quality'][-1] for e in values),-n)
            choices.append((key,text,chosen,n))
    _,text,chosen,n=max(choices,key=lambda x:x[0])
    result['ab_diagnostic']['precision_incompatible_combinations']=rejected
    result['combo_anchor_mode']='literal_A_prefix'
    return prior.finish(result,baseline,text,chosen,n,'combined_blocks' if chosen else 'A_preserved')


def validate_selected(entry,reasoning):
    evidence.validate_selected(entry,reasoning)
