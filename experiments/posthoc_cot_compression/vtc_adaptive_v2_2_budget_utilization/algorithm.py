"""Use a preset ceiling to add sourced information to complete V2.2 memory.

Frozen core and existing supplements stay byte-identical. Token count is a
constraint, not the optimization objective. No future facts or LLM calls.
"""
from copy import deepcopy
from collections import Counter
from itertools import chain
import re

from experiments.posthoc_cot_compression.io_utils import digest
from experiments.posthoc_cot_compression.vtc_adaptive_v2_1 import algorithm as original

VERSION='v22_full_memory_budget_utilization_v1'
MAX_CANDIDATES=16
BEAM_WIDTH=32
SCOPE=re.compile(r'\b(?:Julian|Gregorian|theatrical|premiere|premiered|reissue|reissued|'
    r'first edition|second edition|film version|stage version|film adaptation|'
    r'studio album|live album|original release|re-release|DVD)\b',re.I)


def all_entries(record):
    return record['core_facts']+record.get('supplement_facts',[])+record.get('fallback_facts',[])


def validate_entry(entry,reasoning):
    a,b=entry['source_span'];x,y=entry['expression_source_span']
    if reasoning[a:b]!=entry['source_text'] or not a<=x<y<=b:
        raise ValueError('Entry source trace differs')
    if entry['representation']=='whole' and entry['text']!=f'[{entry["source_index"]}] {reasoning[a:b]}':
        raise ValueError('Whole-sentence text differs')
    if entry['representation']=='trim' and entry['text']!=reasoning[x:y]:
        raise ValueError('Trimmed source text differs')


def signature(text,subjects):
    # Original signature is relation/numeric only. Adding subject and source
    # qualifiers/anchors preserves distinctions between same-value facts.
    matched=tuple(i for i,s in enumerate(subjects) if original.branch.subject_match(s,text))
    subject_words=set(chain.from_iterable(original.branch._tokens(s) for s in subjects))
    anchors=tuple(sorted(original.value._anchors(text)-subject_words))
    return (matched,tuple(sorted(original._relations(text))),
            tuple(sorted(original._numbers(text).items())),
            tuple(sorted(original._months(text).items())),
            tuple(sorted({m.group().casefold() for m in SCOPE.finditer(text)})),anchors)


def old_signature(text):
    return (tuple(sorted(original._relations(text))),tuple(sorted(original._numbers(text).items())))


def eligible_baseline(record):
    return (len(record['core_facts'])==2 and record['coverage_status']=='both'
            and bool(record.get('old_subjects')))


def candidates(question,reasoning,baseline,use_attribute=False):
    if not eligible_baseline(baseline):return [],{'skip':'no_confirmed_dual_core'}
    units=original.value.source_units(reasoning,question)
    subjects=baseline['old_subjects']
    used={e['source_index'] for e in all_entries(baseline)}
    seen={signature(e['source_text'],subjects) for e in all_entries(baseline)}
    old_seen={old_signature(e['source_text']) for e in all_entries(baseline)}
    qw=original.value._words(question)
    kind=original.attr.attribute_kind(question) if use_attribute else None
    result=[];counts=Counter()
    for u in units:
        if u['index'] in used:continue
        text=u['text']
        # Reuse V2.2's supplement recall condition at every budget.
        allowed=(u['eligible'] and '?' not in text and not original.value.LOW_VALUE.search(text)
             and (any(original.branch.subject_match(s,text) for s in subjects) or (u['fields'] and bool(u['words']&qw)))
             and (bool(original._numbers(text)) or bool(original._relations(text))
                  or (kind and bool(original.attr.explicit_values(text,kind)))))
        if not allowed:continue
        counts['original_eligible_unused']+=1
        if u['score']<=0:counts['nonpositive_information_score']+=1;continue
        # New additions must carry an explicit value; an existing V2.2 conclusion
        # is preserved, but a new value-free comparison is not budget filler.
        if not original._numbers(text) and not (kind and original.attr.explicit_values(text,kind)):
            counts['no_new_explicit_value']+=1;continue
        sig=signature(text,subjects)
        if sig in seen:counts['same_subject_value_and_qualifiers']+=1;continue
        seen.add(sig)
        side=('left' if original.branch.subject_match(subjects[0],text) else
              'right' if original.branch.subject_match(subjects[1],text) else 'context')
        subject=subjects[0] if side=='left' else subjects[1] if side=='right' else u['fields']['subject'] if u['fields'] else ''
        other=subjects[1] if side=='left' else subjects[0] if side=='right' else ''
        variants=[original._entry(u,side,subject,u['quote'],'whole',u['span'],'exact_source_sentence')]
        trimmed=original._trimmed(u)
        if (trimmed and (not subject or original.branch.subject_match(subject,trimmed[0]))
                and not original.branch.subject_match(other,trimmed[0])):
            variants.append(original._entry(u,side,subject,trimmed[0],'trim',trimmed[1],'exact_source_span'))
        structured=original._structured(u,subject,kind)
        if structured:
            ok,why=original._check_rewrite(text,structured,subject,other,kind,u['fields'])
            if ok:variants.append(original._entry(u,side,subject,structured,'structured',u['span'],why))
        for e in variants:validate_entry(e,reasoning)
        result.append(dict(source_index=u['index'],score=u['score'],signature=repr(sig),
                           recovered_from_coarse_signature=old_signature(text) in old_seen,variants=variants))
    result.sort(key=lambda x:(-x['score'],x['source_index']))
    counts['qualified_before_search_limit']=len(result)
    counts['recovered_from_coarse_signature']=sum(e['recovered_from_coarse_signature'] for e in result)
    counts['candidate_search_limit']=MAX_CANDIDATES
    return result[:MAX_CANDIDATES],dict(counts)


def render(baseline_text,entries):
    return baseline_text+(''+ '\n'+'\n'.join(e['text'] for e in entries) if entries else '')


def preference(state):
    # Information first; original wording preferred on equal gain. No minimum
    # token objective or bonus for mechanically occupying the full ceiling.
    return (round(state['gain'],10),len(state['entries']),-state['representation_penalty'],
            tuple(-e['source_index'] for e in state['entries']))


def select_memory(question,reasoning,answer,count_tokens,*,baseline,budget,use_attribute=False):
    if not isinstance(budget,int) or budget<4 or baseline['budget']!=budget:
        raise ValueError('Require same-budget sealed V2.2 reference')
    result=deepcopy(baseline)
    for e in all_entries(baseline):validate_entry(e,reasoning)
    base_text=baseline['memory_text']
    base_n=count_tokens(question,base_text,answer) if base_text else 0
    if not 0<=base_n<=budget-3:raise ValueError('Sealed complete V2.2 memory exceeds placeholder cap')
    result.update(version=VERSION,baseline_memory_sha256=digest(base_text),
        baseline_core_sha256=digest(baseline['core_facts']),budget_added_facts=[],
        budget_candidate_counts={},budget_evaluations={},new_model_calls=0)
    pool,counts=candidates(question,reasoning,baseline,use_attribute)
    result['budget_candidate_counts']=counts
    if not eligible_baseline(baseline):
        result.update(budget_status='original_preserved_no_dual_core');return result
    cache={base_text:base_n}
    def cost(text):
        if text not in cache:cache[text]=count_tokens(question,text,answer)
        return cache[text]
    states=[dict(gain=0.,entries=[],representation_penalty=0,tokens=base_n)]
    for candidate in pool:
        expanded=list(states)
        for s in states:
            for e in candidate['variants']:
                entries=s['entries']+[e]
                text=render(base_text,entries);n=cost(text)
                if 0<=n<=budget-3:
                    expanded.append(dict(gain=s['gain']+max(0.,candidate['score']),entries=entries,tokens=n,
                        representation_penalty=s['representation_penalty']+{'whole':0,'trim':1,'structured':2}[e['representation']]))
        # Keep high-information states and low-cost alternatives as search
        # states; low cost is useful only for fitting later information.
        expanded.sort(key=preference,reverse=True)
        keep=expanded[:BEAM_WIDTH//2]
        cheap=sorted(expanded,key=lambda s:(s['tokens'],-s['gain'],s['representation_penalty']))
        seen_text={render(base_text,s['entries']) for s in keep}
        for s in cheap:
            text=render(base_text,s['entries'])
            if text not in seen_text:keep.append(s);seen_text.add(text)
            if len(keep)>=BEAM_WIDTH:break
        states=keep
    best=max(states,key=preference)
    text=render(base_text,best['entries'])
    result.update(memory_text=text,budget_added_facts=best['entries'],
        budget_status='extended' if best['entries'] else 'original_preserved_no_addition_fits',
        placeholder_incremental_tokens=best['tokens'],budget_utilization=best['tokens']/budget,
        use_no_memory_prompt=not bool(text),budget_estimated_added_value=best['gain'],
        budget_evaluations={digest(t):n for t,n in cache.items()},selected_source_indices=baseline['selected_source_indices']+[e['source_index'] for e in best['entries']],
        source_spans=baseline['source_spans']+[e['source_span'] for e in best['entries']])
    if result['core_facts']!=baseline['core_facts'] or result['supplement_facts']!=baseline['supplement_facts']:
        raise AssertionError('Original V2.2 entries changed')
    if not text.startswith(base_text):raise AssertionError('Original memory prefix changed')
    return result
