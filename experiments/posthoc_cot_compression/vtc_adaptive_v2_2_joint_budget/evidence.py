"""Source-exact date splitting and subject-specific complete value proofs.

Only the new evidence branch uses these functions. Frozen core identification,
precision cards, and the historical modules remain unchanged.
"""
import re
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence import algorithm as prior
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence.protection import ev as old_ev, fork

SIDES=prior.SIDES
MONTH=old_ev.MONTH
CALENDAR=re.compile(
    rf'\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTH})\s*'
    r'\[\s*(?:[ON]\.\s*S\.?|old style|new style)[^\]\r\n]{0,60}\]\s*(?P<year>\d{3,4})\b',re.I)
ABBREVIATION=re.compile(r'\b[ON]\.\s*S\.',re.I)
RELATIONS={**old_ev.RELATIONS,'formation':r'\b(?:founded|formed|formation|established|inception|opened)\b'}
FACT_VERB=re.compile(old_ev.FACT_VERB.pattern+r'|\b(?:decided|opened|came out|come out)\b',re.I)
base_ev=fork(old_ev,RELATIONS=RELATIONS,FACT_VERB=FACT_VERB)


def protected_sentences(reasoning,subjects):
    units,protected=old_ev.protected_sentences(reasoning,subjects)
    spans=[m.span() for m in CALENDAR.finditer(reasoning)]
    spans += [m.span() for m in ABBREVIATION.finditer(reasoning)]
    for subject in subjects:
        for a,b in old_ev.mentions(subject,reasoning):
            tokens=old_ev.TOKEN.findall(reasoning[a:b])
            if tokens and tokens[-1].casefold()=='esq' and reasoning[b:b+1]=='.':
                spans.append((b,b+1))
    # Calendar clauses can contain punctuation beyond the common O.S./N.S.
    for m in re.finditer(r'\[[^\]\r\n]{0,100}\]|\([^()\r\n]{0,100}\)',reasoning):
        if re.search(r'\b(?:Julian|Gregorian|old style|new style)\b|[ON]\.\s*S\.',m.group(),re.I):
            spans.append(m.span())
    for a,b in spans:
        protected.update(i for i in range(a,b) if reasoning[i] in '.!?')
    merged=[]
    for unit in units:
        if merged and any(a<merged[-1]['end']<=b for a,b in spans):
            merged[-1]['end']=unit['end']
            merged[-1]['text']=reasoning[merged[-1]['start']:unit['end']]
        else:
            merged.append(dict(unit))
    for i,u in enumerate(merged):
        u['index']=i
    return merged,protected


def extract_value(text,subjects,kind,inherited=False):
    matches=list(CALENDAR.finditer(old_ev.masked(text,subjects))) if kind in old_ev.DATE_KINDS else []
    if not matches:
        return base_ev.extract_value(text,subjects,kind,inherited)
    if len(matches)!=1:
        return None,'multiple_calendar_dates'
    m=matches[0]
    # Preserve both calendar expressions verbatim. The signature only records
    # the shared literal year, without conversion or inferring a calendar date.
    masked=old_ev.mask_ranges(text,[(m.start(),m.start('year'))])
    info,why=base_ev.extract_value(masked,subjects,kind,inherited)
    if not info or info['kind']!='date' or info['value'][0]!=int(m.group('year')):
        return None,'calendar_date_not_single_bound_value'
    info={**info,'relative_span':list(m.span()),'value':[int(m.group('year')),None,None],
          'modifiers':sorted(set(info['modifiers'])|{'dual_calendar'}),
          'calendar_representation':'verbatim_dual_calendar'}
    return info,'explicit_dual_calendar_year'


ev=fork(base_ev,protected_sentences=protected_sentences,extract_value=extract_value)
_base_collect=ev.collect


def publication_role_clause(text,kind):
    return kind=='publication' and bool(re.search(
        r'\b(?:directed|written|produced|starring)\b.*?(?:\band\s+|,\s*)(?:released|published)\b',text,re.I))


def boundary_safe(text,start):
    m=re.search(r'([^\W_]+)([\s-]+)$',text[:start],re.UNICODE)
    return not (m and m.group(1)[0].isupper() and m.group(1).casefold() not in
        set(ev.old.value.STOP)|{'so','sir','lord','lady','dr','mr','mrs','ms','saint'})


def heading_safe(text,subjects):
    t=ev.masked(text,subjects)
    t=re.sub(r'\([^()]*\)',' ',t)
    # The alias is explicitly stated in this same source heading; it is not
    # promoted to a new subject name or substituted in any frozen core/card.
    t=re.sub(r'\bwhose full name is\b[^.!?]*',' ',t,flags=re.I)
    allowed={'looking','paragraph','then','now','first','next','from','according','for','the','so','it','his','her'}
    return not (ev.unicode_anchors(t)-allowed) and not re.search(
        r'\b(?:met|married|with|father|mother|son|daughter|wife|husband)\b',t,re.I)


def pronoun_safe(text,subjects,info,kind):
    if any(ev.mentions(s,text) for s in subjects):
        return False
    if not (ev.CONTINUATION.search(text.strip()) or re.match(
        r'^\s*(?:(?:the\s+)?paragraph\s*(?:\[\d+\]|\d+)?\s*(?:says|states|mentions)?\s*(?:that\s+)?)?'
        r'(?:he|she|it|his|her|its)\b',text,re.I)):
        return False
    cue=info.get('relation_span')
    prefix=text[:cue[0] if cue else info['relative_span'][0]]
    if re.search(r'\b(?:met|with|father|mother|son|daughter|wife|husband)\b',prefix,re.I):
        return False
    tokens=list(ev.TOKEN.finditer(prefix))
    stops=set(ev.old.value.STOP)|set(ev.MONTHS)|{'the','paragraph','states','says'}
    extra_pair=any(x.group()[0].isupper() and y.group()[0].isupper()
        and x.group().casefold() not in stops and y.group().casefold() not in stops
        and re.fullmatch(r'\s+',prefix[x.end():y.start()])
        for x,y in zip(tokens,tokens[1:]))
    return not extra_pair or publication_role_clause(prefix,kind)


def collect(question,reasoning,baseline,use_attribute=False):
    subjects=tuple(baseline.get('old_subjects') or ())
    return deepcopy(_collect_cached(question,reasoning,subjects,use_attribute))


@lru_cache(maxsize=4096)
def _collect_cached(question,reasoning,sealed_subjects,use_attribute):
    baseline={'old_subjects':list(sealed_subjects)}
    found,diag=_base_collect(question,reasoning,baseline,use_attribute)
    if not found:
        return found,diag
    subjects=found['subjects'];kind=found['relation']
    units,protected=ev.protected_sentences(reasoning,subjects)
    extra={s:[] for s in SIDES}
    for i,u in enumerate(units):
        if not ev.clean_fact(u,protected):
            continue
        hits=sorted((a,b,j) for j,s in enumerate(subjects) for a,b in ev.mentions(s,u['text']))
        for h,(a,b,j) in enumerate(hits):
            if not boundary_safe(u['text'],a):
                continue
            side=SIDES[j];end=hits[h+1][0] if h+1<len(hits) else len(u['text'])
            part=u['text'][a:end]
            value,_=ev.extract_value(part,subjects,kind)
            direct=value and (ev.directly_bound(part,subjects[j],value) or publication_role_clause(part,kind))
            if direct:
                proof=ev.make_entry(reasoning,u['start'],u['end'],u['start']+a,u['start']+end,
                    side,subjects[j],value,'scoped_source_relation',3,question)
                if complete(proof):
                    extra[side].append(proof)
            # Keep an explicit single-subject heading with a complete pronoun
            # fact. Birth and death joined by "and" do not introduce two people.
            if len(hits)!=1 or i+1>=len(units) or not heading_safe(u['text'],subjects):
                continue
            nxt=units[i+1]
            if not ev.clean_fact(nxt,protected):
                continue
            refs_a=set(re.findall(r'\[\s*(\d+)\s*\]',u['text']))
            refs_b=set(re.findall(r'\[\s*(\d+)\s*\]',nxt['text']))
            if refs_a and refs_b and refs_a!=refs_b:
                continue
            value,_=ev.extract_value(nxt['text'],subjects,kind)
            if not value or not pronoun_safe(nxt['text'],subjects,value,kind):
                continue
            proof=ev.make_entry(reasoning,u['start'],nxt['end'],nxt['start'],nxt['end'],
                side,subjects[j],value,'adjacent_binding',2,question,[u['start'],nxt['end']])
            proof['context_rule']='single_known_subject_then_explicit_pronoun_fact'
            if complete(proof):
                extra[side].append(proof)
    result={**found,'groups':{},'conflicts':dict(found['conflicts'])}
    for side in SIDES:
        entries=found['groups'][side]+extra[side]
        if side in result['conflicts']:
            result['groups'][side]=[]
            continue
        if any(not ev.compatible(a['value_signature'],b['value_signature']) for a in entries for b in entries):
            result['conflicts'][side]='multiple_scoped_source_values'
            result['groups'][side]=[]
            continue
        unique={(tuple(e['source_span']),tuple(e['binding_span']),tuple(e['value_span'])):e for e in entries}
        for proof in unique.values():
            ev.validate_entry(proof,reasoning)
        result['groups'][side]=sorted(unique.values(),key=lambda e:(-e['quality'],-e['score'],*e['source_span']))[:16]
    return result,{**diag,'context_scope_rules':True}


ev.collect=collect


def balanced(text):
    stack=[]
    pairs={']':'[',')':'('}
    for ch in text:
        if ch in '[(':
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop()!=pairs[ch]:
                return False
    return not stack


def complete(entry):
    value=entry['value_signature']
    if value['kind']=='date':
        year,month,day=value['value']
        return bool(year and (year>=1000 or set(value['modifiers'])&{'bc','bce','ad','ce'})
                    and (month is None or 1<=month<=12) and (day is None or 1<=day<=31))
    return value['kind'] in ('number','attribute') and bool(str(value['value']).strip())


def scope_conflict(block,proofs,subjects,kind):
    """Reject an extra unmatched calendar year that competes with target facts."""
    if kind not in ev.DATE_KINDS:
        return False
    a,b=block['source_span']
    body=ev.masked(block['text'],subjects)
    values=[(v,(a+x,a+y)) for v,(x,y) in ev.date_values(body) if v[0]>=1000]
    for value,(x,y) in values:
        if any(e['value_span'][0]<=x<y<=e['value_span'][1] for e in proofs):
            continue
        # Check the target relation clause, not every other year in the context
        # window. A birth year before "died" or another subject's year is not a
        # conflicting death date.
        scopes=[]
        for e in proofs:
            ba,bb=e['binding_span'];cue=e['value_signature'].get('relation_span')
            start=cue[1] if cue else 0
            end=bb-ba
            if cue:
                text=ev.masked(block['text'][ba-a:bb-a],subjects)
                for other,pattern in ev.RELATIONS.items():
                    if other==kind:
                        continue
                    m=re.search(pattern,text[start:],re.I)
                    if m:
                        end=min(end,start+m.start())
            scopes.append((ba+start,ba+end,e))
        relevant=[e for lo,hi,e in scopes if lo<=x<y<=hi]
        if relevant and not any(e['value_signature']['kind']=='date'
                   and all(u is None or v is None or u==v for u,v in zip(value,e['value_signature']['value']))
                   for e in relevant):
            return True
    return False


def block_candidates(question,reasoning,baseline,use_attribute=False):
    # Do not mutate the historical algorithm globals.
    local=fork(prior,ev=ev,MAX_BLOCKS_PER_SIDE=32)
    raw,info=local.block_candidates(question,reasoning,baseline,use_attribute)
    found,diagnostic=ev.collect(question,reasoning,baseline,use_attribute)
    counts=Counter()
    if not raw or not found:
        return {},{**info,'integrity_rejections':dict(counts),'integrity_version':'complete_target_value_v1'}
    result={side:[] for side in SIDES}
    known,_=prior.proofs(question,reasoning,baseline,use_attribute)
    all_proofs=[e for entries in found['groups'].values() for e in entries if complete(e)]
    for side in SIDES:
        for block in raw[side]:
            if not balanced(block['text']):
                counts['open_bracket_or_parenthesis']+=1
                continue
            a,b=block['source_span']
            bound=[e for e in found['groups'][side]
                   if a<=e['binding_span'][0]<e['binding_span'][1]<=b and complete(e)]
            if not bound:
                counts['no_complete_value_bound_to_target']+=1
                continue
            contained=[e for e in all_proofs if a<=e['binding_span'][0]<e['binding_span'][1]<=b]
            if scope_conflict(block,contained,found['subjects'],found['relation']):
                counts['unbound_competing_calendar_value']+=1
                continue
            if side in known:
                old=known[side]['value_signature']
                precise=any(e['value_signature']['kind']=='date' and old['kind']=='date'
                    and sum(v is not None for v in e['value_signature']['value'])>sum(v is not None for v in old['value'])
                    for e in bound)
                new_scope=any(q not in baseline['memory_text'].casefold() for q in block['qualifiers'])
                missing_side=any(e['side'] not in known for e in contained)
                if not precise and not new_scope and not missing_side:
                    counts['repeated_selected_value_without_new_support']+=1
                    continue
            x={**block,'binding_confirmed':True,'complete_value_proofs':bound,
               'context_value_proofs':contained,
               'integrity_rule':'complete_source_value_for_this_subject',
               'quality':[block['quality'][0],block['quality'][1],1,*block['quality'][3:]]}
            result[side].append(x)
        ranked=sorted(result[side],key=lambda e:(*[-v for v in e['quality']],*e['source_span']))
        compact=sorted(ranked,key=lambda e:(len(e['text']),*e['source_span']))[:2]
        retained=ranked[:prior.MAX_BLOCKS_PER_SIDE-len(compact)]
        for e in compact+ranked:
            if len(retained)>=prior.MAX_BLOCKS_PER_SIDE:
                break
            if e not in retained:
                retained.append(e)
        result[side]=retained
    return result,{**info,'integrity_rejections':dict(counts),
        'candidate_counts':{s:len(v) for s,v in result.items()},
        'integrity_version':'complete_target_value_v1'}


def validate_selected(entry,reasoning):
    prior.validate_selected(entry,reasoning)
    if entry['type']=='continuous_evidence_block':
        if not balanced(entry['text']) or not entry.get('complete_value_proofs'):
            raise ValueError('Incomplete evidence block')
        a,b=entry['source_span']
        for proof in entry['complete_value_proofs']:
            ev.validate_entry(proof,reasoning)
            if (proof['side']!=entry['side'] or proof['subject']!=entry['subject'] or not complete(proof)
                    or not a<=proof['binding_span'][0]<proof['binding_span'][1]<=b):
                raise ValueError('Evidence target/value proof differs')
        for proof in entry.get('context_value_proofs',[]):
            ev.validate_entry(proof,reasoning)
            if not complete(proof) or not a<=proof['binding_span'][0]<proof['binding_span'][1]<=b:
                raise ValueError('Evidence context/value proof differs')
