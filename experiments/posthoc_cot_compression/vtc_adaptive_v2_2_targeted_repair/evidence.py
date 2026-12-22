"""Conservative, span-preserving evidence recovery from the completed CoT.

No future questions, gold labels, external facts or model calls are accepted.
"""
from __future__ import annotations
import re
from collections import Counter

from experiments.posthoc_cot_compression.segmentation_batch import segmentation
from experiments.posthoc_cot_compression.vtc_adaptive_v2_1 import algorithm as old
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2.subjects import parse_subjects

subject_match=old.branch.subject_match
TOKEN=re.compile(r"[^\W_]+",re.UNICODE)
CITATION=re.compile(r"\[\s*\d+\s*\]|\bparagraph\s+\d+\b",re.I)
UNCERTAIN=re.compile(r"\b(?:not|never|neither|possibly|probably|uncertain|disputed|contradict\w*)\b|n['’]t\b",re.I)
RELATIONS={
    'birth':r'\b(?:born|birth)\b','death':r'\b(?:died|death)\b',
    'publication':r"\b(?:releas\w*|publish\w*|came out|come out)\b",
    'formation':r'\b(?:founded|formed|formation|established|inception)\b',
    'species':r'\b(?:species)\b','capacity':r'\b(?:capacity|holds?|seats?|accommodat\w*)\b',
    'acts':r'\bacts?\b','albums':r'\balbums?\b',
    'case':r'\b(?:decided|ruled|decision|ruling)\b',
    'battle':r'\b(?:battle|fought|took place)\b',
}
DATE_KINDS={'birth','death','publication','formation','case','battle'}
MONTHS={m.lower():i+1 for i,m in enumerate('January February March April May June July August September October November December'.split())}
MONTH='|'.join(MONTHS)
DATE=re.compile(r'\b(?P<iy>\d{3,4})-(?P<im>\d{2})-(?P<id>\d{2})\b'
    rf'|\b(?P<dm>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mm>{MONTH})\s+(?P<ym>\d{{1,4}})\b'
    rf'|\b(?P<md>{MONTH})\s+(?P<dd>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<yd>\d{{1,4}})\b',re.I)
FACT_VERB=re.compile(r"\b(?:is|was|are|were|born|birth|died|death|released|published|formed|founded|established|has|contains|belongs)\b|it's",re.I)
CONTINUATION=re.compile(r"^(?:(?:paragraph\s*\[\d+\]|the relevant paragraph.{0,25}|it)\s*(?:says?|states?|mentions?|gives|is|,|which|that)*\s*)?(?:[\"']?\s*(?:he|she|it|it's|his|her|its)\b|.*?\b(?:says?|states?)\s+(?:that\s+)?(?:he|she|it|it's)\b)",re.I)


def mentions(subject,text):
    spans=list(TOKEN.finditer(text));tokens=[m.group().casefold() for m in spans]
    variants=[subject,re.sub(r'\s*\([^()]+\)$','',subject).strip()]
    found=set()
    for v in variants:
        target=old.branch._tokens(v);n=len(target)
        if not n:continue
        for i in range(len(tokens)-n+1):
            if tokens[i:i+n]==target:found.add((spans[i].start(),spans[i+n-1].end()))
    return sorted((a,b) for a,b in found if not any(x<=a and y>=b and (x,y)!=(a,b) for x,y in found))


def mask_ranges(text,ranges):
    chars=list(text)
    for a,b in ranges:
        for i in range(a,b):chars[i]=' '
    return ''.join(chars)


def masked(text,subjects):
    ranges=[r for sub in subjects for r in mentions(sub,text)]
    ranges += [m.span() for m in CITATION.finditer(text)]
    return mask_ranges(text,ranges)


def relation(question,subjects,use_attribute):
    q=masked(question,subjects)
    kind=old.attr.attribute_kind(q) if use_attribute else None
    if kind:return kind
    if re.search(r'\b(?:born|birth|older|younger)\b',q,re.I):return 'birth'
    for k,pat in RELATIONS.items():
        if re.search(pat,q,re.I):return k
    if re.search(r'\bcase\b',q,re.I):return 'case'
    if re.search(r'\b(?:film|movie|album|book|song)\b',q,re.I) and re.search(r'\b(?:first|earlier|later|recent)\b',q,re.I):
        return 'publication'
    return None


def source_subjects(question,reasoning,baseline,use_attribute):
    def trim_predicate(names):
        trimmed=[]
        for s in names:
            s=re.sub(r",?\s+(?:was|were|is|are)\s+(?:born|released|published|formed|founded|established)\s+(?:first|earlier|later|more recently).*$",'',s,flags=re.I)
            s=re.sub(r"\s+(?:took place|came first|come first)$",'',s,flags=re.I)
            trimmed.append(s.strip(' ,'))
        return trimmed
    ss=baseline.get('old_subjects')
    if ss and len(ss)==2:
        clean=trim_predicate(ss)
        return clean,'past_question_predicate_suffix_removed' if clean!=list(ss) else 'sealed_subjects'
    parsed=parse_subjects(question,reasoning,use_attribute=use_attribute)
    if parsed['subjects']:return list(parsed['subjects']),parsed['mode']
    # Original past-question parser may still provide a pair when lexical
    # source validation failed. Candidates must independently bind both names.
    ss=old.attr.compared_subjects(question) if use_attribute else old.branch.compared_subjects(question)
    return (trim_predicate(ss),'past_question_parser') if ss else (None,'unresolved')


def protected_sentences(reasoning,subjects):
    protected=set()
    for sub in subjects:
        for a,b in mentions(sub,reasoning):
            protected.update(i for i in range(a,b) if reasoning[i] in '.!?')
            # The old question parser can strip a terminal title question mark.
            # Mask it only at a known name occurrence; fact/value gates still apply.
            while b<len(reasoning) and reasoning[b] in '?!':
                protected.add(b);b+=1
            last=TOKEN.findall(reasoning[a:b])
            if b<len(reasoning) and reasoning[b]=='.' and last and last[-1].casefold() in {'inc','co','ltd','corp','jr','sr'}:
                protected.add(b)
    result=[];offset=0
    boundary=re.compile(r"""[.!?]\s+(?=["'(\[]?[^\W_])""",re.UNICODE)
    for paragraph in reasoning.splitlines(keepends=True):
        body=paragraph.rstrip('\r\n');dots=segmentation.protected_periods(body)
        for m in re.finditer(r'\b(?:Col|Capt|Lt|Gen|Sen|Rep|Hon|Rev|Gov)\.',body):
            dots.add(m.end()-1)
        start=0
        ends=[m.end() for m in boundary.finditer(body)
              if m.start() not in dots and offset+m.start() not in protected]+[len(body)]
        for end in ends:
            a,b=start,end
            while a<b and body[a].isspace():a+=1
            while b>a and body[b-1].isspace():b-=1
            if a<b:result.append(dict(index=len(result),start=offset+a,end=offset+b,text=body[a:b]))
            start=end
        offset+=len(paragraph)
    if re.sub(r'\s+','',reasoning)!=re.sub(r'\s+','',''.join(u['text'] for u in result)):
        raise AssertionError('Protected splitting lost or reordered source characters')
    return result,protected


def clean_fact(unit,protected):
    t=unit['text']
    if old.value.LOW_VALUE.search(t):return False
    if any(c=='?' and unit['start']+i not in protected for i,c in enumerate(t)):return False
    if re.match(r'^\s*(?:the question|question:|who |what |which |when |where |how )',t,re.I):return False
    return True


def unicode_anchors(text):
    return {m.group().casefold() for m in TOKEN.finditer(text)
            if len(m.group())>=4 and m.group()[0].isupper() and m.group().casefold() not in old.value.STOP}


def score(text,question):
    anchors=unicode_anchors(text)
    # Same weights as the original source-unit score, with Unicode name tokens.
    fields=old.value.relation_fields(text,(0,len(text)))
    return (1+2*bool(fields)+.9*bool(old.value.FACT_CUE.search(text))
        +.5*bool(re.search(r'\[\d+\]',text))+.3*bool(old.value.DATE.search(text))
        +min(1.2,.35*len(old.value._words(text)&old.value._words(question)))
        +min(.6,.2*len(anchors))-max(0,(len(text)-250)/120))


def date_values(text):
    found=[];used=[]
    for m in DATE.finditer(text):
        if m.group('iy'):v=(int(m.group('iy')),int(m.group('im')),int(m.group('id')))
        elif m.group('ym'):v=(int(m.group('ym')),MONTHS[m.group('mm').lower()],int(m.group('dm')))
        else:v=(int(m.group('yd')),MONTHS[m.group('md').lower()],int(m.group('dd')))
        if v[1] not in range(1,13) or v[2] not in range(1,32):continue
        found.append((v,m.span()));used.append(m.span())
    for m in re.finditer(rf'\b({MONTH})\s+(\d{{1,4}})\b',text,re.I):
        if not any(a<=m.start()<b for a,b in used):
            found.append(((int(m.group(2)),MONTHS[m.group(1).lower()],None),m.span()));used.append(m.span())
    for m in re.finditer(r'\b\d{1,4}\b',text):
        if not any(a<=m.start()<b for a,b in used):found.append(((int(m.group()),None,None),m.span()))
    return found


def compatible(a,b):
    if a['kind']!=b['kind'] or a['modifiers']!=b['modifiers']:return False
    if a['kind']=='date':
        return all(x is None or y is None or x==y for x,y in zip(a['value'],b['value']))
    return a['value']==b['value']


def extract_value(text,subjects,kind,inherited=False):
    t=masked(text,subjects)
    if UNCERTAIN.search(t):return None,'negation_or_uncertainty'
    if kind in ('botanical_family','nationality'):
        values=old.attr.explicit_values(t,kind)
        if len(values)!=1:return None,'attribute_not_single_explicit_value'
        val=next(iter(values));m=re.search(re.escape(val),t,re.I)
        return dict(kind='attribute',value=val,modifiers=[],relative_span=list(m.span()),relation=kind),'explicit_attribute'
    cue=re.search(RELATIONS[kind],t,re.I) if kind in RELATIONS else None
    start=cue.end() if cue else 0;end=len(t);mode='explicit_relation'
    if cue:
        for k,pat in RELATIONS.items():
            if k==kind:continue
            m=re.search(pat,t[start:],re.I)
            if m:end=min(end,start+m.start())
    elif kind=='publication' and re.search(r"\b(?:is|was|it's)\s+(?:a|an)?",t,re.I) and re.search(r'\b(?:film|movie|album|song|book|novel|documentary)\b',t,re.I):
        mode='source_year_classification'
    elif inherited:mode='joint_ellipsis'
    else:return None,'relation_not_explicit'
    if kind not in DATE_KINDS:
        # In "has 120 species"/"is an opera in 3 acts", the count is before
        # the relation noun. Keep the full binding clause for uniqueness checks.
        start=0
    segment=t[start:end]
    mods={m.group().casefold() for m in re.finditer(r'\b(?:Julian|Gregorian|BC|BCE|AD|CE)\b',segment,re.I)}
    # "about X, a 1968 film" and "formed in 2001 after dissolution" do
    # not make the date approximate/bounded. Only value-attached modifiers do.
    mods.update(m.group(1).casefold() for m in re.finditer(
        rf'\b(over|under|at least|at most|about|around|circa|before|after)\s+(?=\d|{MONTH})',segment,re.I))
    mods=sorted(mods)
    if kind in DATE_KINDS:
        values=date_values(segment)
        if not values:return None,'no_value_outside_subject_and_citations'
        all_values=[dict(kind='date',value=list(v),modifiers=mods,relative_span=[start+a,start+b],relation=kind) for v,(a,b) in values]
        if any(not compatible(a,b) for a in all_values for b in all_values):return None,'multiple_incompatible_values'
        best=max(all_values,key=lambda x:sum(v is not None for v in x['value']))
        if (best['value'][0]<1000 and best['value'][1] is None
                and not set(mods)&{'bc','bce','ad','ce'}):
            return None,'noncalendar_numeric_value'
        best['relation_span']=list(cue.span()) if cue else None
        return best,mode
    values=list(old.value.NUMBER.finditer(segment))
    distinct={m.group() for m in values}
    if len(distinct)!=1:return None,'count_not_single_value'
    m=values[0]
    return dict(kind='number',value=m.group(),modifiers=mods,relative_span=[start+m.start(),start+m.end()],relation=kind,
                relation_span=None),mode


def directly_bound(text,subject,info):
    """Reject a mere mention after the value or before somebody else's fact."""
    positions=mentions(subject,text);vstart=info['relative_span'][0];cue=info.get('relation_span')
    for a,b in positions:
        if b>vstart or (cue and b>cue[0]):continue
        before=text[:a]
        prev=re.search(r"([^\W_]+)([\s-]+)$",before,re.UNICODE)
        if (prev and prev.group(1)[0].isupper() and prev.group(1).casefold() not in old.value.STOP
                and prev.group(1).casefold() not in {'sir','lord','lady','dr','mr','mrs','ms','saint'}):
            continue
        between=text[b:(cue[0] if cue else vstart)]
        if re.search(r"\b(?:father|mother|wife|husband|son|daughter|brother|sister)\b",between,re.I):continue
        # Other named people before the target relation break the binding.
        names=[m for m in TOKEN.finditer(between)]
        if any(x.group()[0].isupper() and y.group()[0].isupper()
               and x.group().casefold() not in old.value.STOP and y.group().casefold() not in old.value.STOP
               and re.fullmatch(r'\s+',between[x.end():y.start()])
               for x,y in zip(names,names[1:])):continue
        return True
    return False


def make_entry(reasoning,start,end,binding_start,binding_end,side,subject,value_info,route,quality,question,context_span=None):
    # Both rendered evidence and its narrower binding/value span are exact
    # source substrings. No name or number is synthesized into the evidence.
    body=reasoning[start:end];bound=reasoning[binding_start:binding_end]
    x,y=value_info['relative_span']
    value_span=[binding_start+x,binding_start+y]
    indices=[i for i,(a,b) in enumerate(segmentation.sentence_spans(reasoning)) if a<end and start<b]
    return dict(side=side,subject=subject,source_index=indices[0],original_source_indices=indices,
        source_span=[start,end],expression_source_span=[start,end],
        source_text=body,text=body,representation='repair_source_quote',binding_span=[binding_start,binding_end],
        value_span=value_span,value_text=reasoning[value_span[0]:value_span[1]],value_signature=value_info,
        route=route,quality=quality,score=score(bound,question),context_span=context_span)


def validate_entry(e,reasoning):
    a,b=e['source_span'];x,y=e['binding_span'];v,w=e['value_span']
    if reasoning[a:b]!=e['source_text'] or e['text']!=reasoning[a:b] or not a<=x<y<=b or not x<=v<w<=y:
        raise ValueError('Repair source/binding span differs')
    if reasoning[v:w]!=e['value_text']:raise ValueError('Repair value source span differs')
    if not old.branch.subject_match(e['subject'],reasoning[x:y]) and e['route']!='adjacent_binding':
        raise ValueError('Repair name absent from binding clause')


def collect(question,reasoning,baseline,use_attribute=False):
    subjects,parse_mode=source_subjects(question,reasoning,baseline,use_attribute)
    if not subjects:return None,{'reason':'subjects_unresolved','parse_mode':parse_mode}
    kind=relation(question,subjects,use_attribute)
    if kind is None:return None,{'reason':'relation_unresolved','subjects':subjects,'parse_mode':parse_mode}
    units,protected=protected_sentences(reasoning,subjects)
    groups={'left':[],'right':[]};reject=Counter()
    for unit in units:
        if not clean_fact(unit,protected):reject['nonfactual_or_question']+=1;continue
        hits=[mentions(s,unit['text']) for s in subjects]
        for side_i,(side,subject) in enumerate(zip(('left','right'),subjects)):
            if not hits[side_i]:continue
            other=1-side_i
            if not hits[other]:
                info,why=extract_value(unit['text'],subjects,kind)
                if info and directly_bound(unit['text'],subject,info) and FACT_VERB.search(masked(unit['text'],subjects)):
                    route='title_protected_direct' if any(unit['start']<=p<unit['end'] for p in protected) else 'unicode_direct'
                    groups[side].append(make_entry(reasoning,unit['start'],unit['end'],unit['start'],unit['end'],side,subject,info,route,3,question))
                else:reject[why]+=1
            elif len(hits[side_i])==len(hits[other])==1:
                ordered=sorted((v[0][0],i) for i,v in enumerate(hits))
                first,second=ordered[0][1],ordered[1][1]
                cut=hits[second][0][0];first_text=unit['text'][:cut];second_text=unit['text'][cut:]
                first_info,_=extract_value(first_text,subjects,kind)
                inherited=bool(first_info and re.search(r"\b(?:'s|as|is|was)\b",masked(second_text,subjects),re.I))
                parts=[(first,0,cut,False),(second,cut,len(unit['text']),inherited)]
                part=next(p for p in parts if p[0]==side_i)
                info,why=extract_value(unit['text'][part[1]:part[2]],subjects,kind,part[3])
                if info and first_info and directly_bound(unit['text'][part[1]:part[2]],subject,info):
                    # Keep the entire joint sentence for elliptical relations,
                    # while recording a separate binding span for each entity.
                    groups[side].append(make_entry(reasoning,unit['start'],unit['end'],unit['start']+part[1],unit['start']+part[2],
                        side,subject,info,'joint_binding',2,question,[unit['start'],unit['end']]))
                else:reject['joint_'+why]+=1
            # A name-only heading immediately followed by a pronoun/paragraph
            # fact may bind the next sentence, with no other subject intervening.
            i=unit['index']
            if hits[other] or i+1>=len(units):continue
            heading_mask=masked(unit['text'],subjects)
            current_value,_=extract_value(unit['text'],subjects,kind)
            if current_value or len(unit['text'])>220 or re.search(r'\b(?:and|or|with|met|married|versus)\b',heading_mask,re.I):continue
            extras=unicode_anchors(heading_mask)-{'now','for','according','looking','paragraph','relevant'}
            if extras:reject['extra_name_in_antecedent']+=1;continue
            nxt=units[i+1]
            if not clean_fact(nxt,protected) or mentions(subjects[other],nxt['text']) or mentions(subject,nxt['text']):continue
            refs_a=set(re.findall(r'\[\s*(\d+)\s*\]',unit['text']))
            refs_b=set(re.findall(r'\[\s*(\d+)\s*\]',nxt['text']))
            if refs_a and refs_b and refs_a!=refs_b:
                reject['adjacent_citation_switch']+=1;continue
            if not CONTINUATION.search(nxt['text'].strip()):reject['no_explicit_adjacent_continuation']+=1;continue
            if re.search(r'\b(?:and|or|whereas)\b',nxt['text'],re.I):reject['ambiguous_adjacent_clause']+=1;continue
            info,why=extract_value(nxt['text'],subjects,kind)
            if info and FACT_VERB.search(masked(nxt['text'],subjects)):
                groups[side].append(make_entry(reasoning,unit['start'],nxt['end'],nxt['start'],nxt['end'],side,subject,info,
                    'adjacent_binding',2,question,[unit['start'],nxt['end']]))
            else:reject['adjacent_'+why]+=1
    conflicts={}
    for side,entries in groups.items():
        unique={}
        for e in entries:
            validate_entry(e,reasoning)
            unique[tuple(e['source_span'])+tuple(e['binding_span'])]=e
        entries=list(unique.values())
        signatures=[e['value_signature'] for e in entries]
        if any(not compatible(a,b) for a in signatures for b in signatures):
            conflicts[side]='multiple_source_values';entries=[]
        entries.sort(key=lambda e:(-e['quality'],-e['score'],e['source_span'][0],e['source_span'][1]))
        groups[side]=entries[:4]
    return dict(subjects=subjects,relation=kind,groups=groups,conflicts=conflicts),dict(parse_mode=parse_mode,rejections=dict(reject))
