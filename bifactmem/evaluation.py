"""Audit real future prompts only after all memories have been sealed."""
from __future__ import annotations

from .records import validate_memory


def audit_questions(memory: dict, questions: list[dict], reader, *, enforce_budget: bool = True) -> list[dict]:
    """Build and audit both prompts; never regenerate or truncate memory."""
    validate_memory(memory)
    if len(questions) != 2:
        raise ValueError('The published protocol requires exactly two future questions per source')
    if len({q['id'] for q in questions}) != 2:
        raise ValueError('Future question IDs must be distinct within a source')
    audited = []
    for question in questions:
        text = question.get('question')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Future question text is required')
        full = reader.make_prompt(text, memory['old_question'], memory['memory_text'], memory['old_answer'])
        none = reader.make_prompt(text, memory['old_question'], '', memory['old_answer'])
        total, base = reader.count_prompt(full), reader.count_prompt(none)
        increment = total - base
        if total > 8192:
            raise ValueError('Complete future input exceeds 8192 tokens; refusing to truncate')
        if increment < 0 or (enforce_budget and increment > memory['budget']):
            raise ValueError('Actual future input violates the budget; memory stays sealed')
        audited.append({'source_id': memory['source_id'], 'question_id': question['id'],
                        'question': text, 'prompt': full, 'prompt_tokens': total,
                        'no_memory_prompt_tokens': base, 'added_tokens': increment,
                        'memory_sha256': memory['memory_sha256']})
    return audited


def score_prediction(prediction: str, aliases: list[str]) -> tuple[float, float]:
    from experiments.posthoc_cot_compression.musique_preflight.protocol import answer_scores
    if not aliases or not all(isinstance(x, str) and x.strip() for x in aliases):
        raise ValueError('Each question needs a nonempty list of accepted answer strings')
    return answer_scores(prediction, aliases)


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError('Cannot report metrics for an empty evaluation')
    grouped = {}
    for row in rows:
        group = grouped.setdefault(row['source_id'], {})
        if row['question_id'] in group:
            raise ValueError('Duplicate source/question outcome')
        group[row['question_id']] = row
    if any(len(group) != 2 for group in grouped.values()):
        raise ValueError('Each source must have two scored questions; do not silently drop failures')
    count = len(rows)
    return {'sources': len(grouped), 'questions': count,
            'strict_em': sum(r['em'] for r in rows) / count,
            'f1': sum(r['f1'] for r in rows) / count,
            'joint': sum(all(r['em'] == 1 for r in group.values()) for group in grouped.values()) / len(grouped),
            'mean_added_tokens': sum(r['added_tokens'] for r in rows) / count}
