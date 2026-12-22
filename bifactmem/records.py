"""Small portable records with explicit construction/evaluation separation."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

FORBIDDEN_SOURCE_KEYS = frozenset({'future_questions', 'future_question', 'gold', 'labels', 'answers',
                                 'facts', 'predictions', 'evaluation', 'questions'})


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def source_record(value: Mapping) -> dict:
    if not isinstance(value, Mapping):
        raise TypeError('Source input must be a JSON object')
    forbidden = FORBIDDEN_SOURCE_KEYS.intersection(value)
    if forbidden:
        raise ValueError('Keep future evaluation fields in a separate file: ' + ', '.join(sorted(forbidden)))
    result = {}
    for key in ('old_question', 'old_answer', 'reasoning'):
        item = value.get(key)
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'Missing nonempty source field: {key}')
        result[key] = item
    flag = value.get('use_attribute', False)
    if not isinstance(flag, bool):
        raise TypeError('use_attribute must be Boolean')
    result.update(id=str(value.get('id') or digest(result)[:16]), use_attribute=flag)
    return result


def seal_memory(source: Mapping, selection: Mapping, *, counter: Mapping,
                rewrites_enabled: bool = False) -> dict:
    source = source_record(source)
    memory = str(selection['memory_text'])
    result = {'schema_version': 'bifactmem.memory.v1', 'source_id': source['id'],
              'old_question': source['old_question'], 'old_answer': source['old_answer'],
              'source_sha256': digest(source), 'budget': int(selection['budget']),
              'memory_text': memory, 'memory_sha256': digest(memory),
              'token_counter': dict(counter), 'rewrites_enabled': bool(rewrites_enabled),
              'selection': dict(selection)}
    result['record_sha256'] = digest(result)
    validate_memory(result)
    return result


def validate_memory(record: Mapping) -> None:
    if record.get('schema_version') != 'bifactmem.memory.v1':
        raise ValueError('Unsupported memory record')
    body = {k: v for k, v in record.items() if k != 'record_sha256'}
    if digest(body) != record.get('record_sha256') or digest(record['memory_text']) != record.get('memory_sha256'):
        raise ValueError('Sealed memory record changed')
    if record['selection']['memory_text'] != record['memory_text']:
        raise ValueError('Saved selection and sealed memory differ')
    if record['selection']['budget'] != record['budget']:
        raise ValueError('Saved and declared budgets differ')
    if not 0 <= record['selection']['placeholder_incremental_tokens'] <= record['budget'] - 3:
        raise ValueError('Saved placeholder budget is invalid')
