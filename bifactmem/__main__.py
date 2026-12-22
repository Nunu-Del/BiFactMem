"""Portable commands for construction, sealed readback and integrity checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text('utf-8'))


def save(path, value):
    from experiments.posthoc_cot_compression.io_utils import atomic_json
    atomic_json(value, Path(path))


def verify():
    import hashlib
    root = Path(__file__).resolve().parents[1]
    manifest = load(Path(__file__).resolve().parent / 'resources/source_manifest.json')
    for name, expected in manifest['files'].items():
        p = root / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen implementation changed: ' + name)
    print(f"Verified {len(manifest['files'])} byte-preserved implementation files.")


def main(argv=None):
    parser = argparse.ArgumentParser(description='BiFactMem frozen memory construction and readback')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('verify', help='Verify byte-preserved scientific implementation files')
    p = sub.add_parser('compress', help='Construct memory from source-only input')
    p.add_argument('--source', required=True)
    p.add_argument('--model-path', required=True)
    p.add_argument('--budget', type=int, choices=(128, 192, 256), default=128)
    p.add_argument('--output', required=True)
    p.add_argument('--no-rewrite', action='store_true', help='Disable optional rewriting; this is a distinct execution mode')
    p.add_argument('--verify-weights', action='store_true')
    p = sub.add_parser('readback', help='Audit both actual questions, then generate and score')
    p.add_argument('--memories', required=True)
    p.add_argument('--questions', required=True)
    p.add_argument('--model-path', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--verify-weights', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'verify': return verify()

    from .runtime import VTCReader
    from .core import construct_memory
    from .records import source_record, seal_memory, validate_memory
    from .evaluation import audit_questions, score_prediction, summarize
    if args.command == 'compress':
        raw = load(args.source)
        many = isinstance(raw, list)
        sources = [source_record(x) for x in raw] if many else [source_record(raw)]
        if not sources or len({s['id'] for s in sources}) != len(sources):
            raise ValueError('Sources must be nonempty with distinct IDs')
        reader = VTCReader(args.model_path, verify_weights=args.verify_weights)
        results = []
        for source in sources:
            rewrite = None if args.no_rewrite else reader.rewriter(source['old_question'], source['old_answer'])
            selected = construct_memory(source['old_question'], source['old_answer'], source['reasoning'],
                budget=args.budget, count_tokens=reader.placeholder_count,
                use_attribute=source['use_attribute'], rewrite=rewrite)
            results.append(seal_memory(source, selected, counter=reader.identity,
                                       rewrites_enabled=not args.no_rewrite))
        save(args.output, results if many else results[0])
        print(f'Sealed {len(results)} memories. Actual future prompts have not been evaluated.')
        return

    raw = load(args.memories)
    memories = raw if isinstance(raw, list) else [raw]
    if not memories or len({m['source_id'] for m in memories}) != len(memories):
        raise ValueError('Need nonempty, unique sealed memories')
    for m in memories: validate_memory(m)
    questions = load(args.questions)
    if not isinstance(questions, list): raise ValueError('Evaluation file must be a list of source/question groups')
    ids = [q['source_id'] for q in questions]
    if len(ids) != len(set(ids)) or set(ids) != {m['source_id'] for m in memories}:
        raise ValueError('Evaluation sources must exactly match the sealed memories')
    by_id = {q['source_id']: q['questions'] for q in questions}
    reader = VTCReader(args.model_path, verify_weights=args.verify_weights)
    jobs = []
    for m in memories:
        group = by_id[m['source_id']]
        for q in group: score_prediction('', q['answers'])
        audited = audit_questions(m, group, reader)
        for row, q in zip(audited, group): row['answers'] = q['answers']; jobs.append(row)
    # Every prompt is budget-checked before the first GPU generation call.
    from experiments.posthoc_cot_compression.short_answer_regrade.parser import parse_short_answer_v2
    results = []
    for job in jobs:
        inference = reader.generate(job['prompt'], max_new=64)
        prediction, closed = parse_short_answer_v2(inference['decoded'])
        em, f1 = score_prediction(prediction, job['answers'])
        results.append({**job, 'prediction': prediction, 'closed_answer_tag': closed,
                        'em': em, 'f1': f1, 'inference': inference})
    save(args.output, {'schema_version': 'bifactmem.readback.v1', 'summary': summarize(results), 'rows': results})
    print(json.dumps(summarize(results), indent=2))


if __name__ == '__main__': main()
