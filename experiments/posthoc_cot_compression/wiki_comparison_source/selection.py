from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT, load_json
from experiments.posthoc_cot_compression.musique_preflight.protocol import contains_answer, normalize_answer
from experiments.posthoc_cot_compression.wiki2_transfer.protocol import (
    answer_aliases, canonical, context_paragraphs, evidence_triples, read_examples,
)


DATA = PROJECT_ROOT / "evaluation/data/2wiki/dev.json"
OLD_SOURCE = PROJECT_ROOT / "outputs/posthoc_cot_compression/wiki2_transfer_v1/source_inputs.json"
OLD_EVAL = PROJECT_ROOT / "outputs/posthoc_cot_compression/wiki2_transfer_v1/evaluation_manifest.json"
SEED = "new_comparison_two_fact_source_20261013_v1"
TARGETS = {"publication date": 120, "date of birth": 100,
           "date of death": 50, "inception": 30}


def triple_key(triple) -> tuple[str, str, str]:
    return tuple(canonical(value) for value in triple)


def future_question(subject: str, relation: str) -> str:
    if relation == "publication date":
        return f"What is the publication date of {subject}?"
    if relation == "date of birth":
        return f"On what date was {subject} born?"
    if relation == "date of death":
        return f"On what date did {subject} die?"
    if relation == "inception":
        return f"When was {subject} established?"
    raise ValueError(relation)


def prior() -> tuple[set[str], set[tuple[str, str, str]]]:
    ids = {item["id"] for item in load_json(OLD_SOURCE)}
    triples = set()
    for item in load_json(OLD_EVAL):
        branch = item.get("branch") or {}
        triples.update(triple_key(edge) for edge in branch.get("evidence") or [])
    return ids, triples


def build(data_path: Path = DATA, targets: dict[str, int] | None = None):
    targets = dict(TARGETS if targets is None else targets)
    if not targets or any(relation not in TARGETS or count < 1
                          for relation, count in targets.items()):
        raise ValueError("Invalid predeclared comparison relation targets")
    used_ids, old_triples = prior()
    pools = {relation: [] for relation in targets}
    skipped = Counter()
    seen_ids = set()
    for row in read_examples(data_path):
        if canonical(row.get("type", "")) != "comparison":
            continue
        cid = str(row.get("_id") or row.get("id") or "")
        if not cid or cid in seen_ids:
            raise ValueError("Missing or duplicate official 2Wiki source ID")
        seen_ids.add(cid)
        if cid in used_ids:
            skipped["prior_source"] += 1
            continue
        try:
            edges = evidence_triples(row.get("evidences"))
            paragraphs = context_paragraphs(row.get("context"))
        except (TypeError, ValueError):
            skipped["bad_schema"] += 1
            continue
        if len(edges) != 2 or len(paragraphs) < 2 or not row.get("question"):
            skipped["not_two_supported_evidence_rows"] += 1
            continue
        relation = canonical(edges[0][1])
        if (relation not in pools or canonical(edges[1][1]) != relation or
                canonical(edges[0][0]) == canonical(edges[1][0]) or
                normalize_answer(edges[0][2]) == normalize_answer(edges[1][2]) or
                any(normalize_answer(edge[2]) == normalize_answer(row.get("answer", ""))
                    for edge in edges)):
            skipped["relation_or_value_collision"] += 1
            continue
        keys = [triple_key(edge) for edge in edges]
        if any(key in old_triples for key in keys):
            skipped["prior_evidence_triple"] += 1
            continue
        context = "\n".join(p["paragraph_text"] for p in paragraphs)
        if any(not contains_answer(context, edge[2]) for edge in edges):
            skipped["target_absent_from_context"] += 1
            continue
        questions = [future_question(edge[0], relation) for edge in edges]
        if any(contains_answer(question, edge[2]) for question, edge in zip(questions, edges)):
            skipped["future_question_contains_answer"] += 1
            continue
        pools[relation].append((cid, row, paragraphs, edges, questions, keys))
    for relation, pool in pools.items():
        pool.sort(key=lambda item: hashlib.sha256(
            f"{SEED}:{relation}:{item[0]}".encode("utf-8")).hexdigest())
    selected = []
    selected_triples = set()
    selected_by_relation = Counter()
    for rank in range(max(len(pool) for pool in pools.values())):
        for relation in targets:
            if selected_by_relation[relation] >= targets[relation] or rank >= len(pools[relation]):
                continue
            candidate = pools[relation][rank]
            if any(key in selected_triples for key in candidate[5]):
                skipped["reused_new_evidence_triple"] += 1
                continue
            selected.append((relation, candidate))
            selected_by_relation[relation] += 1
            selected_triples.update(candidate[5])
        if all(selected_by_relation[r] == targets[r] for r in targets):
            break
    if any(selected_by_relation[r] != targets[r] for r in targets):
        raise ValueError(f"Insufficient unique comparison facts: {dict(selected_by_relation)}, "
                         f"pools={ {r: len(p) for r, p in pools.items()} }, skipped={dict(skipped)}")
    sources, evaluation = [], []
    seen_qa = set()
    for position, (relation, (cid, row, paragraphs, edges, questions, keys)) in enumerate(selected):
        facts = []
        for index, (edge, question) in enumerate(zip(edges, questions), 1):
            qa = canonical(question), normalize_answer(edge[2])
            if qa in seen_qa:
                raise ValueError("Duplicate future question-answer within new queue")
            seen_qa.add(qa)
            aliases = answer_aliases(edge[2], "date of birth")
            facts.append({"fact_id": f"{cid}__branch{index}", "kind": "comparison_branch",
                          "step": index, "relation": relation, "question": question,
                          "answer": edge[2], "answer_aliases": aliases,
                          "source_evidence_triple": list(edge)})
        sources.append({"id": cid, "question": str(row["question"]).strip(),
                        "paragraphs": paragraphs, "relation_stratum": relation})
        evaluation.append({"id": cid, "position": position,
                           "original_answer": str(row["answer"]).strip(),
                           "original_answer_aliases": [],
                           "relation_stratum": relation, "facts": facts})
    audit = {"seed": SEED, "frozen_sources": len(sources),
             "source_ids_excluded_from_old_2wiki_queue": len(used_ids),
             "old_evidence_triples_excluded": len(old_triples),
             "structural_pool_by_relation": {r: len(p) for r, p in pools.items()},
             "selected_by_relation": dict(selected_by_relation),
             "unique_future_evidence_triples": len(selected_triples),
             "unique_future_qa": len(seen_qa), "skipped": dict(skipped),
             "scope": "Official comparison evidence provides candidate labels only. "
                      "Generated CoT must later be checked for source support."}
    return sources, evaluation, audit
