from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterator

from experiments.posthoc_cot_compression.musique_preflight.protocol import (
    contains_answer, normalize_answer,
)


VERSION = "wiki2_bridge_comparison_two_edge_v1"
SEED = 20261010
CANDIDATES = 360
PILOT = 60
MIN_ELIGIBLE = 100
MAX_ELIGIBLE = 120
MIN_REASONING_TOKENS = 256
TOKEN_BUDGET = 247
FIRST_RELATIONS = {"director", "producer"}
SECOND_RELATIONS = {"date of birth", "date of death", "country of citizenship"}


def read_examples(path: Path) -> Iterator[dict]:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError("Official 2Wiki JSON must contain a list of examples")
        yield from data
    else:
        raise ValueError("Expected .json, .jsonl or .parquet 2Wiki validation data")


def canonical(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def context_paragraphs(raw: object) -> list[dict]:
    if isinstance(raw, dict):
        pairs = zip(raw.get("title") or [], raw.get("sentences") or [])
    elif isinstance(raw, list):
        pairs = raw
    else:
        raise ValueError("Unsupported context field")
    paragraphs = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed context paragraph")
        title, sentences = pair
        if not isinstance(sentences, list):
            raise ValueError("Context sentences are not a list")
        text = " ".join(str(sentence).strip() for sentence in sentences if str(sentence).strip())
        if title and text:
            paragraphs.append({"idx": index, "title": str(title).strip(),
                               "paragraph_text": text})
    return paragraphs


def evidence_triples(raw: object) -> list[tuple[str, str, str]]:
    if not isinstance(raw, list):
        raise ValueError("Missing evidence triples")
    triples = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError("Malformed evidence triple")
        triple = tuple(str(part).strip() for part in item)
        if all(triple):
            triples.append(triple)
    return triples


def single_question(subject: str, relation: str) -> str:
    verb = "directed" if relation == "director" else "produced"
    return f"Who {verb} {subject}?"


def two_edge_question(subject: str, first: str, second: str) -> str:
    role = "director" if first == "director" else "producer"
    if second == "country of citizenship":
        return f"Of which country was the {role} of {subject} a citizen?"
    if second == "date of birth":
        return f"On what date was the {role} of {subject} born?"
    if second == "date of death":
        return f"On what date did the {role} of {subject} die?"
    raise ValueError(second)


def answer_aliases(answer: str, relation: str) -> list[str]:
    if relation not in {"date of birth", "date of death"}:
        return [answer]
    clean = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", answer.strip(),
                   flags=re.I)
    parsed = None
    for pattern in ("%d %B %Y", "%B %d, %Y", "%B %d %Y",
                    "%d %b %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(clean, pattern)
            break
        except ValueError:
            continue
    if parsed is None:
        return [answer]
    month, day, year = parsed.strftime("%B"), parsed.day, parsed.year
    values = [answer, f"{day} {month} {year}", f"{month} {day}, {year}",
              f"{month} {day} {year}", parsed.strftime("%Y-%m-%d")]
    return list(dict.fromkeys(values))


def bridge_options(row: dict) -> list[dict]:
    kind = canonical(row.get("type", "")).replace("-", "_")
    if kind != "bridge_comparison":
        return []
    original_answer = normalize_answer(row.get("answer", ""))
    if not original_answer or not row.get("question"):
        return []
    triples = evidence_triples(row.get("evidences"))
    options = []
    for first in triples:
        subject, relation, bridge = first
        r1 = canonical(relation)
        if r1 not in FIRST_RELATIONS:
            continue
        for second in triples:
            bridge2, relation2, target = second
            r2 = canonical(relation2)
            if canonical(bridge) != canonical(bridge2) or r2 not in SECOND_RELATIONS:
                continue
            if len({canonical(subject), canonical(bridge), canonical(target)}) != 3:
                continue
            single = single_question(subject, r1)
            twohop = two_edge_question(subject, r1, r2)
            if (normalize_answer(bridge) == original_answer or
                    normalize_answer(target) == original_answer or
                    contains_answer(single, bridge) or contains_answer(twohop, target)):
                continue
            options.append({"subject": subject, "first_relation": r1,
                            "bridge": bridge, "second_relation": r2,
                            "target": target, "single_question": single,
                            "twohop_question": twohop,
                            "evidence": [list(first), list(second)]})
    return sorted(options, key=lambda x: (canonical(x["single_question"]),
                                          canonical(x["twohop_question"]),
                                          canonical(x["bridge"]), canonical(x["target"])))


def freeze_candidates(rows: Iterator[dict], *, limit: int = CANDIDATES) -> tuple[list[dict], list[dict], dict]:
    usable, skipped = [], Counter()
    seen_ids = set()
    for row in rows:
        cid = str(row.get("_id") or row.get("id") or "").strip()
        if not cid or cid in seen_ids:
            skipped["missing_or_duplicate_id"] += 1
            continue
        seen_ids.add(cid)
        try:
            options = bridge_options(row)
            paragraphs = context_paragraphs(row.get("context"))
        except (ValueError, TypeError):
            skipped["bad_schema"] += 1
            continue
        if not options or len(paragraphs) < 2:
            skipped["no_valid_two_edge_branch"] += 1
            continue
        usable.append((cid, row, paragraphs, options))
    usable.sort(key=lambda item: item[0])
    random.Random(SEED).shuffle(usable)
    sources, evaluation = [], []
    seen_probes = set()
    seen_original_questions = set()
    for cid, row, paragraphs, options in usable:
        original_key = (canonical(row["question"]), canonical(row["answer"]))
        if original_key in seen_original_questions:
            skipped["duplicate_original_question"] += 1
            continue
        branch = None
        key = None
        for candidate in options:
            candidate_key = (canonical(candidate["single_question"]),
                             canonical(candidate["bridge"]),
                             canonical(candidate["twohop_question"]),
                             canonical(candidate["target"]))
            if candidate_key not in seen_probes:
                branch, key = candidate, candidate_key
                break
        if branch is None:
            skipped["duplicate_future_probe"] += 1
            continue
        seen_probes.add(key)
        seen_original_questions.add(original_key)
        sources.append({"id": cid, "question": str(row["question"]).strip(),
                        "paragraphs": paragraphs})
        evaluation.append({"id": cid, "original_answer": str(row["answer"]).strip(),
                           "question_type": "bridge_comparison",
                           "branch": branch,
                           "facts": [
                               {"fact_id": f"{cid}__single", "kind": "single",
                                "question": branch["single_question"],
                                "answer": branch["bridge"],
                                "answer_aliases": [branch["bridge"]]},
                               {"fact_id": f"{cid}__twohop", "kind": "twohop",
                                "question": branch["twohop_question"],
                                "answer": branch["target"],
                                "answer_aliases": answer_aliases(
                                    branch["target"], branch["second_relation"]),
                                },
                           ]})
        if len(sources) == limit:
            break
    return sources, evaluation, {
        "all_schema_valid_bridge_candidates": len(usable),
        "frozen": len(sources), "skipped": dict(skipped),
        "question_types": dict(Counter(canonical(x[1].get("type", "")) for x in usable)),
    }
