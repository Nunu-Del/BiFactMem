"""Local-only scan of official HotpotQA train for explicit paired attributes."""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.posthoc_cot_compression.hotpot_comparison_transfer.selection import support_pair
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT


DATA = PROJECT_ROOT / "evaluation/data/hotpotqa"
FAMILY_PATTERNS = (
    re.compile(r"\bfamily\s*\(?([A-Z][a-z]+(?:aceae|idae))\)?\b"),
    re.compile(r"\b([A-Z][a-z]+(?:aceae|idae))\s+family\b"),
)
GAME_TYPE = re.compile(r"\b(board|card|video) game\b", re.I)
NATIONALITIES = (
    "American British Canadian Australian English Scottish Irish Welsh French German "
    "Italian Spanish Swedish Norwegian Danish Finnish Dutch Belgian Swiss Polish "
    "Russian Ukrainian Japanese Chinese Indian Pakistani Brazilian Mexican Korean "
    "Greek Turkish Israeli Armenian Iranian South-African New-Zealand"
).split()
NATIONALITY = re.compile(r"\b(" + "|".join(NATIONALITIES) + r")\b", re.I)
CITY = re.compile(
    r"\b(?:located|based|situated)\s+(?:in|at)\s+"
    r"(?:the city of\s+)?([A-Z][A-Za-z .'-]{2,40}),\s+[A-Z]"
)
OCCUPATIONS = (
    "film director", "musician", "singer", "actor", "actress", "writer",
    "novelist", "politician", "scientist", "artist", "comedian", "producer",
)
OCCUPATION = re.compile(r"\b(" + "|".join(OCCUPATIONS) + r")\b", re.I)


def family_values(text: str) -> set[str]:
    return {match.group(1) for pattern in FAMILY_PATTERNS
            for match in pattern.finditer(text)}


def game_values(text: str) -> set[str]:
    return {match.group(1).lower() + " game" for match in GAME_TYPE.finditer(text)}


def nationality_values(text: str) -> set[str]:
    all_values = {m.group(1).capitalize() for m in NATIONALITY.finditer(text)}
    if len(all_values) != 1:
        return set()
    value = next(iter(all_values))
    if not re.search(r"\b(?:is|was)\s+an?\s+" + re.escape(value) + r"\b", text, re.I):
        return set()
    return {value}


def city_values(text: str) -> set[str]:
    return {m.group(1).strip() for m in CITY.finditer(text)}


def profession_values(text: str) -> set[str]:
    values = {m.group(1).lower() for m in OCCUPATION.finditer(text)}
    if len(values) != 1:
        return set()
    value = next(iter(values))
    if not re.search(r"\b(?:is|was)\s+an?\s+(?:[\w-]+\s+){0,3}" +
                     re.escape(value) + r"\b", text, re.I):
        return set()
    return {value}


def candidate(row: dict):
    if row.get("type") != "comparison":
        return None
    question = row["question"]
    lower = question.lower()
    if "family" in lower or "families" in lower:
        relation, extractor = "botanical_family", family_values
    elif "game" in lower and ("type" in lower or "kind" in lower):
        relation, extractor = "game_type", game_values
    elif "nationality" in lower or "same country" in lower:
        relation, extractor = "nationality", nationality_values
    elif "same city" in lower or "which city" in lower or "what city" in lower:
        relation, extractor = "city", city_values
    elif "profession" in lower or "occupation" in lower:
        relation, extractor = "profession", profession_values
    else:
        return None
    pair = support_pair(row)
    if not pair:
        return None
    values = [extractor(text) for _, text in pair]
    if any(len(v) != 1 for v in values):
        return None
    facts = []
    for number, ((title, sentence), options) in enumerate(zip(pair, values), 1):
        answer = next(iter(options))
        if re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", question, re.I):
            return None
        future = {
            "botanical_family": f"Which botanical family does {title} belong to?",
            "game_type": f"What type of game is {title}?",
            "nationality": f"What nationality is {title}?",
            "city": f"In which city is {title} located?",
            "profession": f"What profession does {title} have?",
        }[relation]
        if re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", future, re.I):
            return None
        facts.append({"fact_id": f"{row['id']}__branch{number}",
                      "question": future, "answer": answer,
                      "answer_aliases": [answer], "relation": relation,
                      "subject": title, "support_sentence": sentence})
    return relation, facts


def iter_rows(paths):
    # A local PyArrow 20 installation is needed on this Windows workstation:
    # PyArrow 19 has a known Parquet repetition-level histogram read bug.
    import pyarrow.parquet as pq
    for path in paths:
        parquet = pq.ParquetFile(path)
        for group in range(parquet.metadata.num_row_groups):
            yield from parquet.read_row_group(group).to_pylist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pyarrow_path", type=Path)
    args = parser.parse_args()
    if args.pyarrow_path:
        sys.path.insert(0, str(args.pyarrow_path.resolve()))
    paths = sorted(args.data_dir.glob("train-*.parquet"))
    if len(paths) != 2:
        raise ValueError("Expected both official HotpotQA train Parquet shards")
    counters = collections.Counter()
    selected = []
    for row in iter_rows(paths):
        counters["all"] += 1
        if row.get("type") != "comparison":
            continue
        counters["comparison"] += 1
        found = candidate(row)
        if not found:
            continue
        relation, facts = found
        counters[f"candidate_{relation}"] += 1
        counters[f"different_values_{relation}"] += facts[0]["answer"] != facts[1]["answer"]
        selected.append({"id": row["id"], "question": row["question"],
                         "original_answer": row["answer"],
                         "relation": relation, "facts": facts})
    result = {"counts": dict(counters), "candidates": selected}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
