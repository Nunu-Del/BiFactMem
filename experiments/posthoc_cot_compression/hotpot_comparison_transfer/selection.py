from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT, load_json
from experiments.posthoc_cot_compression.musique_preflight.protocol import contains_answer
from experiments.posthoc_cot_compression.wiki2_transfer.protocol import canonical


DATA = PROJECT_ROOT / "evaluation/data/hotpotqa/hotpot_dev_distractor_v1.json"
SEED = "hotpot_comparison_age_death_transfer_20261014_v1"
YEAR = re.compile(r"(?<!\d)(?:1\d{3}|20\d{2})(?!\d)")
RANGE = re.compile(r"\(([^()]*)\)")
BORN = re.compile(r"\bborn\b", re.I)
DIED = re.compile(r"\b(?:died|death)\b", re.I)


def kind(question: str) -> str | None:
    lower = question.lower()
    if re.search(r"\b(?:died|death)\b", lower):
        return "death"
    if re.search(r"\b(?:born|older|younger)\b", lower):
        return "birth"
    return None


def anchored_year(text: str, relation: str) -> str | None:
    cue = BORN if relation == "birth" else DIED
    for match in cue.finditer(text):
        close = text[match.end():match.end() + 36]
        year = YEAR.search(close)
        if year and not re.search(r"[.;!?]", close[:year.start()]):
            return year.group()
    # Biographical lead: (25 January 1882 – 28 March 1941).
    for parenthetical in RANGE.finditer(text[:260]):
        body = parenthetical.group(1)
        if not re.search(r"\d{4}\s*[\u2013\u2014-]\s*(?:\d|[A-Z])", body):
            continue
        years = YEAR.findall(body)
        if len(years) == 2:
            return years[0] if relation == "birth" else years[1]
    return None


def support_pair(row: dict):
    titles = row["supporting_facts"]["title"]
    indices = row["supporting_facts"]["sent_id"]
    unique = list(dict.fromkeys(titles))
    if len(unique) != 2 or len(titles) != len(indices):
        return None
    context = dict(zip(row["context"]["title"], row["context"]["sentences"]))
    pair = []
    for title in unique:
        if title not in context:
            return None
        selected = [context[title][i].strip() for t, i in zip(titles, indices)
                    if t == title and 0 <= i < len(context[title])]
        if not selected:
            return None
        pair.append((title, " ".join(selected)))
    return pair


def candidates(data_path: Path = DATA):
    dataset = load_json(data_path)
    counts = Counter()
    selected = []
    for row in dataset:
        if row.get("type") != "comparison":
            continue
        counts["comparison"] += 1
        relation = kind(row["question"])
        if relation is None:
            continue
        counts[f"{relation}_question"] += 1
        pair = support_pair(row)
        if pair is None:
            counts["missing_two_supported_titles"] += 1
            continue
        facts = []
        for number, (title, sentence) in enumerate(pair, 1):
            year = anchored_year(sentence, relation)
            if not year:
                break
            question = (f"In what year was {title} born?" if relation == "birth"
                        else f"In what year did {title} die?")
            if contains_answer(question, year):
                break
            facts.append({"fact_id": f"{row['id']}__branch{number}",
                          "question": question, "answer": year,
                          "answer_aliases": [year], "relation": relation,
                          "subject": title, "support_sentence": sentence})
        if len(facts) != 2 or facts[0]["answer"] == facts[1]["answer"]:
            counts["unusable_year_pair"] += 1
            continue
        selected.append((row, relation, facts))
        counts[f"{relation}_candidate"] += 1
    selected.sort(key=lambda triple: hashlib.sha256(
        f"{SEED}:{triple[0]['id']}".encode("utf-8")).hexdigest())
    return selected, dict(counts)


def build(limit: int, data_path: Path = DATA):
    if limit < 1:
        raise ValueError("Positive source count required")
    pool, counts = candidates(data_path)
    if len(pool) < limit:
        raise ValueError(f"Only {len(pool)} strict supported date pairs available")
    selected = []
    seen = set()
    for row, relation, facts in pool:
        keys = [(canonical(f["subject"]), relation, f["answer"]) for f in facts]
        if any(key in seen for key in keys):
            continue
        selected.append((row, relation, facts))
        seen.update(keys)
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError("Insufficient unique HotpotQA support facts")
    sources, evaluation = [], []
    for position, (row, relation, facts) in enumerate(selected):
        paragraphs = [{"idx": i, "title": title,
                       "paragraph_text": " ".join(sentences)}
                      for i, (title, sentences) in enumerate(zip(
                          row["context"]["title"], row["context"]["sentences"]))]
        sources.append({"id": row["id"], "question": row["question"],
                        "paragraphs": paragraphs, "relation_stratum": relation})
        evaluation.append({"id": row["id"], "position": position,
                           "original_answer": row["answer"],
                           "original_answer_aliases": [],
                           "relation_stratum": relation, "facts": facts})
    audit = {"seed": SEED, "dataset_rows": 7405, "strict_pool": len(pool),
             "selected": len(sources), "pool_counts": counts,
             "selected_by_relation": dict(Counter(x["relation_stratum"] for x in sources)),
             "selected_support_facts": len(seen),
             "future_labels_derived_from_support_sentences_not_model_source": True}
    return sources, evaluation, audit
