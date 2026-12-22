from __future__ import annotations

import random
import re
import string
from collections import Counter


SEED = 20261008
FIRST_BATCH = 120
FULL_BATCH = 240
PER_HOP = 120
MIN_REASONING_TOKENS = 256
MIN_COVERED_CASES = 60
MIN_TEXT_LIFT = 0.10


def normalize_answer(value: str) -> str:
    text = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


def answer_scores(prediction: str, answers: list[str]) -> tuple[float, float]:
    p = normalize_answer(prediction).split()
    best_em, best_f1 = 0.0, 0.0
    for answer in answers:
        g = normalize_answer(answer).split()
        em = float(bool(p) and p == g)
        common = sum((Counter(p) & Counter(g)).values())
        f1 = 2 * common / (len(p) + len(g)) if common else 0.0
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return best_em, best_f1


def contains_answer(text: str, answer: str) -> bool:
    target = normalize_answer(answer)
    if len(target) < 3:
        return False
    haystack = " " + normalize_answer(text) + " "
    return " " + target + " " in haystack


def resolve_subquestion(steps: list[dict], index: int) -> str:
    question = str(steps[index]["question"]).strip()

    def replace(match: re.Match[str]) -> str:
        prior = int(match.group(1)) - 1
        if not 0 <= prior < index:
            raise ValueError(f"Bad forward reference {match.group(0)} in step {index + 1}")
        answer = str(steps[prior]["answer"]).strip().rstrip(" .")
        if not answer:
            raise ValueError("Empty referenced answer")
        return answer

    return re.sub(r"#(\d+)", replace, question)


def future_facts(row: dict) -> list[dict]:
    steps = row["question_decomposition"]
    if len(steps) not in (3, 4):
        raise ValueError("Expected a 3- or 4-hop example")
    result = []
    for index in (0, 1):
        question = resolve_subquestion(steps, index)
        answer = str(steps[index]["answer"]).strip()
        if not question or not answer or "#" in question or not normalize_answer(answer):
            raise ValueError("Unusable intermediate fact")
        if normalize_answer(answer) == normalize_answer(row["answer"]):
            raise ValueError("Intermediate answer equals the original final answer")
        if contains_answer(question, answer):
            raise ValueError("Intermediate question contains its answer")
        result.append({"fact_id": f"{row['id']}__step{index + 1}", "step": index + 1,
                       "question": question, "answer": answer,
                       "question_style": "arrow" if ">>" in question else "natural"})
    return result


def freeze_rows(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    pools = {3: [], 4: []}
    skipped = Counter()
    ids = set()
    for row in rows:
        cid = str(row.get("id", ""))
        if cid in ids:
            raise ValueError(f"Duplicate dataset id: {cid}")
        ids.add(cid)
        hop = len(row.get("question_decomposition") or [])
        if not row.get("answerable") or hop not in pools:
            continue
        if not row.get("question") or not row.get("answer") or not row.get("paragraphs"):
            skipped["missing_source_fields"] += 1
            continue
        try:
            facts = future_facts(row)
        except (ValueError, KeyError, TypeError):
            skipped["bad_intermediate_facts"] += 1
            continue
        # Some decomposition items are telegraphic relations or bare noun phrases.
        # Freeze a question-like subset before model outputs can influence selection.
        question_start = re.compile(
            r"^(who|what|when|where|which|how|in which|to which|is|was|were|did|does|do)\b",
            re.IGNORECASE,
        )
        if any(fact["question_style"] != "natural" or
               not question_start.match(fact["question"].strip()) for fact in facts):
            skipped["telegraphic_or_fragment_question"] += 1
            continue
        pools[hop].append((row, facts))
    rng = random.Random(SEED)
    for hop in pools:
        pools[hop].sort(key=lambda pair: pair[0]["id"])
        rng.shuffle(pools[hop])
        if len(pools[hop]) < PER_HOP:
            raise ValueError(f"Only {len(pools[hop])} eligible {hop}-hop examples")
    ordered = []
    for rank in range(PER_HOP):
        for hop in (3, 4):
            ordered.append((hop, *pools[hop][rank]))
    sources, evaluation = [], []
    for position, (hop, row, facts) in enumerate(ordered):
        sources.append({"id": row["id"], "hop": hop, "question": row["question"],
                        "paragraphs": [{"idx": p["idx"], "title": p["title"],
                                        "paragraph_text": p["paragraph_text"]}
                                       for p in row["paragraphs"]]})
        evaluation.append({"id": row["id"], "hop": hop, "position": position,
                           "original_answer": row["answer"],
                           "original_answer_aliases": row.get("answer_aliases") or [],
                           "facts": facts})
    return sources, evaluation, {"available": {str(k): len(v) for k, v in pools.items()},
                                  "skipped": dict(skipped), "frozen": len(sources)}


def parse_source_completion(decoded: str) -> tuple[str, str] | None:
    text = decoded.strip()
    if text.startswith("<think>"):
        text = text[len("<think>"):]
    if "</think>" not in text or "<answer>" not in text or "</answer>" not in text:
        return None
    reasoning, tail = text.split("</think>", 1)
    answer = tail.split("<answer>", 1)[1].split("</answer>", 1)[0].strip()
    reasoning = reasoning.strip()
    if not reasoning or not answer:
        return None
    return reasoning, answer


def source_eligibility(source: dict, evaluation: dict) -> dict:
    if source.get("status") != "ok":
        return {"eligible": False, "reason": source.get("status", "missing")}
    if not source.get("complete"):
        return {"eligible": False, "reason": "incomplete_completion"}
    if source.get("reasoning_tokens", 0) < MIN_REASONING_TOKENS:
        return {"eligible": False, "reason": "short_cot"}
    answers = [evaluation["original_answer"], *evaluation["original_answer_aliases"]]
    if answer_scores(source.get("answer", ""), answers)[0] == 0:
        return {"eligible": False, "reason": "wrong_original_answer"}
    coverage = [contains_answer(source["reasoning"], fact["answer"])
                for fact in evaluation["facts"]]
    if not all(coverage):
        return {"eligible": False, "reason": "intermediate_not_in_cot", "coverage": coverage}
    return {"eligible": True, "reason": "ok", "coverage": coverage}
