from __future__ import annotations

import argparse
import gc
import os
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.posthoc_cot_compression.io_utils import (
    PROJECT_ROOT, RunLock, atomic_json, digest, file_digest, freeze_json, load_json,
)
from experiments.posthoc_cot_compression.model_io import (
    load_model, load_processor, model_files_identity,
)
from experiments.posthoc_cot_compression.musique_preflight.protocol import (
    answer_scores, contains_answer, normalize_answer,
)
from experiments.posthoc_cot_compression.musique_preflight.run_preflight import (
    generate_text, paired_interval,
)
from experiments.posthoc_cot_compression.musique_prompt_repair.run_prompt_repair import (
    build_prompt, parse_short_answer,
)
from experiments.posthoc_cot_compression.musique_visual_memory.selection import (
    _content_words, _redundancy, split_steps, step_score,
)


HERE = Path(__file__).resolve().parent
VERSION = "musique_247_token_text_baselines_v1"
BUDGET = 247
PLACEHOLDER_QUESTION = "What is the requested fact?"
CONDITIONS = ("head_b247", "tail_b247", "salience_b247")


def absolute(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="MuSiQue text baselines at 247 incremental memory tokens")
    p.add_argument("stage", choices=("prepare", "materialize", "score", "report"))
    p.add_argument("--source_dir", default="outputs/posthoc_cot_compression/musique_preflight_v1")
    p.add_argument("--prompt_dir", default="outputs/posthoc_cot_compression/musique_prompt_repair_v1")
    p.add_argument("--visual_dir", default="outputs/posthoc_cot_compression/musique_visual_memory_v1")
    p.add_argument("--output_dir", default="outputs/posthoc_cot_compression/musique_text_budget_v1")
    p.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    p.add_argument("--max_input_tokens", type=int, default=8192)
    p.add_argument("--max_answer_tokens", type=int, default=64)
    p.add_argument("--max_runtime_hours", type=float, default=2.0)
    p.add_argument("--retry_errors", action="store_true")
    args = p.parse_args(argv)
    if min(args.max_input_tokens, args.max_answer_tokens) <= 0 or args.max_runtime_hours <= 0:
        p.error("Invalid token or runtime limit")
    if len({absolute(args.source_dir), absolute(args.prompt_dir), absolute(args.visual_dir),
            absolute(args.output_dir)}) != 4:
        p.error("Input and output directories must differ")
    return args


def code_hash() -> str:
    paths = [*HERE.glob("*.py"),
             PROJECT_ROOT / "experiments/posthoc_cot_compression/musique_prompt_repair/run_prompt_repair.py",
             PROJECT_ROOT / "experiments/posthoc_cot_compression/musique_visual_memory/selection.py"]
    return digest({str(p.relative_to(PROJECT_ROOT)): file_digest(p) for p in paths})


def prepare(source_dir: Path, prompt_dir: Path, visual_dir: Path, output: Path) -> None:
    prompt_report = load_json(prompt_dir / "final_report.json")
    visual_report = load_json(visual_dir / "final_report.json")
    visual_manifest = load_json(visual_dir / "manifest.json")
    if not prompt_report["all_scored"] or not visual_report["all_scored"]:
        raise RuntimeError("Require completed text and image development runs")
    if visual_report["visual_budget_plan"]["256"]["visual_tokens"] != BUDGET:
        raise ValueError("Visual target no longer corresponds to 247 measured tokens")
    if len(visual_manifest["cases"]) != 54 or len(visual_manifest["facts"]) != 108:
        raise ValueError("Frozen development cohort changed")
    for case in visual_manifest["cases"]:
        path = source_dir / "sources" / case["id"] / "source.json"
        if file_digest(path) != case["source_sha256"]:
            raise RuntimeError(f"Source CoT changed: {case['id']}")
    config = {"version": VERSION, "incremental_memory_token_cap": BUDGET,
              "placeholder_question": PLACEHOLDER_QUESTION, "conditions": list(CONDITIONS),
              "model_identity": load_json(source_dir / "model_identity.json"),
              "source_inputs_sha256": file_digest(source_dir / "source_inputs.json"),
              "prompt_report_sha256": file_digest(prompt_dir / "final_report.json"),
              "visual_report_sha256": file_digest(visual_dir / "final_report.json"),
              "visual_manifest_sha256": file_digest(visual_dir / "manifest.json"),
              "code_hash": code_hash(),
              "scope": "Strong text baselines on seen development cases; excerpt construction never reads future questions or answers."}
    freeze_json(output / "run_config.json", config)
    freeze_json(output / "case_manifest.json", {"cases": visual_manifest["cases"],
                                                  "facts": visual_manifest["facts"]})
    print(f"Frozen {len(visual_manifest['cases'])} cases and 108 facts at {BUDGET} text memory tokens")


def frozen(source_dir: Path, prompt_dir: Path, visual_dir: Path,
           output: Path) -> tuple[dict, dict]:
    config = load_json(output / "run_config.json")
    manifest = load_json(output / "case_manifest.json")
    if config["version"] != VERSION or config["code_hash"] != code_hash():
        raise RuntimeError("Text-budget code changed after freezing")
    for path, expected in (
        (source_dir / "source_inputs.json", config["source_inputs_sha256"]),
        (prompt_dir / "final_report.json", config["prompt_report_sha256"]),
        (visual_dir / "final_report.json", config["visual_report_sha256"]),
        (visual_dir / "manifest.json", config["visual_manifest_sha256"]),
    ):
        if file_digest(path) != expected:
            raise RuntimeError(f"Input changed: {path}")
    if manifest["cases"] != load_json(visual_dir / "manifest.json")["cases"]:
        raise RuntimeError("Case IDs or source hashes changed")
    return config, manifest


def prompt_tokens(processor, prompt: str) -> int:
    return int(processor(text=[prompt], return_tensors="pt")["input_ids"].shape[-1])


def incremental_tokens(processor, old_question: str, reasoning: str,
                       old_answer: str) -> int:
    full = build_prompt(processor, new_question=PLACEHOLDER_QUESTION,
                        old_question=old_question, reasoning=reasoning,
                        old_answer=old_answer, condition="full_question_last")
    none = build_prompt(processor, new_question=PLACEHOLDER_QUESTION,
                        old_question=old_question, reasoning=reasoning,
                        old_answer=old_answer, condition="no_memory")
    return prompt_tokens(processor, full) - prompt_tokens(processor, none)


def longest_word_slice(processor, old_question: str, reasoning: str,
                       old_answer: str, *, from_tail: bool) -> str:
    words = re.findall(r"\S+", reasoning)
    lower, upper, best = 0, len(words), 0
    while lower <= upper:
        count = (lower + upper) // 2
        text = " ".join(words[-count:] if from_tail and count else
                        words[:count] if not from_tail else [])
        if incremental_tokens(processor, old_question, text, old_answer) <= BUDGET:
            best = count
            lower = count + 1
        else:
            upper = count - 1
    return " ".join(words[-best:] if from_tail and best else
                    words[:best] if not from_tail else [])


def salience_excerpt(processor, old_question: str, reasoning: str,
                     old_answer: str) -> str:
    steps = split_steps(reasoning)
    base = [step_score(step, " ".join(steps[i + 1:])) for i, step in enumerate(steps)]
    words = [_content_words(step) for step in steps]
    chosen = []
    remaining = set(range(len(steps)))
    while remaining:
        ordered = sorted(remaining, key=lambda i: (
            -(base[i] - 4.0 * max((_redundancy(words[i], words[j]) for j in chosen), default=0.0)),
            i,
        ))
        added = False
        for index in ordered:
            candidate = sorted(chosen + [index])
            text = "\n".join(steps[i] for i in candidate)
            if incremental_tokens(processor, old_question, text, old_answer) <= BUDGET:
                chosen = candidate
                remaining.remove(index)
                added = True
                break
            remaining.remove(index)
        if not added:
            break
    return "\n".join(steps[i] for i in chosen)


def materialize(args, source_dir: Path, output: Path, config: dict, manifest: dict) -> None:
    model_path = absolute(args.model_path)
    if model_files_identity(model_path) != config["model_identity"]:
        raise RuntimeError("Use exactly the prior VTC-R1-Glyph model")
    processor = load_processor(model_path)
    old_inputs = {x["id"]: x for x in load_json(source_dir / "source_inputs.json")}
    facts = {}
    for fact in manifest["facts"]:
        facts.setdefault(fact["case_id"], []).append(fact)
    for case in manifest["cases"]:
        path = output / "cases" / case["id"] / "memory.json"
        if path.is_file():
            continue
        source_path = source_dir / "sources" / case["id"] / "source.json"
        if file_digest(source_path) != case["source_sha256"]:
            raise RuntimeError(f"Source changed: {source_path}")
        source = load_json(source_path)
        old_question, old_answer = old_inputs[case["id"]]["question"], source["answer"]
        excerpts = {
            "head_b247": longest_word_slice(processor, old_question, source["reasoning"],
                                             old_answer, from_tail=False),
            "tail_b247": longest_word_slice(processor, old_question, source["reasoning"],
                                             old_answer, from_tail=True),
            "salience_b247": salience_excerpt(processor, old_question, source["reasoning"],
                                               old_answer),
        }
        counts = {name: incremental_tokens(processor, old_question, text, old_answer)
                  for name, text in excerpts.items()}
        if max(counts.values()) > BUDGET:
            raise AssertionError(f"Text memory budget exceeded for {case['id']}")
        coverage = {name: sum(contains_answer(text, fact["answer"])
                              for fact in facts[case["id"]])
                    for name, text in excerpts.items()}
        freeze_json(path, {"id": case["id"], "source_sha256": case["source_sha256"],
                           "old_question": old_question, "old_answer": old_answer,
                           "excerpts": excerpts, "incremental_tokens": counts,
                           "fact_string_coverage_for_audit_only": coverage})
        print(f"materialize {case['id']} tokens={counts}", flush=True)


def score(args, output: Path, config: dict, manifest: dict) -> None:
    model_path = absolute(args.model_path)
    if model_files_identity(model_path) != config["model_identity"]:
        raise RuntimeError("Use exactly the prior VTC-R1-Glyph model")
    for case in manifest["cases"]:
        if not (output / "cases" / case["id"] / "memory.json").is_file():
            raise RuntimeError("Materialize all text memories before scoring")
    processor = load_processor(model_path)
    model = load_model(model_path)
    cases = {case["id"]: case for case in manifest["cases"]}
    deadline = time.monotonic() + args.max_runtime_hours * 3600
    for fact in manifest["facts"]:
        case = cases[fact["case_id"]]
        memory = load_json(output / "cases" / case["id"] / "memory.json")
        if memory["source_sha256"] != case["source_sha256"]:
            raise RuntimeError(f"Frozen memory belongs to another CoT: {case['id']}")
        no_prompt = build_prompt(
            processor, new_question=fact["question"], old_question=memory["old_question"],
            reasoning="", old_answer=memory["old_answer"], condition="no_memory",
        )
        no_tokens = prompt_tokens(processor, no_prompt)
        for condition in CONDITIONS:
            result_path = output / "facts" / fact["fact_id"] / f"{condition}.json"
            if result_path.is_file() and not (args.retry_errors and load_json(result_path)["status"] == "error"):
                continue
            if time.monotonic() >= deadline:
                print("Runtime allowance reached between facts; rerun to resume.")
                return
            try:
                excerpt = memory["excerpts"][condition]
                prompt = build_prompt(
                    processor, new_question=fact["question"],
                    old_question=memory["old_question"], reasoning=excerpt,
                    old_answer=memory["old_answer"], condition="full_question_last",
                )
                actual_increment = prompt_tokens(processor, prompt) - no_tokens
                if actual_increment > BUDGET:
                    raise ValueError(f"Real incremental memory uses {actual_increment} > {BUDGET} tokens")
                if actual_increment != memory["incremental_tokens"][condition]:
                    raise ValueError("Future-question tokenization changed the frozen memory cost")
                inference = generate_text(model, processor, prompt,
                                          max_input=args.max_input_tokens,
                                          max_new=args.max_answer_tokens)
                prediction, closed = parse_short_answer(inference["decoded"])
                em, f1 = answer_scores(prediction, [fact["answer"]])
                row = {"status": "ok", "case_id": case["id"], "fact_id": fact["fact_id"],
                       "condition": condition, "prediction": prediction,
                       "closed_answer_tag": closed, "em": em, "f1": f1,
                       "incremental_memory_tokens": actual_increment,
                       "memory_text_sha256": digest(excerpt),
                       "copies_past_final_answer": bool(prediction and
                          normalize_answer(prediction) == normalize_answer(memory["old_answer"])),
                       "source_sha256": case["source_sha256"], **inference}
            except Exception as exc:
                row = {"status": "error", "case_id": case["id"], "fact_id": fact["fact_id"],
                       "condition": condition, "source_sha256": case["source_sha256"],
                       "error": repr(exc), "traceback": traceback.format_exc()}
            atomic_json(row, result_path)
            print(f"text-budget {fact['fact_id']} {condition}: {row['status']} EM={row.get('em')}",
                  flush=True)
            if row["status"] == "error":
                raise RuntimeError(f"Text budget scoring failed; inspect {result_path}")
            gc.collect()
    write_report(args.visual_dir, output, manifest)


def write_report(visual_dir_arg: str, output: Path, manifest: dict) -> dict:
    visual_dir = absolute(visual_dir_arg)
    rows, missing = {}, []
    for fact in manifest["facts"]:
        for condition in CONDITIONS:
            path = output / "facts" / fact["fact_id"] / f"{condition}.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            row = load_json(path)
            if row["status"] != "ok" or row["fact_id"] != fact["fact_id"]:
                missing.append(str(path))
                continue
            rows[(fact["fact_id"], condition)] = row
    all_done = not missing and len(rows) == len(manifest["facts"]) * len(CONDITIONS)
    variants = {}
    for condition in CONDITIONS:
        items = [rows[(fact["fact_id"], condition)] for fact in manifest["facts"]
                 if (fact["fact_id"], condition) in rows]
        variants[condition] = {"planned": len(manifest["facts"]), "scored": len(items),
                               "em": sum(x["em"] for x in items) / len(items) if items else None,
                               "f1": sum(x["f1"] for x in items) / len(items) if items else None,
                               "closed_answer_tags": sum(x["closed_answer_tag"] for x in items),
                               "empty_predictions": sum(not x["prediction"] for x in items),
                               "mean_incremental_memory_tokens":
                                   statistics.mean(x["incremental_memory_tokens"] for x in items)
                                   if items else None,
                               "max_incremental_memory_tokens":
                                   max((x["incremental_memory_tokens"] for x in items), default=None),
                               "mean_total_prompt_tokens": statistics.mean(x["prompt_tokens"] for x in items)
                                   if items else None}
    paired = {}
    if all_done:
        for condition in CONDITIONS:
            pairs, win, loss = [], 0, 0
            for case in manifest["cases"]:
                facts = [f for f in manifest["facts"] if f["case_id"] == case["id"]]
                left, right = [], []
                for fact in facts:
                    a = rows[(fact["fact_id"], condition)]["em"]
                    b = load_json(visual_dir / "facts" / fact["fact_id"] / "uniform_b256.json")["em"]
                    left.append(a)
                    right.append(b)
                    win += a > b
                    loss += a < b
                pairs.append((sum(left) / 2, sum(right) / 2))
            paired[f"{condition}_minus_uniform_image_b256"] = {
                "em_difference": sum(a - b for a, b in pairs) / len(pairs),
                "wins": win, "losses": loss, "ties": len(manifest["facts"]) - win - loss,
                "case_cluster_bootstrap_95": paired_interval(pairs),
            }
    coverage = {condition: 0 for condition in CONDITIONS}
    memory_count = 0
    for case in manifest["cases"]:
        path = output / "cases" / case["id"] / "memory.json"
        if path.is_file():
            memory = load_json(path)
            memory_count += 1
            for condition in CONDITIONS:
                coverage[condition] += memory["fact_string_coverage_for_audit_only"][condition]
    visual = load_json(visual_dir / "final_report.json")
    report = {"version": VERSION, "all_scored": all_done,
              "planned_units": len(manifest["facts"]) * len(CONDITIONS),
              "finished_units": len(rows), "missing_or_error": missing,
              "materialized_cases": memory_count, "fact_string_coverage": coverage,
              "budget": BUDGET, "variants": variants, "paired": paired,
              "visual_uniform_b256_reference": visual["variants"]["uniform_b256"],
              "scope": "Seen development traces. Same incremental memory token cap as the 247-token image; extraction is query-agnostic but source facts were preselected by answer presence."}
    atomic_json(report, output / "final_report.json")
    print(f"Text budget: {len(rows)}/{len(manifest['facts']) * len(CONDITIONS)} scored; "
          f"all_done={all_done}")
    return report


def main(argv=None) -> None:
    args = parse_args(argv)
    source_dir, prompt_dir, visual_dir, output = (
        absolute(args.source_dir), absolute(args.prompt_dir),
        absolute(args.visual_dir), absolute(args.output_dir),
    )
    with RunLock(output):
        if args.stage == "prepare":
            prepare(source_dir, prompt_dir, visual_dir, output)
            return
        config, manifest = frozen(source_dir, prompt_dir, visual_dir, output)
        if args.stage == "materialize":
            materialize(args, source_dir, output, config, manifest)
        elif args.stage == "score":
            score(args, output, config, manifest)
        else:
            write_report(args.visual_dir, output, manifest)


if __name__ == "__main__":
    main()
