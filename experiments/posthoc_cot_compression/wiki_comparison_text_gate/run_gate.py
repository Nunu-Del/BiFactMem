from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.posthoc_cot_compression.io_utils import (
    PROJECT_ROOT, RunLock, atomic_json, digest, file_digest, freeze_json, load_json,
)
from experiments.posthoc_cot_compression.model_io import (
    load_model, load_processor, model_files_identity,
)
from experiments.posthoc_cot_compression.musique_preflight.protocol import answer_scores
from experiments.posthoc_cot_compression.musique_preflight.run_preflight import generate_text
from experiments.posthoc_cot_compression.musique_prompt_repair.run_prompt_repair import parse_short_answer
from experiments.posthoc_cot_compression.segmentation_batch.execution import (
    input_identity, prompt_for, sealed_load, sealed_save,
)
from experiments.posthoc_cot_compression.short_answer_regrade.parser import parse_short_answer_v2
from experiments.posthoc_cot_compression.wiki_comparison_readiness import run_readiness as readiness
from experiments.posthoc_cot_compression.wiki_comparison_source import source_run


HERE = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT / "outputs/posthoc_cot_compression"
OUTPUT = ROOT / "wiki_comparison_text_gate_dev_v1"
READINESS = readiness.OUTPUT
SOURCE = source_run.OUTPUT
PARENT_CONFIG = ROOT / "segmentation_batch_v1/run_config.json"
VERSION = "unreviewed_wiki_comparison_no_memory_full_cot_gate_v1"
CONDITIONS = ("no_memory", "full_text")
MAX_INPUT = 8192
MAX_NEW = 64


def code_identity() -> dict[str, str]:
    deps = [PROJECT_ROOT / "experiments/posthoc_cot_compression" / name for name in (
        "wiki_comparison_readiness/run_readiness.py", "wiki_comparison_source/source_run.py",
        "segmentation_batch/execution.py", "musique_preflight/run_preflight.py",
        "musique_preflight/protocol.py", "musique_prompt_repair/run_prompt_repair.py",
        "short_answer_regrade/parser.py", "model_io.py", "io_utils.py")]
    paths = [p for p in HERE.glob("*.py") if not p.name.startswith("test_")] + deps
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p) for p in sorted(set(paths))}


def memory_path(output: Path, item: dict) -> Path:
    return output / "cases" / item["id"] / "memory.json"


def row_path(output: Path, job: dict) -> Path:
    return output / "facts" / job["fact"]["fact_id"] / f"{job['condition']}.json"


def prepare(output: Path):
    readiness_config, _, _ = readiness.frozen(READINESS)
    source_config, sources, evaluations = source_run.frozen(SOURCE)
    candidates = load_json(READINESS / "source_review_candidates.json")
    candidate_audit = READINESS / "source_readiness_audit.json"
    if (candidates["source_readiness_audit_sha256"] != file_digest(candidate_audit) or
            not candidates["not_semantically_reviewed"] or
            len(candidates["candidates"]) != 243):
        raise ValueError("Require complete unreviewed readiness cohort")
    if source_config["model_identity"] != readiness_config["model_identity"]:
        raise ValueError("Source and processor model identities differ")
    parent = load_json(PARENT_CONFIG)
    if parent["model_identity"] != source_config["model_identity"]:
        raise ValueError("Frozen reader model differs")
    by_id = {row["id"]: row for row in candidates["candidates"]}
    eval_by_id = {row["id"]: row for row in evaluations}
    items = []
    for source_item in sources:
        cid = source_item["id"]
        if cid not in by_id:
            continue
        candidate = by_id[cid]
        source_path = PROJECT_ROOT / candidate["source_path"]
        if file_digest(source_path) != candidate["source_sha256"]:
            raise ValueError("Candidate source changed")
        parsed = readiness.parse_source_v2(load_json(source_path)["decoded"])
        if (parsed is None or digest(parsed[0]) != candidate["source_reasoning_sha256"] or
                digest(parsed[1]) != candidate["source_answer_sha256"]):
            raise ValueError("Candidate source parser identity differs")
        items.append({"id": cid, "relation_stratum": source_item["relation_stratum"],
                      "source_path": candidate["source_path"],
                      "source_sha256": candidate["source_sha256"],
                      "source_reasoning_sha256": candidate["source_reasoning_sha256"],
                      "source_answer_sha256": candidate["source_answer_sha256"],
                      "old_question": source_item["question"],
                      "old_answer": parsed[1],
                      "real_reasoning_tokens": candidate["real_reasoning_tokens"],
                      "full_memory_incremental_tokens_placeholder": candidate[
                          "full_memory_incremental_tokens_placeholder"],
                      "facts": eval_by_id[cid]["facts"]})
    if len(items) != 243 or sum(len(x["facts"]) for x in items) != 486:
        raise ValueError("Candidate source/fact cohort changed")
    freeze_json(output / "manifest.json", {
        "items": items, "source_candidates": 300,
        "scope": "Unreviewed lexical source subset, gate on no-memory/full-CoT only; "
                 "not a compressed-method evaluation."})
    inputs = [READINESS / name for name in (
        "run_config.json", "source_readiness_audit.json", "source_review_candidates.json")]
    inputs += [SOURCE / name for name in (
        "run_config.json", "source_inputs.json", "evaluation_manifest.json")]
    inputs += [PARENT_CONFIG]
    config = {"version": VERSION, "conditions": list(CONDITIONS),
              "primary_parser": "short_answer_regrade.parser.parse_short_answer_v2",
              "old_parser_secondary": "musique_prompt_repair.parse_short_answer",
              "max_input_tokens": MAX_INPUT, "max_new_tokens": MAX_NEW,
              "reader_max_input_tokens": MAX_INPUT,
              "reader_max_answer_tokens": MAX_NEW,
              "model_identity": source_config["model_identity"],
              "code_identity": parent["code_identity"],
              "experiment_code_identity": code_identity(),
              "input_hashes": {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p)
                               for p in inputs},
              "manifest_sha256": file_digest(output / "manifest.json"),
              "reader_gate": {"minimum_full_text_em": 0.70,
                              "minimum_full_text_minus_no_memory": 0.20,
                              "minimum_each_relation_full_text_em": 0.55},
              "scope": "Source question and answer used only as prior-record memory. "
                       "Future fact labels used for scoring after the full memory is sealed. "
                       "No compression method is evaluated."}
    freeze_json(output / "run_config.json", config)
    print("Frozen full-text/no-memory gate: 243 sources, 486 future facts", flush=True)
    return config, load_json(output / "manifest.json")


def frozen(output: Path):
    config = load_json(output / "run_config.json")
    if (config["version"] != VERSION or config["experiment_code_identity"] != code_identity()
            or config["conditions"] != list(CONDITIONS)):
        raise ValueError("Reader-gate code or settings changed")
    if file_digest(output / "manifest.json") != config["manifest_sha256"]:
        raise ValueError("Reader-gate manifest changed")
    for relative, expected in config["input_hashes"].items():
        if file_digest(PROJECT_ROOT / relative) != expected:
            raise ValueError(f"Reader-gate input changed: {relative}")
    readiness.frozen(READINESS)
    source_run.frozen(SOURCE)
    if load_json(PARENT_CONFIG)["model_identity"] != config["model_identity"]:
        raise ValueError("Reader model identity changed")
    return config, load_json(output / "manifest.json")


def materialize(output: Path, config: dict, manifest: dict, processor):
    for item in manifest["items"]:
        path = memory_path(output, item)
        if path.exists():
            saved = sealed_load(path)
            if saved["config_sha256"] != digest(config) or saved["source_sha256"] != item["source_sha256"]:
                raise ValueError("Existing memory belongs to another run")
            continue
        source_path = PROJECT_ROOT / item["source_path"]
        if file_digest(source_path) != item["source_sha256"]:
            raise ValueError("Source changed during materialization")
        parsed = readiness.parse_source_v2(load_json(source_path)["decoded"])
        if parsed is None or digest(parsed[0]) != item["source_reasoning_sha256"] or digest(parsed[1]) != item["source_answer_sha256"]:
            raise ValueError("Source parser identity differs")
        sealed_save({"id": item["id"], "source_sha256": item["source_sha256"],
                     "config_sha256": digest(config), "full_text": parsed[0],
                     "full_text_sha256": digest(parsed[0])}, path)
    hashes = {memory_path(output, item).relative_to(output).as_posix():
              file_digest(memory_path(output, item)) for item in manifest["items"]}
    plan_path = output / "job_plan.json"
    if plan_path.exists():
        plan = sealed_load(plan_path)
        if plan["config_sha256"] != digest(config) or plan["memory_hashes"] != hashes:
            raise ValueError("Existing job plan differs")
        return plan
    jobs = []
    for item in manifest["items"]:
        memory = sealed_load(memory_path(output, item))
        for fact in item["facts"]:
            no_prompt = prompt_for(processor, item, fact["question"], "", True)
            _, no_tokens = input_identity(processor, no_prompt, config)
            for condition in CONDITIONS:
                text = "" if condition == "no_memory" else memory["full_text"]
                prompt = prompt_for(processor, item, fact["question"], text,
                                    condition == "no_memory")
                key, prompt_tokens = input_identity(processor, prompt, config)
                if prompt_tokens > config["max_input_tokens"]:
                    raise ValueError("Reader prompt exceeds frozen input limit")
                jobs.append({"key": key, "id": item["id"], "relation_stratum": item["relation_stratum"],
                             "fact": fact, "condition": condition,
                             "prompt": prompt, "prompt_tokens": prompt_tokens,
                             "incremental_memory_tokens": prompt_tokens - no_tokens,
                             "source_sha256": item["source_sha256"],
                             "memory_text_sha256": digest(text)})
    plan = {"config_sha256": digest(config), "memory_hashes": hashes, "jobs": jobs,
            "logical_rows": len(jobs), "unique_inputs": len({x["key"] for x in jobs}),
            "new_gpu_calls_upper_bound": len({x["key"] for x in jobs})}
    if len(jobs) != 243 * 2 * 2:
        raise ValueError("Reader gate task count changed")
    sealed_save(plan, plan_path)
    print(f"Reader gate: {plan['logical_rows']} jobs, {plan['unique_inputs']} unique inputs", flush=True)
    return plan


def _scored_row(job: dict, inference: dict) -> dict:
    if inference["prompt_tokens"] != job["prompt_tokens"]:
        raise ValueError("Response input length differs")
    aliases = job["fact"].get("answer_aliases") or [job["fact"]["answer"]]
    prediction, closed = parse_short_answer_v2(inference["decoded"])
    old_prediction, old_closed = parse_short_answer(inference["decoded"])
    em, f1 = answer_scores(prediction, aliases)
    old_em, old_f1 = answer_scores(old_prediction, aliases)
    return {"key": job["key"], "id": job["id"], "fact_id": job["fact"]["fact_id"],
            "relation_stratum": job["relation_stratum"], "condition": job["condition"],
            "source_sha256": job["source_sha256"], "memory_text_sha256": job["memory_text_sha256"],
            "prediction": prediction, "em": em, "f1": f1,
            "closed_answer_tag": closed,
            "old_parser_prediction_secondary": old_prediction,
            "old_parser_em_secondary": old_em, "old_parser_f1_secondary": old_f1,
            "old_parser_closed_secondary": old_closed,
            "incremental_memory_tokens": job["incremental_memory_tokens"],
            "prompt_tokens": job["prompt_tokens"]}


def score(output: Path, config: dict, plan: dict, processor, model_path: Path,
          *, deadline: float, max_new_calls: int, retry_errors: bool):
    grouped = defaultdict(list)
    for job in plan["jobs"]:
        grouped[job["key"]].append(job)
    model, calls = None, 0
    try:
        for key, jobs in grouped.items():
            response_path = output / "responses" / f"{key}.json"
            error_path = output / "errors" / f"{key}.json"
            if response_path.exists():
                response = sealed_load(response_path)
                if response["key"] != key or response["config_sha256"] != digest(config):
                    raise ValueError("Cached response identity differs")
            else:
                if error_path.exists() and not retry_errors:
                    continue
                if time.monotonic() >= deadline or (max_new_calls and calls >= max_new_calls):
                    break
                if model is None:
                    model = load_model(model_path)
                try:
                    calls += 1
                    inference = generate_text(model, processor, jobs[0]["prompt"],
                                              max_input=config["max_input_tokens"],
                                              max_new=config["max_new_tokens"])
                    response = {"key": key, "config_sha256": digest(config),
                                "origin": "fresh_generation", "inference": inference}
                    sealed_save(response, response_path)
                except Exception as exc:
                    atomic_json({"key": key, "error": repr(exc),
                                 "traceback": traceback.format_exc()}, error_path)
                    raise
            for job in jobs:
                row = _scored_row(job, response["inference"])
                destination = row_path(output, job)
                if destination.exists():
                    if sealed_load(destination) != row:
                        raise ValueError("Saved scored fact differs")
                else:
                    sealed_save(row, destination)
            if calls and calls % 50 == 0:
                print(f"Reader gate new calls {calls}/{plan['unique_inputs']}", flush=True)
    finally:
        if model is not None:
            del model


def report(output: Path, config: dict, manifest: dict, plan: dict):
    for relative, expected in plan["memory_hashes"].items():
        if file_digest(output / relative) != expected:
            raise ValueError("Memory changed after plan creation")
    rows = []
    for job in plan["jobs"]:
        path = row_path(output, job)
        if path.exists():
            row = sealed_load(path)
            if row["key"] != job["key"] or row["source_sha256"] != job["source_sha256"]:
                raise ValueError("Scored row identity differs")
            rows.append(row)
    summaries = {}
    relations = sorted({item["relation_stratum"] for item in manifest["items"]})
    for relation in ("overall", *relations):
        cases = [item for item in manifest["items"] if relation == "overall" or
                 item["relation_stratum"] == relation]
        fact_ids = {fact["fact_id"] for item in cases for fact in item["facts"]}
        variants = {}
        for condition in CONDITIONS:
            group = [row for row in rows if row["fact_id"] in fact_ids and row["condition"] == condition]
            variants[condition] = {"finished": len(group),
                                   "correct": sum(r["em"] for r in group),
                                   "mean_em": statistics.mean(r["em"] for r in group) if group else None,
                                   "mean_f1": statistics.mean(r["f1"] for r in group) if group else None,
                                   "old_parser_correct_secondary": sum(r["old_parser_em_secondary"] for r in group),
                                   "empty_predictions": sum(not r["prediction"] for r in group),
                                   "mean_incremental_memory_tokens": statistics.mean(
                                       r["incremental_memory_tokens"] for r in group) if group else None}
        by_fact = {(row["fact_id"], row["condition"]): row for row in rows if row["fact_id"] in fact_ids}
        paired = [by_fact[fid, "full_text"]["em"] - by_fact[fid, "no_memory"]["em"]
                  for fid in fact_ids if (fid, "full_text") in by_fact and
                  (fid, "no_memory") in by_fact]
        both_correct = {}
        for condition in CONDITIONS:
            both_correct[condition] = sum(all((fact["fact_id"], condition) in by_fact and
                                          by_fact[fact["fact_id"], condition]["em"]
                                          for fact in item["facts"]) for item in cases)
        summaries[relation] = {"sources": len(cases), "facts": len(fact_ids),
                               "variants": variants,
                               "full_minus_no_memory_paired": {
                                   "observed": len(paired), "wins": sum(x > 0 for x in paired),
                                   "ties": sum(x == 0 for x in paired),
                                   "losses": sum(x < 0 for x in paired)},
                               "both_future_facts_correct_sources": both_correct}
    overall = summaries["overall"]["variants"]
    completed = all(overall[c]["finished"] == 486 for c in CONDITIONS)
    full_em = overall["full_text"]["mean_em"]
    no_em = overall["no_memory"]["mean_em"]
    per_relation_pass = all(summaries[r]["variants"]["full_text"]["mean_em"] is not None and
                            summaries[r]["variants"]["full_text"]["mean_em"] >=
                            config["reader_gate"]["minimum_each_relation_full_text_em"]
                            for r in relations)
    gate_pass = bool(completed and full_em >= config["reader_gate"]["minimum_full_text_em"] and
                     full_em - no_em >= config["reader_gate"]["minimum_full_text_minus_no_memory"] and
                     per_relation_pass)
    responses = [sealed_load(path) for path in (output / "responses").glob("*.json")]
    result = {"all_scored": completed, "finished_rows": len(rows),
              "logical_rows": plan["logical_rows"], "cohort": summaries,
              "gate": {"passed_on_unreviewed_lexical_cohort": gate_pass,
                       "thresholds": config["reader_gate"],
                       "semantic_source_review_still_required": True},
              "resources": {"unique_inputs": plan["unique_inputs"],
                            "fresh_responses": sum(r["origin"] == "fresh_generation" for r in responses),
                            "new_generation_seconds_sum": sum(r["inference"]["elapsed_seconds"]
                                                          for r in responses if r["origin"] == "fresh_generation")},
              "scope": "Development task gate on unreviewed source candidates, not compression effect."}
    atomic_json(result, output / "final_report.json")
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ("id", "fact_id", "relation_stratum", "condition", "prediction", "em", "f1",
                  "old_parser_em_secondary", "incremental_memory_tokens", "prompt_tokens")
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reader gate {len(rows)}/{plan['logical_rows']}; completed={completed}; "
          f"gate={gate_pass}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Full-CoT versus no-memory task gate")
    parser.add_argument("stage", nargs="?", choices=("prepare", "materialize", "run", "report"),
                        default="run")
    parser.add_argument("--output_dir", default=str(OUTPUT))
    parser.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    parser.add_argument("--max_runtime_hours", type=float, default=2.0)
    parser.add_argument("--max_new_calls", type=int, default=0)
    parser.add_argument("--retry_errors", action="store_true")
    args = parser.parse_args(argv)
    if args.max_runtime_hours <= 0 or args.max_new_calls < 0:
        parser.error("Runtime and call limits must be valid")
    output = Path(args.output_dir).expanduser()
    output = output.resolve() if output.is_absolute() else (PROJECT_ROOT / output).resolve()
    if not output.name.startswith("wiki_comparison_text_gate_"):
        parser.error("Use a separate wiki_comparison_text_gate_* output directory")
    started = time.monotonic()
    with RunLock(output):
        if (output / "run_config.json").exists():
            config, manifest = frozen(output)
        else:
            config, manifest = prepare(output)
        if args.stage == "prepare":
            return
        if args.stage == "report":
            report(output, config, manifest, sealed_load(output / "job_plan.json"))
            return
        model_path = Path(args.model_path).expanduser().resolve()
        if model_files_identity(model_path) != config["model_identity"]:
            raise ValueError("Require identical frozen VTC-R1-Glyph model and path")
        processor = load_processor(model_path)
        plan = materialize(output, config, manifest, processor)
        if args.stage == "materialize":
            return
        import torch
        import transformers
        freeze_json(output / "runtime_identity.json", {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
        try:
            score(output, config, plan, processor, model_path,
                  deadline=started + args.max_runtime_hours * 3600,
                  max_new_calls=args.max_new_calls, retry_errors=args.retry_errors)
        finally:
            report(output, config, manifest, plan)
            atomic_json({"wall_seconds": time.monotonic() - started,
                         "note": "Only most recent invocation, not full system cost."},
                        output / "last_invocation_wall.json")


if __name__ == "__main__":
    main()
