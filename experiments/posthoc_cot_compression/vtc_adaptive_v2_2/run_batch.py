"""Run the isolated, source-only VTC adaptive memory experiment.

Compression reads only the sealed past-task bundle. The future-question file is
opened after all memories have been sealed, when the reader plan is created.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.posthoc_cot_compression.io_utils import (
    PROJECT_ROOT, RunLock, atomic_json, digest, file_digest, freeze_json, load_json,
)
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.model_io import load_model, load_processor, model_files_identity
from experiments.posthoc_cot_compression.musique_preflight.run_preflight import generate_text
from experiments.posthoc_cot_compression.segmentation_batch.execution import (
    input_identity, prompt_for, sealed_load, sealed_save,
)
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import algorithm
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2.reuse_cache import ReuseCache
from experiments.posthoc_cot_compression.vtc_adaptive_v2_1.rewrite_parse import parse_rewrite_completion
from experiments.posthoc_cot_compression.wiki_comparison_text_gate import run_gate as reader


BASE = PROJECT_ROOT / "outputs/posthoc_cot_compression"
INPUT = BASE / "vtc_budget_multiserver_inputs_v1"
OUTPUT = BASE / "vtc_adaptive_v2_2"
VERSION = "vtc_adaptive_v2_2_three_budget_source_repair_v1"
BUDGETS = algorithm.BUDGETS
EXPECTED_SOURCES = 2198
REWRITE_MAX_NEW_TOKENS = 128
REWRITE_PROMPT_VERSION = "source_sentence_single_line_relation_v2"


def code_identity() -> dict[str, str]:
    root = PROJECT_ROOT / "experiments/posthoc_cot_compression"
    names = (
        "vtc_adaptive_v2_2/run_batch.py", "vtc_adaptive_v2_2/algorithm.py",
        "vtc_adaptive_v2_2/subjects.py", "vtc_adaptive_v2_2/reuse_cache.py",
        "vtc_adaptive_v2_1/run_batch.py", "vtc_adaptive_v2_1/algorithm.py",
        "vtc_adaptive_v2_1/rewrite_parse.py",
        "contextual_fallback/algorithm.py", "wiki_comparison_branch_balance/algorithm.py",
        "comparison_attribute_extension/algorithm.py", "comparison_attribute_extension/scan_train.py",
        "value_anchor_batch/algorithm.py", "segmentation_batch/segmentation.py",
        "segmentation_batch/execution.py", "wiki_comparison_text_gate/run_gate.py",
        "link_ablation/run_ablation.py", "musique_prompt_repair/run_prompt_repair.py",
        "musique_preflight/run_preflight.py", "short_answer_regrade/parser.py",
        "model_io.py", "io_utils.py",
    )
    return {name: file_digest(root / name) for name in names}


def _validate_bundle(bundle: dict, sources: list[dict], evaluation: list[dict]) -> None:
    if bundle["source_hash"] != digest(sources) or bundle["evaluation_hash"] != digest(evaluation):
        raise ValueError("Portable source/evaluation bundle hash differs")
    if len(sources) != EXPECTED_SOURCES or len(evaluation) != EXPECTED_SOURCES:
        raise ValueError("Unexpected frozen source count")
    source_ids = {(x["cohort"], x["id"]) for x in sources}
    eval_ids = {(x["cohort"], x["id"]) for x in evaluation}
    if len(source_ids) != EXPECTED_SOURCES or source_ids != eval_ids:
        raise ValueError("Source/evaluation identities differ or repeat")
    if any(digest(x["reasoning"]) != x["reasoning_sha256"] for x in sources):
        raise ValueError("Source reasoning hash differs")
    if any(len(x["facts"]) != 2 for x in evaluation):
        raise ValueError("Every source must have two future facts")


def prepare(input_dir: Path = INPUT, output: Path = OUTPUT) -> dict:
    """Freeze portable inputs; later compression opens source_only.json alone."""
    bundle = load_json(input_dir / "bundle_config.json")
    sources = load_json(input_dir / "source_only.json")
    evaluation = load_json(input_dir / "evaluation.json")
    _validate_bundle(bundle, sources, evaluation)
    config = {
        "version": VERSION,
        "budgets": list(BUDGETS),
        "source_hash": digest(sources), "evaluation_hash": digest(evaluation),
        "input_bundle_sha256": file_digest(input_dir / "bundle_config.json"),
        "input_bundle_digest": digest(bundle),
        "model_identity": bundle["model_identity"], "code_identity": bundle["code_identity"],
        "reader_max_input_tokens": bundle["reader_max_input_tokens"],
        "reader_max_answer_tokens": bundle["reader_max_answer_tokens"],
        "max_input_tokens": bundle["max_input_tokens"],
        "max_new_tokens": bundle["max_new_tokens"],
        "rewrite_prompt_version": REWRITE_PROMPT_VERSION,
        "rewrite_max_new_tokens": REWRITE_MAX_NEW_TOKENS,
        "v2_code_identity": code_identity(),
        "compression_order": "old_subject_unparsed_first",
        "scope": "Viewed VTC sources, V2 development run. Compression receives only past task, past answer and source CoT; future facts are opened after memories are sealed.",
    }
    freeze_json(output / "run_config.json", config)
    freeze_json(output / "source_only.json", sources)
    freeze_json(output / "evaluation.json", evaluation)
    print(f"V2 frozen: {len(sources)} sources, {len(evaluation) * 2} future facts, {len(BUDGETS)} budgets", flush=True)
    return config


def frozen(output: Path, *, with_evaluation: bool = False):
    config = load_json(output / "run_config.json")
    if config["version"] != VERSION or config["budgets"] != list(BUDGETS):
        raise ValueError("V2 version or budgets differ")
    if config["v2_code_identity"] != code_identity():
        raise ValueError("V2 selection, prompt or reader code changed; use a new output directory")
    sources = load_json(output / "source_only.json")
    if len(sources) != EXPECTED_SOURCES or digest(sources) != config["source_hash"]:
        raise ValueError("Frozen V2 source-only input changed")
    if any(digest(x["reasoning"]) != x["reasoning_sha256"] for x in sources):
        raise ValueError("Frozen source reasoning changed")
    if not with_evaluation:
        return config, sources
    evaluation = load_json(output / "evaluation.json")
    if len(evaluation) != EXPECTED_SOURCES or digest(evaluation) != config["evaluation_hash"]:
        raise ValueError("Frozen V2 evaluation input changed")
    if {(x["cohort"], x["id"]) for x in sources} != {(x["cohort"], x["id"]) for x in evaluation}:
        raise ValueError("Frozen source/evaluation identities differ")
    return config, sources, evaluation


def processor_check(config: dict, model_path: Path) -> dict:
    current = model_files_identity(model_path)
    old = config["model_identity"]
    if current["config_hashes"] != old["config_hashes"]:
        raise ValueError("VTC processor/config differs from the historical reader")
    sizes = lambda x: [(i["name"], i["bytes"]) for i in x["weight_inventory"]]
    if sizes(current) != sizes(old):
        raise ValueError("VTC weight shard names/sizes differ from historical reader")
    return current


def weight_hashes(model_path: Path, output: Path) -> dict:
    files = sorted(model_path.glob("*.safetensors"))
    inventory = [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                 for p in files]
    destination = output / "vtc_weights_sha256.json"
    if destination.exists():
        saved = load_json(destination)
        if saved["files"] != inventory:
            raise ValueError("VTC weight files changed after initial V2 hash")
        return saved
    result = {"files": inventory, "sha256": {p.name: file_digest(p) for p in files}}
    freeze_json(destination, result)
    return result


def memory_path(output: Path, item: dict, budget: int) -> Path:
    return output / "cases" / f"b{budget}" / item["cohort"] / f"{item['id']}.json"


def rewrite_prompt(processor, old_question: str, old_answer: str, source_text: str,
                   *, subject: str, relation_hint: str, side: str,
                   budget: int, suggested_line_tokens: int) -> str:
    system = (
        "Shorten one sentence from a completed reasoning trace into one self-contained factual line. "
        "Preserve the named subject, relation, object, every date and number, negation, uncertainty, and qualifiers. "
        "Use only the supplied sentence as evidence. Express the requested relation explicitly; "
        "do not replace a release fact with only a film classification. Add no fact, and do not answer a new question. "
        "If a faithful shorter line is impossible, repeat the sentence. End with </answer>."
    )
    user = (f"Past question: {old_question}\nPast answer: {old_answer}\n"
            f"Named subject: {subject}\nRelation hint: {relation_hint}\nSide: {side}\n"
            f"Total added reader-input limit: {budget} tokens. "
            f"Suggested maximum for this factual line: {suggested_line_tokens} VTC tokens. "
            "The full prompt will be measured by the tokenizer after rewriting.\n"
            f"SOURCE SENTENCE BEGIN\n{source_text}\nSOURCE SENTENCE END\n"
            "Shorter factual line:")
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "text", "text": user}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt.rstrip().endswith("<think>"):
        prompt = prompt.rstrip() + "</think>"
    return prompt + "<answer>"


class PauseCompression(Exception):
    """An invocation limit was reached before the next model rewrite."""


class RewriteManager:
    def __init__(self, output: Path, config: dict, processor, model_path: Path,
                 weights: dict, *, deadline: float, max_new_calls: int = 0,
                 retry_errors: bool = False, reuse_cache=None):
        self.output, self.config, self.processor = output, config, processor
        self.model_path, self.weights = model_path, weights
        self.deadline, self.max_new_calls, self.retry_errors = deadline, max_new_calls, retry_errors
        self.model = None
        self.new_calls = 0
        self.cache_hits = 0
        self.requests = 0
        self.reuse_cache = reuse_cache

    def close(self):
        if self.model is not None:
            del self.model
            self.model = None

    def rewrite(self, old_question: str, old_answer: str, source_text: str,
                *, subject: str, relation_hint: str, side: str, budget: int) -> dict:
        self.requests += 1
        empty_cost = incremental_tokens(self.processor, old_question, "", old_answer)
        remaining = max(1, budget - 3 - empty_cost)
        suggested_line_tokens = max(1, remaining // 2 if side in ("left", "right") else remaining)
        prompt = rewrite_prompt(self.processor, old_question, old_answer, source_text,
                                subject=subject, relation_hint=relation_hint, side=side,
                                budget=budget, suggested_line_tokens=suggested_line_tokens)
        tensor = self.processor(text=[prompt], return_tensors="pt")
        prompt_tokens = int(tensor["input_ids"].shape[-1])
        if prompt_tokens > self.config["max_input_tokens"]:
            return {"text": "", "rewrite_status": "prompt_too_long", "prompt_tokens": prompt_tokens}
        key = digest({"prompt": prompt, "input_ids": tensor["input_ids"].tolist(),
                      "processor_hashes": self.config["model_identity"]["config_hashes"],
                      "weight_sha256": self.weights["sha256"],
                      "rewrite_prompt_version": self.config["rewrite_prompt_version"],
                      "max_new_tokens": self.config["rewrite_max_new_tokens"],
                      "greedy": True})
        path = self.output / "rewrites" / f"{key}.json"
        error_path = self.output / "rewrite_errors" / f"{key}.json"
        if not path.exists() and self.reuse_cache is not None:
            previous = self.reuse_cache.rewrite(key, digest(prompt), digest(source_text))
            if previous is not None:
                sealed_save(previous, path)
        if path.is_file():
            record = sealed_load(path)
            if record["key"] != key or record["config_sha256"] != digest(self.config):
                raise ValueError("Cached rewrite identity differs")
            self.cache_hits += 1
        else:
            if error_path.exists() and not self.retry_errors:
                raise RuntimeError(f"Prior rewrite failed; inspect {error_path} and rerun with --retry_errors")
            if time.monotonic() >= self.deadline or (self.max_new_calls and self.new_calls >= self.max_new_calls):
                raise PauseCompression
            if self.model is None:
                self.model = load_model(self.model_path)
                import torch
                import transformers
                freeze_json(self.output / "rewrite_runtime.json", {
                    "torch": str(torch.__version__), "transformers": transformers.__version__,
                    "python": platform.python_version(), "cuda": str(torch.version.cuda),
                    "gpu": torch.cuda.get_device_name(0), "weight_sha256": self.weights["sha256"],
                    "processor_hashes": self.config["model_identity"]["config_hashes"],
                    "rewrite_prompt_version": self.config["rewrite_prompt_version"],
                })
            try:
                self.new_calls += 1
                inference = generate_text(self.model, self.processor, prompt,
                                          max_input=self.config["max_input_tokens"],
                                          max_new=self.config["rewrite_max_new_tokens"])
                proposal, parse_status = parse_rewrite_completion(inference)
                record = {"key": key, "config_sha256": digest(self.config),
                          "prompt_sha256": digest(prompt), "prompt_tokens": prompt_tokens,
                          "source_text_sha256": digest(source_text),
                          "proposal": proposal, "parse_status": parse_status,
                          "closed_answer_tag": parse_status == "answer_tag",
                          "inference": inference}
                sealed_save(record, path)
            except Exception as exc:
                atomic_json({"key": key, "error": repr(exc),
                             "traceback": traceback.format_exc()}, error_path)
                raise
        return {"text": record["proposal"], "rewrite_key": key,
                "parse_status": record["parse_status"],
                "prompt_sha256": record["prompt_sha256"],
                "raw_output_text": record["inference"]["decoded"],
                "suggested_line_tokens": suggested_line_tokens,
                "prompt_tokens": record["prompt_tokens"],
                "generated_tokens": record["inference"]["generated_tokens"],
                "elapsed_seconds": record["inference"]["elapsed_seconds"],
                "closed_answer_tag": record["closed_answer_tag"]}


def compress(output: Path, config: dict, sources: list[dict], processor, model_path: Path,
             weights: dict, *, deadline: float, max_new_memories: int = 0,
             max_new_rewrites: int = 0, retry_errors: bool = False, reuse_cache=None) -> None:
    # Do not open evaluation.json or any fact/answer manifest in this stage.
    manager = RewriteManager(output, config, processor, model_path, weights,
                             deadline=deadline, max_new_calls=max_new_rewrites,
                             retry_errors=retry_errors, reuse_cache=reuse_cache)
    done = 0
    created = 0
    try:
        def priority(item):
            kind = algorithm.attr.attribute_kind(item['old_question']) if item['use_attribute'] else None
            pair = algorithm.attr.compared_subjects(item['old_question']) if kind else algorithm.branch.compared_subjects(item['old_question'])
            return (pair is not None, item['cohort'], item['id'])
        for item in sorted(sources, key=priority):
            @lru_cache(maxsize=None)
            def count(q, text, a):
                return incremental_tokens(processor, q, text, a)

            for budget in BUDGETS:
                path = memory_path(output, item, budget)
                if path.exists():
                    saved = sealed_load(path)
                    if (saved["config_sha256"] != digest(config) or
                            saved["source_sha256"] != item["source_sha256"] or
                            saved["source_reasoning_sha256"] != item["reasoning_sha256"] or
                            saved["budget"] != budget):
                        raise ValueError(f"Existing V2 memory identity differs: {path}")
                    done += 1
                    continue
                if time.monotonic() >= deadline or (max_new_memories and created >= max_new_memories):
                    print(f"V2 memories {done}/{len(sources)*len(BUDGETS)}; resume compression", flush=True)
                    return
                start = time.perf_counter()
                prev_requests, prev_calls = manager.requests, manager.new_calls

                def rewrite(source_text, *, subject, relation_hint, side, budget):
                    return manager.rewrite(item["old_question"], item["old_answer"],
                                           source_text, subject=subject,
                                           relation_hint=relation_hint, side=side, budget=budget)

                try:
                    record = algorithm.select_memory(item["old_question"], item["reasoning"],
                                                     item["old_answer"], count, budget=budget,
                                                     use_attribute=item["use_attribute"], rewrite=rewrite)
                except PauseCompression:
                    print(f"V2 memories {done}/{len(sources)*len(BUDGETS)}; rewrite/runtime limit, resume", flush=True)
                    return
                if not record["memory_text"] and not record["use_no_memory_prompt"]:
                    raise AssertionError("Empty V2 memory must use the no-memory prompt")
                record.update({"cohort": item["cohort"], "dataset": item["dataset"],
                               "id": item["id"], "source_sha256": item["source_sha256"],
                               "source_reasoning_sha256": item["reasoning_sha256"],
                               "config_sha256": digest(config), "compression_seconds": time.perf_counter()-start,
                               "rewrite_requests": manager.requests-prev_requests,
                               "fresh_rewrite_calls": manager.new_calls-prev_calls})
                sealed_save(record, path)
                done += 1
                created += 1
                if max_new_memories:
                    print(f"V2.2 {item['id']} b{budget}: {record['repair_route']}, "
                          f"coverage={record['coverage_status']}, "
                          f"tokens={record['placeholder_incremental_tokens']}/{budget-3}, "
                          f"new_rewrites={record['fresh_rewrite_calls']}", flush=True)
            if done and done % 160 == 0:
                print(f"V2 memories {done}/{len(sources)*len(BUDGETS)}", flush=True)
    finally:
        manager.close()
    print(f"V2 memories {done}/{len(sources)*len(BUDGETS)} complete", flush=True)


def plan(output: Path, config: dict, sources: list[dict], evaluation: list[dict], processor) -> dict:
    by_source = {(x["cohort"], x["id"]): x for x in sources}
    memory_hashes = {}
    for item in sources:
        for budget in BUDGETS:
            path = memory_path(output, item, budget)
            if not path.is_file():
                raise FileNotFoundError(f"Finish V2 compression first: {path}")
            saved = sealed_load(path)
            if (saved["config_sha256"] != digest(config) or
                    saved["source_sha256"] != item["source_sha256"] or
                    saved["budget"] != budget):
                raise ValueError(f"Sealed V2 memory identity differs: {path}")
            memory_hashes[path.relative_to(output).as_posix()] = file_digest(path)
    destination = output / "job_plan.json"
    if destination.exists():
        saved = sealed_load(destination)
        if saved["config_sha256"] != digest(config) or saved["memory_hashes"] != memory_hashes:
            raise ValueError("Existing V2 plan differs from sealed memories")
        return saved
    jobs = []
    for item in evaluation:
        source = by_source[item["cohort"], item["id"]]
        records = {b: sealed_load(memory_path(output, source, b)) for b in BUDGETS}
        for fact in item["facts"]:
            no_prompt = prompt_for(processor, source, fact["question"], "", True)
            _, no_tokens = input_identity(processor, no_prompt, config)
            for budget in BUDGETS:
                rec = records[budget]
                text = rec["memory_text"]
                no_memory = rec["use_no_memory_prompt"]
                if bool(text) == bool(no_memory):
                    raise ValueError("V2 memory/no-memory status contradicts text")
                prompt = prompt_for(processor, source, fact["question"], text, no_memory)
                key, length = input_identity(processor, prompt, config)
                extra = length - no_tokens
                if not 0 <= extra <= budget or length > config["max_input_tokens"]:
                    raise ValueError(
                        f"Sealed V2 memory exceeds real question budget; no future-dependent reselection: "
                        f"{item['cohort']}/{item['id']}/b{budget}/{fact['fact_id']}/{extra}")
                jobs.append({"key": key, "cohort": item["cohort"], "dataset": item["dataset"],
                             "id": item["id"], "relation_stratum": item["relation_stratum"],
                             "fact": fact, "condition": f"b{budget}_adaptive_v22",
                             "prompt": prompt, "prompt_tokens": length,
                             "incremental_memory_tokens": extra,
                             "source_sha256": source["source_sha256"],
                             "memory_text_sha256": digest(text)})
    if len(jobs) != len(sources)*2*len(BUDGETS):
        raise ValueError("Unexpected V2 logical score count")
    result = {"config_sha256": digest(config), "memory_hashes": memory_hashes,
              "jobs": jobs, "logical_rows": len(jobs),
              "unique_inputs": len({j["key"] for j in jobs}),
              "source_only_sha256": config["source_hash"],
              "evaluation_sha256": config["evaluation_hash"]}
    sealed_save(result, destination)
    return result


def report(output: Path, config: dict, sources: list[dict], plan_data: dict) -> dict:
    for relative, expected in plan_data["memory_hashes"].items():
        if file_digest(output / relative) != expected:
            raise ValueError(f"Memory changed after plan creation: {relative}")
    rows = []
    for job in plan_data["jobs"]:
        path = reader.row_path(output, job)
        if not path.exists():
            continue
        row = sealed_load(path)
        if (row["key"] != job["key"] or row["source_sha256"] != job["source_sha256"] or
                row["memory_text_sha256"] != job["memory_text_sha256"]):
            raise ValueError(f"Scored V2 row differs: {path}")
        rows.append({"dataset": job["dataset"], "cohort": job["cohort"], **row})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["condition"]].append(row)
        grouped[row["dataset"] + "/" + row["relation_stratum"], row["condition"]].append(row)
    scores = {}
    for (dataset, condition), group in grouped.items():
        paired = defaultdict(list)
        for row in group:
            paired[row["cohort"], row["id"]].append(row["em"])
        scores.setdefault(dataset, {})[condition] = {
            "facts": len(group), "sources": len(paired),
            "em_correct": sum(x["em"] for x in group),
            "f1": statistics.mean(x["f1"] for x in group),
            "both_correct": sum(len(v) == 2 and all(v) for v in paired.values()),
            "mean_incremental_tokens": statistics.mean(x["incremental_memory_tokens"] for x in group),
            "mean_budget_utilization": statistics.mean(
                x["incremental_memory_tokens"] / int(condition.split("_")[0][1:]) for x in group),
        }
    selection = defaultdict(Counter)
    for item in sources:
        for budget in BUDGETS:
            rec = sealed_load(memory_path(output, item, budget))
            group = selection[item["dataset"], budget]
            group["sources"] += 1
            group["status/" + rec["selection_status"]] += 1
            group["coverage/" + rec["coverage_status"]] += 1
            group["route/" + rec['repair_route']] += 1
            group["no_memory"] += bool(rec["use_no_memory_prompt"])
            group["supplement_facts"] += len(rec["supplement_facts"])
            group["rewrite_attempts"] += len(rec["rewrite_attempts"])
            group["rewrite_lexically_accepted"] += sum(bool(x["accepted"]) for x in rec["rewrite_attempts"])
            group["fresh_rewrite_calls"] += rec["fresh_rewrite_calls"]
            for entry in rec["core_facts"] + rec["supplement_facts"] + rec.get('fallback_facts', []):
                group["expression/" + entry["representation"]] += 1
            group["placeholder_tokens_sum"] += rec["placeholder_incremental_tokens"]
    select_summary = {}
    for (dataset, budget), counts in selection.items():
        select_summary.setdefault(dataset, {})[f"b{budget}"] = {
            **dict(counts),
            "mean_placeholder_tokens": counts["placeholder_tokens_sum"] / counts["sources"],
            "mean_placeholder_utilization": counts["placeholder_tokens_sum"] / (counts["sources"]*budget),
            "semantic_entailment_verified": False,
        }
    rewrite_files = list((output / "rewrites").glob("*.json")) if (output / "rewrites").exists() else []
    unique_rewrites = [sealed_load(path) for path in rewrite_files]
    fresh_rewrites = [x for x in unique_rewrites if x.get('origin') != 'verified_v21_reuse']
    response_keys = {j['key'] for j in plan_data['jobs']}
    response_origins = Counter(sealed_load(output / 'responses' / f'{k}.json').get('origin', 'unknown')
                               for k in response_keys if (output / 'responses' / f'{k}.json').is_file())
    result = {"version": VERSION, "all_scored": len(rows) == plan_data["logical_rows"],
              "finished_rows": len(rows), "logical_rows": plan_data["logical_rows"],
              "unique_reader_inputs": plan_data["unique_inputs"],
              "reader_response_origins": dict(response_origins),
              "datasets_and_relations": scores, "selection_by_dataset_and_budget": select_summary,
              "rewrite_unique_calls": len(unique_rewrites),
              "rewrite_fresh_unique_calls": len(fresh_rewrites),
              "rewrite_reused_unique_calls": len(unique_rewrites) - len(fresh_rewrites),
              "fresh_rewrite_generation_seconds": sum(x['inference']['elapsed_seconds'] for x in fresh_rewrites),
              "rewrite_total_prompt_tokens": sum(x["inference"]["prompt_tokens"] for x in unique_rewrites),
              "rewrite_total_generated_tokens": sum(x["inference"]["generated_tokens"] for x in unique_rewrites),
              "rewrite_total_generation_seconds": sum(x["inference"]["elapsed_seconds"] for x in unique_rewrites),
              "scope": "Source-sealed V2 development; automatic lexical consistency checks are not proof of semantic entailment."}
    atomic_json(result, output / "final_report.json")
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ("dataset", "cohort", "id", "fact_id", "relation_stratum", "condition",
                  "prediction", "em", "f1", "incremental_memory_tokens", "prompt_tokens")
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"V2 scores {len(rows)}/{plan_data['logical_rows']}; complete={result['all_scored']}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "compress", "plan", "score", "report"))
    parser.add_argument("--input_dir", type=Path, default=INPUT)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument("--model_path", type=Path,
                        default=Path(os.environ.get("VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph"))))
    parser.add_argument("--max_runtime_hours", type=float, default=2.0)
    parser.add_argument("--max_new_memories", type=int, default=0)
    parser.add_argument("--max_new_rewrites", type=int, default=0)
    parser.add_argument("--max_new_calls", type=int, default=0)
    parser.add_argument("--retry_errors", action="store_true")
    parser.add_argument("--reuse_dir", type=Path, default=BASE / 'vtc_adaptive_v2_1')
    parser.add_argument("--no_reuse", action="store_true", help='Explicitly allow a run without the existing V2.1 cache')
    args = parser.parse_args(argv)
    if (args.max_runtime_hours <= 0 or args.max_new_memories < 0 or
            args.max_new_rewrites < 0 or args.max_new_calls < 0):
        parser.error("Invalid runtime or call limit")
    output = args.output_dir.expanduser().resolve()
    with RunLock(output):
        if args.stage == "prepare":
            prepare(args.input_dir.expanduser().resolve(), output)
            return
        if args.stage == "compress":
            config, sources = frozen(output)
        else:
            config, sources, evaluation = frozen(output, with_evaluation=True)
        if args.stage == "report":
            report(output, config, sources, sealed_load(output / "job_plan.json"))
            return
        model_path = args.model_path.expanduser().resolve()
        processor_check(config, model_path)
        weights = weight_hashes(model_path, output)
        processor = load_processor(model_path)
        reuse_cache = None if args.no_reuse else ReuseCache(args.reuse_dir.expanduser().resolve(), config, weights)
        if reuse_cache is not None:
            import torch
            import transformers
            runtime_now = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
                           'python': platform.python_version(), 'cuda': str(torch.version.cuda),
                           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
            for old_runtime in reuse_cache.runtime.values():
                if any(old_runtime[k] != runtime_now[k] for k in runtime_now):
                    raise ValueError('Cache generation runtime differs from this invocation')
        deadline = time.monotonic() + args.max_runtime_hours*3600
        if args.stage == "compress":
            compress(output, config, sources, processor, model_path, weights,
                     deadline=deadline, max_new_memories=args.max_new_memories,
                     max_new_rewrites=args.max_new_rewrites,
                     retry_errors=args.retry_errors, reuse_cache=reuse_cache)
            return
        plan_data = plan(output, config, sources, evaluation, processor)
        if reuse_cache is not None:
            reused = reuse_cache.reader_responses(output, plan_data, processor)
            print(f'Imported {reused} exact V2.1 reader responses this invocation', flush=True)
        unique_jobs = {j['key'] for j in plan_data['jobs']}
        cached = {k for k in unique_jobs if (output / 'responses' / f'{k}.json').is_file()}
        if args.stage == "plan":
            atomic_json({"logical_rows": plan_data["logical_rows"],
                         "unique_inputs": plan_data["unique_inputs"],
                         "cached_responses": len(cached),
                         "remaining_gpu_calls_upper_bound": len(unique_jobs - cached),
                         "budgets": list(BUDGETS)}, output / "plan_summary.json")
            print(load_json(output / "plan_summary.json"))
            return
        import torch
        import transformers
        freeze_json(output / "reader_runtime.json", {
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "python": platform.python_version(), "cuda": str(torch.version.cuda),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "weight_sha256": weights["sha256"],
            "processor_hashes": config["model_identity"]["config_hashes"],
        })
        try:
            reader.score(output, config, plan_data, processor, model_path,
                         deadline=deadline, max_new_calls=args.max_new_calls,
                         retry_errors=args.retry_errors)
        finally:
            report(output, config, sources, plan_data)


if __name__ == "__main__":
    main()
