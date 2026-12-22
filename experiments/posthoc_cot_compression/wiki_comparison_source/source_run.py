from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import traceback
from collections import Counter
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
    answer_scores, contains_answer, parse_source_completion,
)
from experiments.posthoc_cot_compression.musique_preflight.run_preflight import (
    generate_text, source_prompt,
)
from experiments.posthoc_cot_compression.wiki_comparison_source.selection import (
    DATA, OLD_SOURCE, OLD_EVAL, TARGETS, build,
)


VERSION = "unused_2wiki_comparison_two_fact_source_v1"
OUTPUT = PROJECT_ROOT / "outputs/posthoc_cot_compression/wiki_comparison_two_fact_source_v1"
MODEL_REF = PROJECT_ROOT / "outputs/posthoc_cot_compression/segmentation_batch_v1/run_config.json"
N_SOURCES = sum(TARGETS.values())
PILOT = 28
MIN_ELIGIBLE = 40
MAX_SCORED = N_SOURCES
MIN_REASONING = 256
MAX_INPUT = 8192
MAX_NEW = 2048


def code_identity() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    deps = [PROJECT_ROOT / "experiments/posthoc_cot_compression" / name for name in (
        "musique_preflight/protocol.py", "musique_preflight/run_preflight.py",
        "text_memory_holdout/protocol.py", "model_io.py", "io_utils.py")]
    paths = [p for p in here.glob("*.py") if not p.name.startswith("test_")] + deps
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p) for p in sorted(set(paths))}


def prepare(output: Path):
    sources, evaluation, selection = build()
    if len(sources) != N_SOURCES:
        raise ValueError("New 2Wiki comparison source queue has wrong size")
    freeze_json(output / "source_inputs.json", sources)
    freeze_json(output / "evaluation_manifest.json", evaluation)
    parent = load_json(MODEL_REF)
    inputs = (DATA, OLD_SOURCE, OLD_EVAL, MODEL_REF)
    config = {"version": VERSION, "relation_targets": TARGETS,
              "candidates": N_SOURCES, "pilot": PILOT,
              "minimum_eligible": MIN_ELIGIBLE, "maximum_scored_cases": MAX_SCORED,
              "minimum_reasoning_tokens": MIN_REASONING,
              "max_input_tokens": MAX_INPUT, "max_source_tokens": MAX_NEW,
              "model_identity": parent["model_identity"], "code_identity": code_identity(),
              "selection": selection,
              "input_hashes": {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p)
                               for p in inputs},
              "source_inputs_sha256": file_digest(output / "source_inputs.json"),
              "evaluation_manifest_sha256": file_digest(output / "evaluation_manifest.json"),
              "scope": "Three hundred previously unused 2Wiki-dev comparison source IDs, "
                       "two distinct source evidence triples and future facts per CoT. "
                       "Dates and inception relation strata are fixed before generation. "
                       "Source prompt never sees future labels. String eligibility is not relation review."}
    freeze_json(output / "run_config.json", config)
    print(f"Frozen {len(sources)} new 2Wiki comparison source questions, "
          f"{2*len(sources)} future fact slots in {len(TARGETS)} relation strata", flush=True)
    return config, sources, evaluation


def frozen(output: Path):
    config = load_json(output / "run_config.json")
    if config["version"] != VERSION or config["code_identity"] != code_identity():
        raise ValueError("2Wiki comparison source code changed after freeze")
    for name, key in (("source_inputs.json", "source_inputs_sha256"),
                      ("evaluation_manifest.json", "evaluation_manifest_sha256")):
        if file_digest(output / name) != config[key]:
            raise ValueError(f"Frozen source input changed: {name}")
    for relative, expected in config["input_hashes"].items():
        path = PROJECT_ROOT / relative
        # Server uses frozen source/evaluation manifests, not the dev JSON.
        if path == DATA and not path.exists():
            continue
        if file_digest(path) != expected:
            raise ValueError(f"Preparation input changed: {relative}")
    if load_json(MODEL_REF)["model_identity"] != config["model_identity"]:
        raise ValueError("Source model identity changed")
    sources = load_json(output / "source_inputs.json")
    evaluation = load_json(output / "evaluation_manifest.json")
    if (len(sources) != N_SOURCES or len(evaluation) != len(sources) or
            [x["id"] for x in sources] != [x["id"] for x in evaluation]):
        raise ValueError("2Wiki comparison source/evaluation manifest changed")
    return config, sources, evaluation


def source_path(output: Path, item: dict) -> Path:
    return output / "sources" / item["id"] / "source.json"


def generate(output: Path, config: dict, sources: list[dict], *, model_path: Path,
             limit: int, deadline: float, retry_errors: bool) -> None:
    if (output / "automatic_string_manifest.json").exists():
        raise ValueError("Full source audit is frozen; generation is closed")
    if model_files_identity(model_path) != config["model_identity"]:
        raise ValueError("Use frozen VTC-R1-Glyph model identity and path")
    processor = load_processor(model_path)
    model = None
    try:
        for number, item in enumerate(sources[:limit], 1):
            path = source_path(output, item)
            if path.exists():
                prior = load_json(path)
                if prior["source_input_sha256"] != digest(item):
                    raise ValueError("Existing source belongs to another input")
                if prior["status"] != "error" or not retry_errors:
                    continue
            if time.monotonic() >= deadline:
                print("Runtime limit reached between sources; rerun to resume", flush=True)
                return
            try:
                prompt, prompt_tokens = source_prompt(processor, item)
                if prompt_tokens > config["max_input_tokens"]:
                    row = {"id": item["id"], "status": "input_too_long", "complete": False,
                           "prompt_tokens_precheck": prompt_tokens,
                           "source_input_sha256": digest(item)}
                else:
                    if model is None:
                        model = load_model(model_path)
                    inference = generate_text(model, processor, prompt,
                                              max_input=config["max_input_tokens"],
                                              max_new=config["max_source_tokens"])
                    parsed = parse_source_completion(inference["decoded"])
                    reasoning, answer = parsed if parsed else ("", "")
                    reasoning_tokens = (len(processor.tokenizer(
                        reasoning, add_special_tokens=False)["input_ids"])
                        if parsed else 0)
                    row = {"id": item["id"], "status": "ok", "complete": bool(parsed),
                           "reasoning": reasoning, "answer": answer,
                           "reasoning_tokens": reasoning_tokens,
                           "source_input_sha256": digest(item),
                           "prompt_tokens_precheck": prompt_tokens, **inference}
            except Exception as exc:
                row = {"id": item["id"], "status": "error",
                       "source_input_sha256": digest(item),
                       "error": repr(exc), "traceback": traceback.format_exc()}
            atomic_json(row, path)
            print(f"Single-CoT source {number}/{limit}: {item['id']} {row['status']} "
                  f"complete={row.get('complete')} tokens={row.get('reasoning_tokens')}", flush=True)
            if row["status"] == "error":
                raise RuntimeError(f"Source generation failed; inspect {path}")
            gc.collect()
    finally:
        if model is not None:
            del model


def audit(output: Path, config: dict, sources: list[dict], evaluations: list[dict],
          *, limit: int) -> dict:
    statuses = Counter()
    eligible = []
    cases = []
    for item, gold in zip(sources[:limit], evaluations[:limit]):
        path = source_path(output, item)
        if not path.exists():
            statuses["missing"] += 1
            continue
        source = load_json(path)
        if source["source_input_sha256"] != digest(item):
            raise ValueError("Source input identity mismatch")
        if source["status"] != "ok":
            statuses[source["status"]] += 1
            continue
        if not source["complete"]:
            statuses["incomplete"] += 1
            continue
        aliases = [gold["original_answer"], *gold["original_answer_aliases"]]
        old_em = answer_scores(source["answer"], aliases)[0]
        coverage = [any(contains_answer(source["reasoning"], alias)
                        for alias in (fact.get("answer_aliases") or [fact["answer"]]))
                    for fact in gold["facts"]]
        record = {"id": item["id"], "relation_stratum": item["relation_stratum"],
                  "future_steps": [fact["step"] for fact in gold["facts"]],
                  "reasoning_tokens": source["reasoning_tokens"],
                  "old_answer_em": old_em,
                  "future_answer_strings_present": sum(coverage),
                  "hit_source_token_limit": source["hit_token_limit"]}
        cases.append(record)
        if source["reasoning_tokens"] < config["minimum_reasoning_tokens"]:
            statuses["short_cot"] += 1
            continue
        if not all(coverage):
            statuses["missing_future_value"] += 1
            continue
        statuses["eligible"] += 1
        eligible.append({"id": item["id"], "relation_stratum": item["relation_stratum"],
                         "source_path": path.relative_to(PROJECT_ROOT).as_posix(),
                         "source_sha256": file_digest(path),
                         "old_question": item["question"], "old_answer": source["answer"],
                         "old_answer_em": old_em,
                         "reasoning_tokens": source["reasoning_tokens"],
                         "facts": gold["facts"]})
    complete_audit = limit == len(sources) and not statuses["missing"] and not statuses["error"]
    ready = complete_audit and len(eligible) >= config["minimum_eligible"]
    selected = eligible[:config["maximum_scored_cases"]] if ready else []
    result = {"version": VERSION, "audited": limit, "candidates": len(sources),
              "eligible": len(eligible), "selected": len(selected),
              "selected_future_facts": 2 * len(selected),
              "ready_for_source_relation_review": ready,
              "ready_for_readback": False, "status_counts": dict(statuses),
              "cases": cases,
              "scope": "Original single-task CoTs, two preselected natural future facts, "
                       "complete and >=256 reasoning tokens with both target strings. "
                       "Old-answer correctness reported but not an admission gate. "
                       "Human relation/contradiction review is required before any readback."}
    atomic_json(result, output / "source_audit.json")
    if ready:
        freeze_json(output / "automatic_string_manifest.json", {
            "version": VERSION, "cases": len(selected), "facts": 2 * len(selected),
            "eligible": selected, "candidate_sources": len(sources),
            "eligibility_is_conditional": result["scope"]})
    print(f"Single-CoT audit: {len(eligible)}/{limit} eligible, "
          f"ready={ready}, status={dict(statuses)}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="New balanced 2Wiki comparison two-fact source queue")
    parser.add_argument("stage", choices=("prepare", "generate", "audit"))
    parser.add_argument("--output_dir", default=str(OUTPUT))
    parser.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    parser.add_argument("--limit", type=int, default=N_SOURCES)
    parser.add_argument("--max_runtime_hours", type=float, default=2.0)
    parser.add_argument("--retry_errors", action="store_true")
    args = parser.parse_args(argv)
    if args.limit < 1 or args.max_runtime_hours <= 0:
        parser.error("Positive limit and runtime required")
    output = Path(args.output_dir).expanduser().resolve()
    if not output.name.startswith("wiki_comparison_two_fact_source_"):
        parser.error("Use a separate wiki_comparison_two_fact_source_* output directory")
    with RunLock(output):
        if args.stage == "prepare":
            if (output / "run_config.json").exists():
                frozen(output)
                return
            prepare(output)
            return
        config, sources, evaluation = frozen(output)
        limit = min(args.limit, len(sources))
        if args.stage == "generate":
            generate(output, config, sources,
                     model_path=Path(args.model_path).expanduser().resolve(), limit=limit,
                     deadline=time.monotonic() + args.max_runtime_hours * 3600,
                     retry_errors=args.retry_errors)
        else:
            audit(output, config, sources, evaluation, limit=limit)


if __name__ == "__main__":
    main()
