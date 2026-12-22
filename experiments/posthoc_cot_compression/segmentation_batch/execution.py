from __future__ import annotations

import time
import traceback
from collections import defaultdict
from functools import lru_cache

from experiments.posthoc_cot_compression.io_utils import (
    PROJECT_ROOT, atomic_json, digest, file_digest, load_json,
)
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.model_io import load_model, unwrap_answer
from experiments.posthoc_cot_compression.musique_preflight.protocol import answer_scores, contains_answer
from experiments.posthoc_cot_compression.musique_preflight.run_preflight import generate_text
from experiments.posthoc_cot_compression.musique_prompt_repair.run_prompt_repair import build_prompt, parse_short_answer
from .variants import CONDITIONS, CONTROL, make_memories


INFERENCE_FIELDS = ("decoded", "prompt_tokens", "generated_tokens", "hit_token_limit",
                    "elapsed_seconds", "peak_allocated_gib")


def answers(fact):
    return fact.get("answer_aliases") or [fact["answer"]]


def kind(fact):
    return fact.get("kind") or f"step{fact['step']}"


def sealed_save(value, path):
    atomic_json({**value, "payload_sha256": digest(value)}, path)


def sealed_load(path):
    value = load_json(path)
    checksum = value.pop("payload_sha256")
    if digest(value) != checksum:
        raise ValueError(f"Output content checksum mismatch: {path}")
    return value


def memory_path(output, item):
    return output / "cases" / item["cohort"] / item["id"] / "memory.json"


def row_path(output, job):
    return output / "facts" / job["cohort"] / job["fact"]["fact_id"] / f"{job['condition']}.json"


def prompt_for(processor, item, question, text, no_memory=False):
    return build_prompt(processor, new_question=question, old_question=item["old_question"],
                        reasoning=text, old_answer=item["old_answer"],
                        condition="no_memory" if no_memory else "full_question_last")


def input_identity(processor, prompt, config):
    batch = processor(text=[prompt], return_tensors="pt")
    values = {key: value.tolist() if hasattr(value, "tolist") else value
              for key, value in batch.items()}
    count = len(values["input_ids"][0])
    signature = {"model": config["model_identity"], "code": config["code_identity"],
                 "max_input": config["reader_max_input_tokens"],
                 "max_new": config["reader_max_answer_tokens"], "greedy": True,
                 "processor_output": values}
    return digest(signature), count


def materialize(output, config, manifest, processor):
    config_sha = digest(config)
    for index, item in enumerate(manifest["items"], 1):
        path = memory_path(output, item)
        if path.exists():
            saved = sealed_load(path)
            if saved["config_sha256"] != config_sha or saved["source_sha256"] != item["source_sha256"]:
                raise ValueError(f"Memory belongs to another frozen run: {path}")
            continue
        # The selector receives only the completed past record, never future questions/answers.
        source = load_json(PROJECT_ROOT / item["source_path"])
        @lru_cache(maxsize=None)
        def count_text(question, text, answer):
            return incremental_tokens(processor, question, text, answer)
        def count(_processor, question, text, answer):
            return count_text(question, text, answer)
        started = time.perf_counter()
        variants = make_memories(processor, item["old_question"], source["reasoning"], item["old_answer"], count)
        for name, record in variants.items():
            record["changed_from_original"] = record["memory_text"] != item["refs"][CONTROL[name]]
            # Labels only enter this post-selection audit, never the compression algorithm.
            record["answer_string_coverage_audit_only"] = {
                f["fact_id"]: any(contains_answer(record["memory_text"], a) for a in answers(f))
                for f in item["facts"]}
        sealed_save({"cohort": item["cohort"], "id": item["id"],
                     "source_sha256": item["source_sha256"], "config_sha256": config_sha,
                     "variants": variants, "total_compression_seconds": time.perf_counter() - started,
                     "token_count_cache": count_text.cache_info()._asdict()}, path)
        if index % 10 == 0 or index == len(manifest["items"]):
            print(f"Prepared memories {index}/{len(manifest['items'])}", flush=True)


def resolve_candidates(candidates):
    """Reject ambiguous old generations even if deterministic settings were recorded."""
    by_key = defaultdict(list)
    for candidate in candidates:
        by_key[candidate["key"]].append(candidate)
    reusable, conflicts = {}, {}
    for key, entries in by_key.items():
        if len({e["inference"]["decoded"] for e in entries}) == 1:
            reusable[key] = entries[0]
        else:
            conflicts[key] = [e["reference"] for e in entries]
    return reusable, conflicts


def create_plan(output, config, manifest, references, processor):
    path = output / "job_plan.json"
    memory_hashes = {str(memory_path(output, i).relative_to(output)).replace("\\", "/"):
                     file_digest(memory_path(output, i)) for i in manifest["items"]}
    if path.exists():
        plan = sealed_load(path)
        if plan["config_sha256"] != digest(config) or plan["memory_hashes"] != memory_hashes:
            raise ValueError("Frozen job plan inputs changed")
        return plan
    jobs, candidates = [], []
    for index, item in enumerate(manifest["items"], 1):
        memories = sealed_load(memory_path(output, item))["variants"]
        for fact in item["facts"]:
            no_prompt = prompt_for(processor, item, fact["question"], "", True)
            _, no_count = input_identity(processor, no_prompt, config)
            for condition, text in item["refs"].items():
                reference = item["reference_keys"][condition][fact["fact_id"]]
                prior = references[reference]
                if not prior["reusable"]:
                    continue
                prompt = prompt_for(processor, item, fact["question"], text, condition == "no_memory")
                key, count = input_identity(processor, prompt, config)
                if count != prior["row"]["prompt_tokens"]:
                    raise ValueError(f"Prior prompt could not be reconstructed: {reference}")
                candidates.append({"key": key, "reference": reference,
                                   "inference": {k: prior["row"][k] for k in INFERENCE_FIELDS}})
            for condition in CONDITIONS:
                text = memories[condition]["memory_text"]
                prompt = prompt_for(processor, item, fact["question"], text)
                key, count = input_identity(processor, prompt, config)
                extra = count - no_count
                if not 0 <= extra <= config["budget"] or count > config["reader_max_input_tokens"]:
                    raise ValueError(f"Actual question budget exceeded: {item['id']} {condition}: {extra}")
                jobs.append({"key": key, "cohort": item["cohort"], "case_id": item["id"],
                             "fact": fact, "condition": condition, "prompt": prompt,
                             "prompt_tokens": count, "incremental_memory_tokens": extra,
                             "source_sha256": item["source_sha256"], "memory_text_sha256": digest(text)})
        if index % 25 == 0:
            print(f"Checking exact input reuse {index}/{len(manifest['items'])}", flush=True)
    reusable, conflicts = resolve_candidates(candidates)
    keys = {job["key"] for job in jobs}
    reusable = {k: v for k, v in reusable.items() if k in keys}
    plan = {"config_sha256": digest(config), "memory_hashes": memory_hashes, "jobs": jobs,
            "reusable": reusable, "conflicting_reference_keys": conflicts,
            "logical_rows": len(jobs), "unique_inputs": len(keys),
            "prior_cached_inputs": len(reusable), "new_gpu_calls_upper_bound": len(keys - reusable.keys())}
    sealed_save(plan, path)
    print(f"Batch: {len(jobs)} logical rows; {len(keys)} unique inputs; "
          f"{len(reusable)} reusable old inputs; at most {plan['new_gpu_calls_upper_bound']} new GPU calls", flush=True)
    return plan


def scored_row(job, response, provenance):
    info = response["inference"]
    if info["prompt_tokens"] != job["prompt_tokens"]:
        raise ValueError("Cached response token count disagrees with this job")
    prediction, closed = parse_short_answer(info["decoded"])
    em, f1 = answer_scores(prediction, answers(job["fact"]))
    # Secondary only: remove enclosing mathematical boxes without searching for gold substrings.
    wrapper_em, wrapper_f1 = answer_scores(unwrap_answer(prediction), answers(job["fact"]))
    return {"status": "ok", **{k: job[k] for k in ("key", "cohort", "case_id", "condition",
             "incremental_memory_tokens", "source_sha256", "memory_text_sha256")},
            "fact_id": job["fact"]["fact_id"], "kind": kind(job["fact"]),
            "prediction": prediction, "em": em, "f1": f1, "closed_answer_tag": closed,
            "wrapper_only_em_secondary": wrapper_em, "wrapper_only_f1_secondary": wrapper_f1,
            "provenance": provenance, **info}


def score_plan(output, config, plan, processor, model_path, *, deadline, max_new_calls=0,
               retry_errors=False):
    grouped = defaultdict(list)
    for job in plan["jobs"]:
        grouped[job["key"]].append(job)
    model = None
    calls, fresh_seconds, finished, stopped = 0, [], 0, "complete"
    started = time.perf_counter()
    # Handle every reusable input before acquiring a GPU model.
    ordered = sorted(grouped, key=lambda key: not (
        key in plan["reusable"] or (output / "responses" / f"{key}.json").exists()))
    try:
        for key in ordered:
            jobs = grouped[key]
            response_path = output / "responses" / f"{key}.json"
            error_path = output / "errors" / f"{key}.json"
            existing = response_path.exists()
            if existing:
                response = sealed_load(response_path)
                if response["key"] != key or response["config_sha256"] != digest(config):
                    raise ValueError("Cached response identity mismatch")
            elif key in plan["reusable"]:
                candidate = plan["reusable"][key]
                response = {"key": key, "config_sha256": digest(config), "origin": "prior_result",
                            "reference": candidate["reference"], "inference": candidate["inference"]}
                sealed_save(response, response_path)
            else:
                if error_path.exists() and not retry_errors:
                    stopped = "previous_error_use_retry_errors_after_fix"
                    continue
                if time.monotonic() >= deadline or (max_new_calls and calls >= max_new_calls):
                    stopped = "runtime_or_call_limit"
                    break
                if model is None:
                    model = load_model(model_path)
                try:
                    calls += 1
                    info = generate_text(model, processor, jobs[0]["prompt"],
                                         max_input=config["reader_max_input_tokens"],
                                         max_new=config["reader_max_answer_tokens"])
                    response = {"key": key, "config_sha256": digest(config),
                                "origin": "fresh_generation", "inference": info}
                    # Save unique generation before assigning facts. Resume rescoring is CPU-only.
                    sealed_save(response, response_path)
                    fresh_seconds.append(info["elapsed_seconds"])
                except Exception as exc:
                    atomic_json({"key": key, "error": repr(exc), "traceback": traceback.format_exc()}, error_path)
                    stopped = "generation_error"
                    raise
            for job in jobs:
                row = scored_row(job, response, {"origin": response["origin"],
                                 "reference": response.get("reference"), "response_key": key})
                destination = row_path(output, job)
                if destination.exists():
                    if sealed_load(destination) != row:
                        raise ValueError(f"Existing score differs from frozen response: {destination}")
                else:
                    sealed_save(row, destination)
                finished += 1
            if calls and calls % 20 == 0 and not existing and response["origin"] == "fresh_generation":
                mean = sum(fresh_seconds) / len(fresh_seconds)
                print(f"New GPU calls {calls}; saved rows {finished}/{len(plan['jobs'])}; "
                      f"mean generation {mean:.2f}s/call (excludes loading and file work)", flush=True)
    except BaseException:
        if stopped == "complete":
            stopped = "interrupted_or_validation_error"
        raise
    finally:
        atomic_json({"new_gpu_calls_attempted": calls, "successful_new_calls": len(fresh_seconds),
                     "unique_generation_seconds": sum(fresh_seconds), "rows_checked_this_invocation": finished,
                     "model_loaded": model is not None, "stop_reason": stopped,
                     "scoring_wall_seconds": time.perf_counter() - started},
                    output / "invocations" / f"{time.time_ns()}.json")
        if model is not None:
            del model
    return stopped
