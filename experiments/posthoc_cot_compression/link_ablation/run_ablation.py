from __future__ import annotations

import argparse
import gc
import os
import random
import re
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
from experiments.posthoc_cot_compression.link_ablation.algorithm import select_without_links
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
from experiments.posthoc_cot_compression.musique_text_budget.run_text_budget import prompt_tokens


HERE = Path(__file__).resolve().parent
VERSION = "one_variable_antecedent_link_ablation_v1"
BUDGET = 247
PLACEHOLDER = "What is the requested fact?"
CONDITION = "no_link_b247"
OLD_CONDITION = "grounded_chain_b247"
COHORTS = {
    "musique_dev99": {
        "source_dir": "outputs/posthoc_cot_compression/text_memory_holdout_v1",
        "old_dir": "outputs/posthoc_cot_compression/grounded_chain_memory_dev_v1",
        "cases": 99, "facts": 198,
    },
    "wiki2_dev120": {
        "source_dir": "outputs/posthoc_cot_compression/wiki2_transfer_v1",
        "old_dir": "outputs/posthoc_cot_compression/wiki2_memory_v1",
        "cases": 120, "facts": 240,
    },
}


def absolute(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Disable only source antecedent linking")
    parser.add_argument("stage", choices=("prepare", "materialize", "score", "report"))
    parser.add_argument("--cohort", choices=tuple(COHORTS), required=True)
    parser.add_argument("--output_dir")
    parser.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    parser.add_argument("--max_input_tokens", type=int, default=8192)
    parser.add_argument("--max_answer_tokens", type=int, default=64)
    parser.add_argument("--max_runtime_hours", type=float, default=2.0)
    parser.add_argument("--retry_errors", action="store_true")
    args = parser.parse_args(argv)
    if min(args.max_input_tokens, args.max_answer_tokens) < 1 or args.max_runtime_hours <= 0:
        parser.error("Invalid token or runtime limit")
    return args


def paths_for(args) -> tuple[Path, Path, Path]:
    spec = COHORTS[args.cohort]
    source_dir, old_dir = absolute(spec["source_dir"]), absolute(spec["old_dir"])
    output_dir = absolute(args.output_dir or
                          f"outputs/posthoc_cot_compression/link_ablation_{args.cohort}_v1")
    if len({source_dir, old_dir, output_dir}) != 3:
        raise ValueError("Source, old results and new output must differ")
    return source_dir, old_dir, output_dir


def code_identity() -> dict:
    deps = [
        "grounded_chain_memory/algorithm.py",
        "musique_visual_memory/selection.py",
        "musique_preflight/protocol.py",
        "musique_preflight/run_preflight.py",
        "musique_prompt_repair/run_prompt_repair.py",
        "musique_text_budget/run_text_budget.py",
    ]
    root = PROJECT_ROOT / "experiments/posthoc_cot_compression"
    files = [*(p for p in HERE.glob("*.py") if not p.name.startswith("test_")),
             *(root / dependency for dependency in deps)]
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p) for p in files}


def old_result_path(old_dir: Path, fact_id: str) -> Path:
    return old_dir / "facts" / fact_id / f"{OLD_CONDITION}.json"


def old_text(memory: dict) -> str:
    if "memory_text" in memory:
        return memory["memory_text"]
    return memory["excerpts"][OLD_CONDITION]


def old_links(memory: dict) -> list[dict]:
    if "antecedent_links" in memory:
        return memory["antecedent_links"]
    return memory["grounded_antecedent_links"]


def fact_kind(fact: dict) -> str:
    return fact.get("kind") or f"step{fact['step']}"


def fact_answers(fact: dict) -> list[str]:
    return fact.get("answer_aliases") or [fact["answer"]]


def prepare(args, source_dir: Path, old_dir: Path, output: Path) -> None:
    spec = COHORTS[args.cohort]
    held = load_json(source_dir / "eligible_manifest.json")
    old_report = load_json(old_dir / "final_report.json")
    old_config = load_json(old_dir / "run_config.json")
    if (held["cases"] != spec["cases"] or held["facts"] != spec["facts"] or
            old_report["cases"] != spec["cases"] or
            old_report["facts"] != spec["facts"] or not old_report["all_scored"]):
        raise RuntimeError("Require complete frozen prior results for the chosen cohort")
    manifest_cases = []
    for case in held["eligible"]:
        source_path = source_dir / "sources" / case["id"] / "source.json"
        memory_path = old_dir / "cases" / case["id"] / "memory.json"
        if file_digest(source_path) != case["source_sha256"]:
            raise RuntimeError(f"Frozen source changed: {case['id']}")
        memory = load_json(memory_path)
        if memory["source_sha256"] != case["source_sha256"]:
            raise RuntimeError(f"Old memory belongs to a different source: {case['id']}")
        hashes = {}
        for fact in case["facts"]:
            path = old_result_path(old_dir, fact["fact_id"])
            row = load_json(path)
            if row["status"] != "ok" or row["source_sha256"] != case["source_sha256"]:
                raise RuntimeError(f"Old scoring row is invalid: {path}")
            hashes[fact["fact_id"]] = file_digest(path)
        manifest_cases.append({**case, "old_memory_sha256": file_digest(memory_path),
                               "old_fact_sha256": hashes})
    config = {"version": VERSION, "cohort": args.cohort, "budget": BUDGET,
              "condition": CONDITION, "old_condition": OLD_CONDITION,
              "reader_max_input_tokens": args.max_input_tokens,
              "reader_max_answer_tokens": args.max_answer_tokens,
              "model_identity": old_config["model_identity"],
              "source_inputs_sha256": file_digest(source_dir / "source_inputs.json"),
              "eligible_sha256": file_digest(source_dir / "eligible_manifest.json"),
              "old_report_sha256": file_digest(old_dir / "final_report.json"),
              "old_config_sha256": file_digest(old_dir / "run_config.json"),
              "code_identity": code_identity(),
              "scope": "One-variable no-antecedent ablation on previously inspected development results; not independent validation."}
    freeze_json(output / "run_config.json", config)
    freeze_json(output / "case_manifest.json", {
        "cohort": args.cohort, "cases": manifest_cases,
        "cases_count": spec["cases"], "facts_count": spec["facts"],
    })
    print(f"Frozen no-link ablation for {args.cohort}: {spec['cases']} CoTs, "
          f"{spec['facts']} readbacks")


def frozen(args, source_dir: Path, old_dir: Path,
           output: Path) -> tuple[dict, list[dict]]:
    config = load_json(output / "run_config.json")
    manifest = load_json(output / "case_manifest.json")
    if (config["version"] != VERSION or config["cohort"] != args.cohort or
            config["budget"] != BUDGET or config["code_identity"] != code_identity()):
        raise RuntimeError("No-link code or cohort changed after freezing")
    for path, key in ((source_dir / "source_inputs.json", "source_inputs_sha256"),
                      (source_dir / "eligible_manifest.json", "eligible_sha256"),
                      (old_dir / "final_report.json", "old_report_sha256"),
                      (old_dir / "run_config.json", "old_config_sha256")):
        if file_digest(path) != config[key]:
            raise RuntimeError(f"Frozen input changed: {path}")
    old_cases = load_json(source_dir / "eligible_manifest.json")["eligible"]
    if ([case["id"] for case in manifest["cases"]] != [case["id"] for case in old_cases] or
            len(manifest["cases"]) != COHORTS[args.cohort]["cases"]):
        raise RuntimeError("Source case list changed")
    return config, manifest["cases"]


def require_model(args, config: dict) -> Path:
    path = absolute(args.model_path)
    if model_files_identity(path) != config["model_identity"]:
        raise RuntimeError("Use the same VTC-R1-Glyph model as the prior result")
    return path


def incremental_tokens(processor, old_question: str, memory: str,
                       old_answer: str) -> int:
    full = build_prompt(processor, new_question=PLACEHOLDER,
                        old_question=old_question, reasoning=memory,
                        old_answer=old_answer, condition="full_question_last")
    empty = build_prompt(processor, new_question=PLACEHOLDER,
                         old_question=old_question, reasoning="",
                         old_answer=old_answer, condition="no_memory")
    return prompt_tokens(processor, full) - prompt_tokens(processor, empty)


def materialize(args, source_dir: Path, old_dir: Path, output: Path,
                config: dict, cases: list[dict]) -> None:
    processor = load_processor(require_model(args, config))
    for rank, case in enumerate(cases, 1):
        destination = output / "cases" / case["id"] / "memory.json"
        if destination.is_file():
            continue
        source_path = source_dir / "sources" / case["id"] / "source.json"
        old_path = old_dir / "cases" / case["id"] / "memory.json"
        if (file_digest(source_path) != case["source_sha256"] or
                file_digest(old_path) != case["old_memory_sha256"]):
            raise RuntimeError(f"Source or old memory hash changed: {case['id']}")
        source, old = load_json(source_path), load_json(old_path)
        started = time.perf_counter()
        selected = select_without_links(processor, old["old_question"],
                                        source["reasoning"], old["old_answer"],
                                        incremental_tokens, BUDGET)
        if selected["incremental_memory_tokens"] > BUDGET:
            raise RuntimeError(f"No-link memory exceeds budget: {case['id']}")
        coverage = [any(contains_answer(selected["memory_text"], alias)
                        for alias in fact_answers(fact)) for fact in case["facts"]]
        prior_text = old_text(old)
        old_coverage = [any(contains_answer(prior_text, alias)
                            for alias in fact_answers(fact)) for fact in case["facts"]]
        freeze_json(destination, {
            "id": case["id"], "source_sha256": case["source_sha256"],
            "old_memory_sha256": case["old_memory_sha256"],
            "old_question": old["old_question"], "old_answer": old["old_answer"],
            **selected, "old_memory_text_sha256": digest(prior_text),
            "old_memory_tokens": (old.get("incremental_memory_tokens") or
                                  old.get("incremental_tokens", {}).get(OLD_CONDITION)),
            "old_antecedent_links": old_links(old),
            "changed_from_old": selected["memory_text"] != prior_text,
            "fact_string_coverage_for_audit_only": coverage,
            "old_fact_string_coverage_for_audit_only": old_coverage,
            "compression_seconds": time.perf_counter() - started,
        })
        print(f"no-link {args.cohort} {rank}/{len(cases)} {case['id']}: "
              f"{selected['incremental_memory_tokens']} tokens, "
              f"changed={selected['memory_text'] != prior_text}", flush=True)


def score(args, old_dir: Path, output: Path, config: dict,
          cases: list[dict]) -> None:
    if (args.max_input_tokens != config["reader_max_input_tokens"] or
            args.max_answer_tokens != config["reader_max_answer_tokens"]):
        raise RuntimeError("Reader token limits differ from frozen preparation")
    for case in cases:
        if not (output / "cases" / case["id"] / "memory.json").is_file():
            raise RuntimeError("Materialize all no-link memories before scoring")
    model_path = require_model(args, config)
    processor = load_processor(model_path)
    model = load_model(model_path)
    deadline = time.monotonic() + args.max_runtime_hours * 3600
    for case in cases:
        memory = load_json(output / "cases" / case["id"] / "memory.json")
        if memory["source_sha256"] != case["source_sha256"]:
            raise RuntimeError(f"Wrong memory source: {case['id']}")
        for fact in case["facts"]:
            destination = output / "facts" / fact["fact_id"] / f"{CONDITION}.json"
            if destination.is_file() and not (args.retry_errors and
                                              load_json(destination)["status"] == "error"):
                continue
            if time.monotonic() >= deadline:
                print("Runtime allowance reached between facts; rerun to resume.")
                return
            try:
                no_prompt = build_prompt(processor, new_question=fact["question"],
                                         old_question=memory["old_question"], reasoning="",
                                         old_answer=memory["old_answer"],
                                         condition="no_memory")
                prompt = build_prompt(processor, new_question=fact["question"],
                                      old_question=memory["old_question"],
                                      reasoning=memory["memory_text"],
                                      old_answer=memory["old_answer"],
                                      condition="full_question_last")
                actual_extra = prompt_tokens(processor, prompt) - prompt_tokens(processor, no_prompt)
                if actual_extra > BUDGET:
                    raise RuntimeError(f"Real future-question budget exceeded: {actual_extra}")
                inference = generate_text(model, processor, prompt,
                                          max_input=args.max_input_tokens,
                                          max_new=args.max_answer_tokens)
                prediction, closed = parse_short_answer(inference["decoded"])
                em, f1 = answer_scores(prediction, fact_answers(fact))
                row = {"status": "ok", "case_id": case["id"],
                       "fact_id": fact["fact_id"], "kind": fact_kind(fact),
                       "condition": CONDITION, "prediction": prediction,
                       "em": em, "f1": f1, "closed_answer_tag": closed,
                       "incremental_memory_tokens": actual_extra,
                       "memory_text_sha256": digest(memory["memory_text"]),
                       "source_sha256": case["source_sha256"], **inference}
            except Exception as exc:
                row = {"status": "error", "case_id": case["id"],
                       "fact_id": fact["fact_id"], "condition": CONDITION,
                       "source_sha256": case["source_sha256"],
                       "error": repr(exc), "traceback": traceback.format_exc()}
            atomic_json(row, destination)
            print(f"no-link read {fact['fact_id']}: {row['status']} "
                  f"EM={row.get('em')}", flush=True)
            if row["status"] == "error":
                raise RuntimeError(f"Readback failed; inspect {destination}")
            gc.collect()
    report(args, old_dir, output, cases)


def component_interval(cases: list[dict], differences: dict[str, float],
                       draws: int = 5000) -> list[float]:
    parent = {case["id"]: case["id"] for case in cases}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    qa_cases = defaultdict(set)
    for case in cases:
        for fact in case["facts"]:
            key = (re.sub(r"\s+", " ", fact["question"].strip().lower().rstrip(" ?.!")),
                   normalize_answer(fact["answer"]))
            qa_cases[key].add(case["id"])
    for members in qa_cases.values():
        ordered = sorted(members)
        for member in ordered[1:]:
            parent[find(member)] = find(ordered[0])
    groups = defaultdict(list)
    for case in cases:
        for fact in case["facts"]:
            if fact["fact_id"] in differences:
                groups[find(case["id"])].append(fact["fact_id"])
    components = list(groups.values())
    rng = random.Random(20261010)
    samples = []
    for _ in range(draws):
        chosen = [components[rng.randrange(len(components))] for _ in components]
        samples.append(sum(differences[fid] for group in chosen for fid in group) /
                       sum(len(group) for group in chosen))
    samples.sort()
    return [samples[int(0.025 * draws)], samples[int(0.975 * draws)]]


def report(args, old_dir: Path, output: Path, cases: list[dict]) -> dict:
    rows, old_rows, missing = {}, {}, []
    for case in cases:
        memory_path = output / "cases" / case["id"] / "memory.json"
        if not memory_path.is_file():
            missing.append(str(memory_path))
            continue
        memory = load_json(memory_path)
        if (memory["old_memory_sha256"] != case["old_memory_sha256"] or
                memory["source_sha256"] != case["source_sha256"]):
            raise RuntimeError(f"Memory input identity differs: {case['id']}")
        for fact in case["facts"]:
            fid = fact["fact_id"]
            new_path = output / "facts" / fid / f"{CONDITION}.json"
            prior_path = old_result_path(old_dir, fid)
            if not new_path.is_file():
                missing.append(str(new_path))
                continue
            if file_digest(prior_path) != case["old_fact_sha256"][fid]:
                raise RuntimeError(f"Old fact result changed: {fid}")
            new, prior = load_json(new_path), load_json(prior_path)
            if (new.get("status") != "ok" or new.get("fact_id") != fid or
                    new.get("source_sha256") != case["source_sha256"] or
                    new.get("memory_text_sha256") != digest(memory["memory_text"]) or
                    prior.get("memory_text_sha256") != memory["old_memory_text_sha256"] or
                    new.get("incremental_memory_tokens", BUDGET + 1) > BUDGET):
                missing.append(str(new_path))
                continue
            rows[fid], old_rows[fid] = new, prior
    all_done = not missing and len(rows) == sum(len(c["facts"]) for c in cases)
    if all_done:
        for case in cases:
            first, second = (rows[f["fact_id"]] for f in case["facts"])
            if (first["memory_text_sha256"] != second["memory_text_sha256"] or
                    first["incremental_memory_tokens"] != second["incremental_memory_tokens"]):
                raise RuntimeError(f"Two future questions used different memories: {case['id']}")
    paired = {}
    for kind in sorted({fact_kind(f) for c in cases for f in c["facts"]}):
        selected = [(c, f) for c in cases for f in c["facts"] if fact_kind(f) == kind
                    and f["fact_id"] in rows]
        if not selected:
            continue
        new_correct = sum(rows[f["fact_id"]]["em"] for _, f in selected)
        old_correct = sum(old_rows[f["fact_id"]]["em"] for _, f in selected)
        entry = {"scored": len(selected), "new_em": new_correct / len(selected),
                 "old_em": old_correct / len(selected),
                 "new_f1": statistics.mean(rows[f["fact_id"]]["f1"] for _, f in selected),
                 "old_f1": statistics.mean(old_rows[f["fact_id"]]["f1"] for _, f in selected),
                 "new_mean_tokens": statistics.mean(rows[f["fact_id"]]["incremental_memory_tokens"]
                                               for _, f in selected),
                 "old_mean_tokens": statistics.mean(old_rows[f["fact_id"]]["incremental_memory_tokens"]
                                               for _, f in selected)}
        if all_done:
            differences = {f["fact_id"]: rows[f["fact_id"]]["em"] - old_rows[f["fact_id"]]["em"]
                           for _, f in selected}
            pairs = [(rows[f["fact_id"]]["em"], old_rows[f["fact_id"]]["em"])
                     for _, f in selected]
            entry.update({"em_difference": sum(differences.values()) / len(differences),
                          "wins": sum(delta > 0 for delta in differences.values()),
                          "losses": sum(delta < 0 for delta in differences.values()),
                          "ties": sum(delta == 0 for delta in differences.values()),
                          "case_cluster_bootstrap_95": paired_interval(pairs),
                          "shared_fact_component_bootstrap_95": component_interval(cases, differences)})
        paired[kind] = entry
    if all_done:
        all_differences = {fid: rows[fid]["em"] - old_rows[fid]["em"] for fid in rows}
        case_pairs = []
        for case in cases:
            ids = [fact["fact_id"] for fact in case["facts"]]
            case_pairs.append((statistics.mean(rows[fid]["em"] for fid in ids),
                               statistics.mean(old_rows[fid]["em"] for fid in ids)))
        paired["overall"] = {
            "scored": len(rows),
            "new_em": statistics.mean(row["em"] for row in rows.values()),
            "old_em": statistics.mean(row["em"] for row in old_rows.values()),
            "em_difference": statistics.mean(all_differences.values()),
            "wins": sum(delta > 0 for delta in all_differences.values()),
            "losses": sum(delta < 0 for delta in all_differences.values()),
            "ties": sum(delta == 0 for delta in all_differences.values()),
            "case_cluster_bootstrap_95": paired_interval(case_pairs),
            "shared_fact_component_bootstrap_95": component_interval(cases, all_differences),
        }
    memories = [load_json(output / "cases" / c["id"] / "memory.json")
                for c in cases if (output / "cases" / c["id"] / "memory.json").is_file()]
    new_coverage = sum(sum(m["fact_string_coverage_for_audit_only"]) for m in memories)
    old_coverage = sum(sum(m["old_fact_string_coverage_for_audit_only"]) for m in memories)
    old_linked_cases = sum(bool(m["old_antecedent_links"]) for m in memories)
    intervention = {"materialized_cases": len(memories),
                    "old_linked_cases": old_linked_cases,
                    "changed_memory_cases": sum(m["changed_from_old"] for m in memories),
                    "changed_without_old_link_cases": sum(
                        m["changed_from_old"] and not m["old_antecedent_links"] for m in memories),
                    "mean_new_tokens": statistics.mean(
                        m["incremental_memory_tokens"] for m in memories) if memories else None,
                    "mean_old_tokens": statistics.mean(
                        m["old_memory_tokens"] for m in memories) if memories else None,
                    "new_fact_string_coverage": new_coverage,
                    "old_fact_string_coverage": old_coverage,
                    "mean_new_compression_seconds": statistics.mean(
                        m["compression_seconds"] for m in memories) if memories else None}
    if all_done:
        for linked in (True, False):
            subset = [c for c, m in zip(cases, memories)
                      if bool(m["old_antecedent_links"]) == linked]
            fact_ids = [f["fact_id"] for c in subset for f in c["facts"]]
            intervention[f"old_linked_{str(linked).lower()}"] = {
                "cases": len(subset), "facts": len(fact_ids),
                "new_correct": sum(rows[fid]["em"] for fid in fact_ids),
                "old_correct": sum(old_rows[fid]["em"] for fid in fact_ids)}
    result = {"version": VERSION, "cohort": args.cohort,
              "all_scored": all_done, "cases": len(cases),
              "facts": sum(len(c["facts"]) for c in cases),
              "finished": len(rows), "missing_or_error": missing,
              "budget": BUDGET, "paired_by_kind": paired,
              "intervention": intervention,
              "scope": "Single-variable link ablation on previously viewed MuSiQue-dev or 2Wiki-dev source traces; descriptive mechanism diagnostic only."}
    atomic_json(result, output / "final_report.json")
    print(f"No-link {args.cohort}: {len(rows)}/{result['facts']} scored; "
          f"all_done={all_done}")
    return result


def main(argv=None) -> None:
    args = parse_args(argv)
    source_dir, old_dir, output = paths_for(args)
    with RunLock(output):
        if args.stage == "prepare":
            prepare(args, source_dir, old_dir, output)
            return
        config, cases = frozen(args, source_dir, old_dir, output)
        if args.stage == "materialize":
            materialize(args, source_dir, old_dir, output, config, cases)
        elif args.stage == "score":
            score(args, old_dir, output, config, cases)
        else:
            report(args, old_dir, output, cases)


if __name__ == "__main__":
    main()
