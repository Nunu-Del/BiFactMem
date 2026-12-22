from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.posthoc_cot_compression.io_utils import (
    PROJECT_ROOT, RunLock, atomic_json, digest, file_digest, freeze_json, load_json,
)
from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
from experiments.posthoc_cot_compression.model_io import load_processor, model_files_identity
from experiments.posthoc_cot_compression.musique_preflight.protocol import (
    answer_scores, contains_answer, parse_source_completion,
)
from experiments.posthoc_cot_compression.wiki_comparison_source import source_run


HERE = Path(__file__).resolve().parent
VERSION = "processor_verified_wiki_comparison_source_readiness_v1"
SOURCE = source_run.OUTPUT
OUTPUT = PROJECT_ROOT / "outputs/posthoc_cot_compression/wiki_comparison_readiness_dev_v1"
MIN_REASONING = 128
FUTURE_BUDGETS = (128, 247)


def parse_source_v2(raw: str) -> tuple[str, str] | None:
    original = parse_source_completion(raw)
    if original is not None:
        return original
    text = raw.strip()
    if text.startswith("<think>"):
        text = text[len("<think>"):]
    marker = "</think><answer>"
    if text.count(marker) != 1:
        return None
    reasoning, tail = text.split(marker, 1)
    match = re.fullmatch(r"([^<>\n]{1,160})</think><\|user\|>\s*", tail)
    if not match or not reasoning.strip() or not match.group(1).strip():
        return None
    return reasoning.strip(), match.group(1).strip()


def code_identity() -> dict[str, str]:
    deps = [PROJECT_ROOT / "experiments/posthoc_cot_compression" / name for name in (
        "wiki_comparison_source/source_run.py", "wiki_comparison_source/selection.py",
        "musique_preflight/protocol.py", "link_ablation/run_ablation.py",
        "musique_prompt_repair/run_prompt_repair.py", "model_io.py", "io_utils.py")]
    paths = [p for p in HERE.glob("*.py") if not p.name.startswith("test_")] + deps
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p) for p in sorted(set(paths))}


def prepare(output: Path):
    source_config, sources, evaluations = source_run.frozen(SOURCE)
    parent_audit = load_json(SOURCE / "source_audit.json")
    if (parent_audit["audited"] != 300 or not parent_audit["ready_for_source_relation_review"] or
            parent_audit["ready_for_readback"]):
        raise ValueError("Require complete source-only 300-case frozen audit")
    inputs = [SOURCE / name for name in (
        "run_config.json", "source_inputs.json", "evaluation_manifest.json",
        "source_audit.json", "automatic_string_manifest.json")]
    inputs += [source_run.source_path(SOURCE, item) for item in sources]
    config = {"version": VERSION, "cases": len(sources),
              "minimum_reasoning_tokens": MIN_REASONING,
              "future_reader_budgets_under_consideration": list(FUTURE_BUDGETS),
              "model_identity": source_config["model_identity"],
              "code_identity": code_identity(),
              "input_hashes": {p.relative_to(PROJECT_ROOT).as_posix(): file_digest(p)
                               for p in inputs},
              "future_labels_used_after_source_generation_only": True,
              "scope": "Development readiness audit only: conservative source suffix parser, "
                       "processor-verified reasoning length and full-memory incremental tokens. "
                       "No compression or reader evaluation is authorized by this file."}
    if len(sources) != 300 or len(evaluations) != 300:
        raise ValueError("Source queue size changed")
    freeze_json(output / "run_config.json", config)
    print("Frozen CPU readiness check for 300 two-fact source CoTs", flush=True)
    return config, sources, evaluations


def frozen(output: Path):
    config = load_json(output / "run_config.json")
    if (config["version"] != VERSION or config["code_identity"] != code_identity() or
            config["minimum_reasoning_tokens"] != MIN_REASONING or config["cases"] != 300):
        raise ValueError("Readiness code or frozen settings changed")
    for relative, expected in config["input_hashes"].items():
        if file_digest(PROJECT_ROOT / relative) != expected:
            raise ValueError(f"Readiness input changed: {relative}")
    source_config, sources, evaluations = source_run.frozen(SOURCE)
    if source_config["model_identity"] != config["model_identity"]:
        raise ValueError("Source model identity differs")
    return config, sources, evaluations


def materialize(output: Path, config: dict, sources: list[dict], evaluations: list[dict], processor):
    rows = []
    for item, gold in zip(sources, evaluations):
        path = source_run.source_path(SOURCE, item)
        saved = load_json(path)
        if saved["source_input_sha256"] != digest(item) or saved["status"] != "ok":
            raise ValueError("Source identity or status differs")
        primary = parse_source_completion(saved["decoded"])
        if bool(primary) != bool(saved["complete"]):
            raise ValueError("Old primary source completion changed")
        parsed = parse_source_v2(saved["decoded"])
        if parsed:
            reasoning, old_answer = parsed
            reasoning_tokens = len(processor.tokenizer(
                reasoning, add_special_tokens=False)["input_ids"])
            if primary and reasoning_tokens != saved["reasoning_tokens"]:
                raise ValueError("Real processor differs from saved source token count")
            full_incremental = incremental_tokens(processor, item["question"], reasoning,
                                                   old_answer)
            target_coverage = [any(contains_answer(reasoning, alias)
                                   for alias in (fact.get("answer_aliases") or [fact["answer"]]))
                               for fact in gold["facts"]]
            old_answer_em = answer_scores(old_answer,
                               [gold["original_answer"], *gold["original_answer_aliases"]])[0]
        else:
            reasoning_tokens, full_incremental, target_coverage, old_answer_em = (
                0, None, [False, False], 0.0)
        candidate = bool(parsed and reasoning_tokens >= MIN_REASONING and all(target_coverage))
        rows.append({"id": item["id"], "relation_stratum": item["relation_stratum"],
                     "source_path": path.relative_to(PROJECT_ROOT).as_posix(),
                     "source_sha256": file_digest(path),
                     "old_primary_complete": bool(primary),
                     "suffix_recovered": primary is None and parsed is not None,
                     "recovered_complete": bool(parsed),
                     "real_reasoning_tokens": reasoning_tokens,
                     "full_memory_incremental_tokens_placeholder": full_incremental,
                     "full_memory_exceeds_128": full_incremental > 128 if parsed else False,
                     "full_memory_exceeds_247": full_incremental > 247 if parsed else False,
                     "target_strings_present": target_coverage,
                     "old_answer_em": old_answer_em,
                     "candidate_for_source_review": candidate,
                     "source_reasoning_sha256": digest(parsed[0]) if parsed else None,
                     "source_answer_sha256": digest(parsed[1]) if parsed else None})
    counts = Counter()
    by_relation = defaultdict(Counter)
    for row in rows:
        relation = row["relation_stratum"]
        for key in ("recovered_complete", "suffix_recovered", "candidate_for_source_review",
                    "full_memory_exceeds_128", "full_memory_exceeds_247"):
            counts[key] += bool(row[key])
            by_relation[relation][key] += bool(row[key])
    result = {"version": VERSION, "cases": len(rows),
              "summary": dict(counts),
              "by_relation": {r: dict(c) for r, c in by_relation.items()},
              "rows": rows,
              "real_processor_used_without_gpu_weights": True,
              "future_labels_used_only_for_post_source_audit": True,
              "ready_for_readback": False,
              "note": "Candidate status is lexical and length based. Independent source relation review and a future reader protocol are still required."}
    atomic_json(result, output / "source_readiness_audit.json")
    candidates = [{"id": row["id"], "relation_stratum": row["relation_stratum"],
                   "source_path": row["source_path"], "source_sha256": row["source_sha256"],
                   "source_reasoning_sha256": row["source_reasoning_sha256"],
                   "source_answer_sha256": row["source_answer_sha256"],
                   "real_reasoning_tokens": row["real_reasoning_tokens"],
                   "full_memory_incremental_tokens_placeholder": row[
                       "full_memory_incremental_tokens_placeholder"]}
                  for row in rows if row["candidate_for_source_review"]]
    freeze_json(output / "source_review_candidates.json", {
        "version": VERSION, "candidates": candidates,
        "source_readiness_audit_sha256": file_digest(output / "source_readiness_audit.json"),
        "not_semantically_reviewed": True})
    print(json.dumps({"cases": len(rows), "summary": result["summary"],
                      "by_relation": result["by_relation"]}, ensure_ascii=False), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="CPU-only 2Wiki source readiness and real-token audit")
    parser.add_argument("stage", choices=("prepare", "materialize"))
    parser.add_argument("--output_dir", default=str(OUTPUT))
    parser.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    args = parser.parse_args(argv)
    output = Path(args.output_dir).expanduser()
    output = output.resolve() if output.is_absolute() else (PROJECT_ROOT / output).resolve()
    if not output.name.startswith("wiki_comparison_readiness_"):
        parser.error("Use an independent wiki_comparison_readiness_* output directory")
    with RunLock(output):
        if (output / "run_config.json").exists():
            config, sources, evaluations = frozen(output)
        else:
            config, sources, evaluations = prepare(output)
        if args.stage == "prepare":
            return
        model_path = Path(args.model_path).expanduser().resolve()
        if model_files_identity(model_path) != config["model_identity"]:
            raise ValueError("Require the identical frozen VTC-R1-Glyph model and path")
        processor = load_processor(model_path)
        materialize(output, config, sources, evaluations, processor)


if __name__ == "__main__":
    main()
