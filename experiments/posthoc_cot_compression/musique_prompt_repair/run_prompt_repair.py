from __future__ import annotations

import argparse
import gc
import os
import re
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
    answer_scores, normalize_answer,
)
from experiments.posthoc_cot_compression.musique_preflight.run_preflight import (
    generate_text, paired_interval,
)


HERE = Path(__file__).resolve().parent
VERSION = "musique_question_last_text_repair_v1"
CONDITIONS = ("no_memory", "full_question_last", "reasoning_question_last")


def absolute(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Question-last text readback on the frozen 54 MuSiQue CoTs")
    p.add_argument("stage", choices=("prepare", "score", "report"))
    p.add_argument("--source_dir", default="outputs/posthoc_cot_compression/musique_preflight_v1")
    p.add_argument("--old_text_dir", default="outputs/posthoc_cot_compression/musique_text_diagnostic_v1")
    p.add_argument("--output_dir", default="outputs/posthoc_cot_compression/musique_prompt_repair_v1")
    p.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    p.add_argument("--max_input_tokens", type=int, default=8192)
    p.add_argument("--max_answer_tokens", type=int, default=64)
    p.add_argument("--max_runtime_hours", type=float, default=2.0)
    p.add_argument("--retry_errors", action="store_true")
    args = p.parse_args(argv)
    if args.max_input_tokens <= 0 or args.max_answer_tokens <= 0 or args.max_runtime_hours <= 0:
        p.error("Token and runtime limits must be positive")
    if len({absolute(args.source_dir), absolute(args.old_text_dir), absolute(args.output_dir)}) != 3:
        p.error("Input and output directories must differ")
    return args


def code_hash() -> str:
    return digest({p.name: file_digest(p) for p in HERE.glob("*.py")})


def prepare(source_dir: Path, old_text_dir: Path, output: Path) -> None:
    old = load_json(old_text_dir / "eligible_manifest.json")
    old_report = load_json(old_text_dir / "text_report.json")
    if len(old["eligible"]) != 54 or not old_report["all_scored"]:
        raise RuntimeError("Require the completed 54-case text diagnostic")
    source_inputs = {x["id"]: x for x in load_json(source_dir / "source_inputs.json")}
    for case in old["eligible"]:
        path = source_dir / "sources" / case["id"] / "source.json"
        if file_digest(path) != case["source_sha256"] or case["id"] not in source_inputs:
            raise RuntimeError(f"Frozen source changed: {case['id']}")
    config = {"version": VERSION, "conditions": list(CONDITIONS),
              "model_identity": load_json(source_dir / "model_identity.json"),
              "model_identity_sha256": file_digest(source_dir / "model_identity.json"),
              "source_inputs_sha256": file_digest(source_dir / "source_inputs.json"),
              "old_eligible_sha256": file_digest(old_text_dir / "eligible_manifest.json"),
              "old_text_report_sha256": file_digest(old_text_dir / "text_report.json"),
              "code_hash": code_hash(),
              "reader_protocol": "Past record before current question; compare explicit past final answer vs no explicit past final answer; one parser for all three conditions.",
              "scope": "Exploratory prompt repair after viewing prior text outputs; not an independent validation or image result."}
    freeze_json(output / "run_config.json", config)
    freeze_json(output / "eligible_manifest.json", old)
    print(f"Frozen {len(old['eligible'])} cases, {old['facts']} facts, "
          f"{len(CONDITIONS) * old['facts']} new text conditions")


def frozen(source_dir: Path, old_text_dir: Path, output: Path) -> tuple[dict, list[dict]]:
    config = load_json(output / "run_config.json")
    held = load_json(output / "eligible_manifest.json")
    if config["version"] != VERSION or config["code_hash"] != code_hash():
        raise RuntimeError("Prompt-repair code differs from frozen version")
    for directory, filename, key in (
        (source_dir, "model_identity.json", "model_identity_sha256"),
        (source_dir, "source_inputs.json", "source_inputs_sha256"),
        (old_text_dir, "eligible_manifest.json", "old_eligible_sha256"),
        (old_text_dir, "text_report.json", "old_text_report_sha256"),
    ):
        if file_digest(directory / filename) != config[key]:
            raise RuntimeError(f"Frozen input changed: {directory / filename}")
    if held != load_json(old_text_dir / "eligible_manifest.json"):
        raise RuntimeError("Eligible fact positions changed")
    return config, held["eligible"]


def build_prompt(processor, *, new_question: str, old_question: str,
                 reasoning: str, old_answer: str, condition: str) -> str:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    system = (
        "You are answering a NEW factual question about a completed past task. "
        "The past task's final answer belongs to that past task and may differ from the new answer. "
        "Use the past reasoning as evidence when available. "
        "Answer the NEW question only with one short entity, date, number, or phrase. "
        "Finish with </answer>."
    )
    if condition == "no_memory":
        user = "NEW QUESTION:\n" + new_question + "\n\nAnswer to NEW QUESTION:"
    else:
        user = ("PAST RECORD BEGIN\n"
                f"Past question: {old_question}\n"
                f"Past reasoning:\n{reasoning}\n")
        if condition == "full_question_last":
            user += f"Past final answer: {old_answer}\n"
        user += ("PAST RECORD END\n\n"
                 "NEW QUESTION (answer this, using any relevant fact in the past reasoning):\n"
                 + new_question + "\n\nAnswer to NEW QUESTION:")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": user}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt.rstrip().endswith("<think>"):
        prompt = prompt.rstrip() + "</think>"
    return prompt + "<answer>"


def parse_short_answer(raw: str) -> tuple[str, bool]:
    closed = "</answer>" in raw
    text = re.split(r"</answer>|</think>|<\|", raw, maxsplit=1)[0].strip()
    if text.startswith("<answer>"):
        text = text[len("<answer>"):].strip()
    # A malformed prefix or multiple lines is not a short factual answer.
    if not text or "<" in text or "\n" in text or len(text) > 160:
        return "", closed
    return text, closed


def score(args, source_dir: Path, output: Path, config: dict, cases: list[dict]) -> None:
    model_path = absolute(args.model_path)
    if model_files_identity(model_path) != config["model_identity"]:
        raise RuntimeError("Use the same frozen VTC-R1-Glyph model")
    source_inputs = {x["id"]: x for x in load_json(source_dir / "source_inputs.json")}
    processor = load_processor(model_path)
    model = load_model(model_path)
    deadline = time.monotonic() + args.max_runtime_hours * 3600
    for case in cases:
        path = source_dir / "sources" / case["id"] / "source.json"
        if file_digest(path) != case["source_sha256"]:
            raise RuntimeError(f"Frozen CoT changed: {case['id']}")
        source = load_json(path)
        old_question = source_inputs[case["id"]]["question"]
        for fact in case["facts"]:
            for condition in CONDITIONS:
                result_path = output / "facts" / fact["fact_id"] / f"{condition}.json"
                if result_path.is_file() and not (args.retry_errors and load_json(result_path)["status"] == "error"):
                    continue
                if time.monotonic() >= deadline:
                    print("Runtime allowance reached between facts; rerun to resume.")
                    return
                try:
                    prompt = build_prompt(processor, new_question=fact["question"],
                                          old_question=old_question, reasoning=source["reasoning"],
                                          old_answer=source["answer"], condition=condition)
                    inference = generate_text(model, processor, prompt,
                                              max_input=args.max_input_tokens,
                                              max_new=args.max_answer_tokens)
                    prediction, closed = parse_short_answer(inference["decoded"])
                    em, f1 = answer_scores(prediction, [fact["answer"]])
                    copy_old = bool(prediction and normalize_answer(prediction) ==
                                    normalize_answer(source["answer"]))
                    row = {"status": "ok", "case_id": case["id"], "fact_id": fact["fact_id"],
                           "condition": condition, "prediction": prediction,
                           "closed_answer_tag": closed, "em": em, "f1": f1,
                           "copies_past_final_answer": copy_old,
                           "source_sha256": case["source_sha256"], **inference}
                except Exception as exc:
                    row = {"status": "error", "case_id": case["id"], "fact_id": fact["fact_id"],
                           "condition": condition, "error": repr(exc),
                           "traceback": traceback.format_exc(),
                           "source_sha256": case["source_sha256"]}
                atomic_json(row, result_path)
                print(f"prompt {fact['fact_id']} {condition}: {row['status']} EM={row.get('em')}",
                      flush=True)
                if row["status"] == "error":
                    raise RuntimeError(f"Prompt scoring failed; inspect {result_path}")
                gc.collect()
    write_report(output, cases)


def write_report(output: Path, cases: list[dict]) -> dict:
    case_results = {}
    missing_or_error = []
    for case in cases:
        pairs = []
        for fact in case["facts"]:
            item = {}
            for condition in CONDITIONS:
                path = output / "facts" / fact["fact_id"] / f"{condition}.json"
                if not path.is_file():
                    missing_or_error.append(str(path))
                    continue
                row = load_json(path)
                if row["status"] != "ok" or row["source_sha256"] != case["source_sha256"]:
                    missing_or_error.append(str(path))
                    continue
                item[condition] = row
            if len(item) == len(CONDITIONS):
                pairs.append(item)
        if len(pairs) == 2:
            case_results[case["id"]] = pairs
    all_done = len(case_results) == len(cases) and not missing_or_error
    variants = {}
    for condition in CONDITIONS:
        rows = [item[condition] for group in case_results.values() for item in group]
        variants[condition] = {"planned": 2 * len(cases), "scored": len(rows),
                               "em": sum(x["em"] for x in rows) / len(rows) if rows else None,
                               "f1": sum(x["f1"] for x in rows) / len(rows) if rows else None,
                               "closed_answer_tags": sum(x["closed_answer_tag"] for x in rows),
                               "copies_past_final_answer": sum(x["copies_past_final_answer"] for x in rows),
                               "mean_prompt_tokens": sum(x["prompt_tokens"] for x in rows) / len(rows)
                               if rows else None}
    paired = {}
    if all_done:
        for left, right in (("full_question_last", "no_memory"),
                            ("reasoning_question_last", "no_memory"),
                            ("full_question_last", "reasoning_question_last")):
            per_case = [(sum(x[left]["em"] for x in case_results[c["id"]]) / 2,
                         sum(x[right]["em"] for x in case_results[c["id"]]) / 2)
                        for c in cases]
            paired[f"{left}_minus_{right}"] = {
                "em_difference": variants[left]["em"] - variants[right]["em"],
                "case_cluster_bootstrap_95": paired_interval(per_case),
            }
    report = {"version": VERSION, "all_scored": all_done,
              "planned_units": len(cases) * 2 * len(CONDITIONS),
              "completed_cases": len(case_results), "missing_or_error": missing_or_error,
              "variants": variants, "paired": paired,
              "scope": "Prompt-format diagnostic on already viewed development CoTs; no image test and no independent validation."}
    atomic_json(report, output / "final_report.json")
    print(f"Prompt repair: {len(case_results)}/{len(cases)} cases complete; "
          f"EM={variants['no_memory']['em']} / {variants['full_question_last']['em']} / "
          f"{variants['reasoning_question_last']['em']}")
    return report


def main(argv=None) -> None:
    args = parse_args(argv)
    source_dir, old_text_dir, output = (absolute(args.source_dir), absolute(args.old_text_dir),
                                        absolute(args.output_dir))
    with RunLock(output):
        if args.stage == "prepare":
            prepare(source_dir, old_text_dir, output)
            return
        config, cases = frozen(source_dir, old_text_dir, output)
        if args.stage == "score":
            score(args, source_dir, output, config, cases)
        else:
            write_report(output, cases)


if __name__ == "__main__":
    main()
