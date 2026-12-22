from __future__ import annotations

import argparse
import gc
import json
import os
import random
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
    FIRST_BATCH, FULL_BATCH, MIN_COVERED_CASES, MIN_TEXT_LIFT, SEED,
    answer_scores, contains_answer, freeze_rows, parse_source_completion, source_eligibility,
)


HERE = Path(__file__).resolve().parent
VERSION = "musique_posthoc_text_preflight_v1"
CONDITIONS = ("no_memory", "full_text")


def absolute(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def args_parser(argv=None):
    p = argparse.ArgumentParser(description="Frozen MuSiQue post-hoc CoT preflight")
    p.add_argument("stage", choices=("prepare", "generate", "audit", "score", "report"))
    p.add_argument("--data", default="evaluation/data/musique/musique_ans_v1.0_train.jsonl")
    p.add_argument("--output_dir", default="outputs/posthoc_cot_compression/musique_preflight_v1")
    p.add_argument("--model_path", default=os.environ.get(
        "VTC_MODEL_PATH", str(PROJECT_ROOT.parent / "models/VTC-R1-Glyph")))
    p.add_argument("--batch", type=int, choices=(FIRST_BATCH, FULL_BATCH), default=FIRST_BATCH)
    p.add_argument("--max_input_tokens", type=int, default=8192)
    p.add_argument("--max_source_tokens", type=int, default=2048)
    p.add_argument("--max_answer_tokens", type=int, default=64)
    p.add_argument("--max_runtime_hours", type=float, default=2.0)
    p.add_argument("--retry_errors", action="store_true")
    args = p.parse_args(argv)
    if args.max_input_tokens < 1 or args.max_source_tokens < 1 or args.max_answer_tokens < 1:
        p.error("Token limits must be positive")
    if args.max_runtime_hours <= 0:
        p.error("max_runtime_hours must be positive")
    return args


def code_identity() -> dict:
    return {p.name: file_digest(p) for p in sorted(HERE.glob("*.py"))
            if not p.name.startswith("test_")}


def prepare(args, output: Path) -> None:
    dataset = absolute(args.data)
    if not dataset.is_file():
        raise FileNotFoundError(f"MuSiQue-Ans train JSONL missing: {dataset}")
    rows = []
    with dataset.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if len(row.get("question_decomposition") or []) in (3, 4):
                    rows.append(row)
    sources, evaluation, selection = freeze_rows(rows)
    config = {"version": VERSION, "seed": SEED, "first_batch": FIRST_BATCH,
              "full_batch": FULL_BATCH, "minimum_covered_cases": MIN_COVERED_CASES,
              "minimum_text_lift": MIN_TEXT_LIFT,
              "source_data": str(dataset), "source_data_sha256": file_digest(dataset),
              "source_data_bytes": dataset.stat().st_size, "code_hashes": code_identity(),
              "selection": selection,
              "protocol": "Source generation receives only source_inputs.json: original question and all unlabeled paragraphs. Gold decomposition and future questions remain in evaluation_manifest.json."}
    freeze_json(output / "run_config.json", config)
    freeze_json(output / "source_inputs.json", sources)
    freeze_json(output / "evaluation_manifest.json", evaluation)
    print(f"Frozen {len(sources)} source questions, 2 future facts each; "
          f"first {FIRST_BATCH} balanced across 3/4 hops.")
    print(f"Data SHA256: {config['source_data_sha256']}")


def frozen(output: Path) -> tuple[dict, list[dict], list[dict]]:
    config = load_json(output / "run_config.json")
    if config["version"] != VERSION or config["code_hashes"] != code_identity():
        raise RuntimeError("Experiment code differs from frozen preparation; use a new output directory")
    sources = load_json(output / "source_inputs.json")
    evaluation = load_json(output / "evaluation_manifest.json")
    if len(sources) != FULL_BATCH or len(evaluation) != FULL_BATCH:
        raise ValueError("Frozen input list is incomplete")
    if [x["id"] for x in sources] != [x["id"] for x in evaluation]:
        raise ValueError("Source/evaluation order differs")
    return config, sources, evaluation


def runtime_identity(output: Path, model_path: Path) -> None:
    identity = model_files_identity(model_path)
    freeze_json(output / "model_identity.json", identity)


def source_prompt(processor, item: dict) -> tuple[str, int]:
    paragraphs = "\n".join(
        f"[{p['idx']}] {p['title']}: {p['paragraph_text']}" for p in item["paragraphs"])
    messages = [
        {"role": "system", "content": [{"type": "text", "text":
            "Answer the question using the supplied paragraphs. Work through the needed links "
            "and cite paragraph numbers in your reasoning. Finish with exactly "
            "<think>reasoning</think><answer>short answer</answer>."}]},
        {"role": "user", "content": [{"type": "text", "text":
            f"Question: {item['question']}\n\nParagraphs:\n{paragraphs}"}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not prompt.rstrip().endswith("<think>"):
        prompt += "<think>"
    return prompt, len(processor(text=[prompt], return_tensors="pt")["input_ids"][0])


def reader_prompt(processor, question: str, memory: str | None) -> str:
    content = f"Current question: {question}"
    if memory is not None:
        content += "\n\nSaved memory:\n" + memory
    content += "\n\nAnswer the current question with a short factual answer."
    messages = [
        {"role": "system", "content": [{"type": "text", "text":
            "Answer only the current question. Use saved memory if present. "
            "Return only the short answer, ending with </answer>."}]},
        {"role": "user", "content": [{"type": "text", "text": content}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt.rstrip().endswith("<think>"):
        prompt = prompt.rstrip() + "</think>"
    return prompt + "<answer>"


def generate_text(model, processor, prompt: str, *, max_input: int, max_new: int) -> dict:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    device = next(model.parameters()).device
    batch = processor(text=[prompt], return_tensors="pt")
    input_tokens = int(batch["input_ids"].shape[-1])
    if input_tokens > max_input:
        raise ValueError(f"Prompt is {input_tokens} tokens; limit {max_input}; refusing to truncate")
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    class AnswerClosed(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            tail = input_ids[0, max(input_tokens, input_ids.shape[-1] - 32):]
            return "</answer>" in processor.tokenizer.decode(tail, skip_special_tokens=False)

    with torch.inference_mode():
        result = model.generate(
            **batch, do_sample=False, num_beams=1, max_new_tokens=max_new,
            use_cache=True, output_attentions=False, output_hidden_states=False,
            stopping_criteria=StoppingCriteriaList([AnswerClosed()]),
        )
    torch.cuda.synchronize(device)
    new_ids = result[0, input_tokens:]
    decoded = processor.tokenizer.decode(new_ids, skip_special_tokens=False)
    info = {"decoded": decoded, "prompt_tokens": input_tokens,
            "generated_tokens": int(new_ids.numel()),
            "hit_token_limit": int(new_ids.numel()) >= max_new,
            "elapsed_seconds": time.perf_counter() - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3}
    del batch, result, new_ids
    return info


def generate_sources(args, output: Path, sources: list[dict]) -> None:
    if (output / "eligible_manifest.json").exists():
        raise RuntimeError("Text scoring has frozen the eligible sample; do not change source generation")
    model_path = absolute(args.model_path)
    runtime_identity(output, model_path)
    processor = load_processor(model_path)
    model = load_model(model_path)
    deadline = time.monotonic() + args.max_runtime_hours * 3600
    for index, item in enumerate(sources[:args.batch], 1):
        path = output / "sources" / item["id"] / "source.json"
        if path.exists() and not (args.retry_errors and load_json(path)["status"] == "error"):
            continue
        if time.monotonic() >= deadline:
            print("Runtime allowance reached between questions; rerun to resume.")
            break
        try:
            prompt, prompt_tokens = source_prompt(processor, item)
            inference = generate_text(model, processor, prompt, max_input=args.max_input_tokens,
                                      max_new=args.max_source_tokens)
            parsed = parse_source_completion(inference["decoded"])
            if parsed:
                reasoning, answer = parsed
                reasoning_tokens = len(processor.tokenizer(reasoning, add_special_tokens=False)["input_ids"])
            else:
                reasoning, answer, reasoning_tokens = "", "", 0
            record = {"id": item["id"], "status": "ok", "complete": parsed is not None,
                      "reasoning": reasoning, "answer": answer,
                      "reasoning_tokens": reasoning_tokens,
                      "source_input_sha256": digest(item), "prompt_tokens_precheck": prompt_tokens,
                      **inference}
        except Exception as exc:
            record = {"id": item["id"], "status": "error", "error": repr(exc),
                      "traceback": traceback.format_exc(), "source_input_sha256": digest(item)}
        atomic_json(record, path)
        print(f"source {index}/{args.batch}: {item['id']} {record['status']} "
              f"complete={record.get('complete')} tokens={record.get('reasoning_tokens')}", flush=True)
        if record["status"] == "error":
            raise RuntimeError(f"Source generation failed for {item['id']}; see {path}")
        gc.collect()


def audit_sources(output: Path, sources: list[dict], evaluation: list[dict], batch: int) -> dict:
    statuses = Counter()
    eligible = []
    per_case = []
    complete = True
    reasoning_lengths = []
    original_correct = 0
    raw_fact_mentions = 0
    both_facts_mentioned = 0
    for item, gold in zip(sources[:batch], evaluation[:batch]):
        path = output / "sources" / item["id"] / "source.json"
        if not path.is_file():
            statuses["missing"] += 1
            complete = False
            continue
        source = load_json(path)
        if source.get("source_input_sha256") != digest(item):
            raise ValueError(f"Source input mismatch for {item['id']}")
        check = source_eligibility(source, gold)
        statuses[check["reason"]] += 1
        source_em = answer_scores(source.get("answer", ""),
                                  [gold["original_answer"], *gold["original_answer_aliases"]])[0]
        coverage = [contains_answer(source.get("reasoning", ""), fact["answer"])
                    for fact in gold["facts"]]
        original_correct += int(source_em)
        raw_fact_mentions += sum(coverage)
        both_facts_mentioned += int(all(coverage))
        if source.get("complete"):
            reasoning_lengths.append(int(source.get("reasoning_tokens", 0)))
        per_case.append({"id": item["id"], "hop": item["hop"],
                         "reasoning_tokens": source.get("reasoning_tokens", 0),
                         "original_answer_em": source_em,
                         "raw_fact_coverage": coverage,
                         "eligibility": check})
        if check["eligible"]:
            eligible.append({"id": item["id"], "hop": item["hop"],
                             "source_sha256": file_digest(path), "facts": gold["facts"]})
    sorted_lengths = sorted(reasoning_lengths)
    token_stats = ({"min": sorted_lengths[0], "median": sorted_lengths[len(sorted_lengths) // 2],
                    "p90": sorted_lengths[int(0.9 * (len(sorted_lengths) - 1))],
                    "max": sorted_lengths[-1]} if sorted_lengths else None)
    report = {"version": VERSION, "batch": batch, "completed_sources": batch - statuses["missing"],
              "generation_complete": complete, "eligible_cases": len(eligible),
              "eligible_facts": 2 * len(eligible), "status_counts": dict(statuses),
              "original_answer_correct": original_correct,
              "raw_intermediate_mentions": raw_fact_mentions,
              "cases_with_both_raw_mentions": both_facts_mentioned,
              "reasoning_token_stats": token_stats,
              "ready_for_text": complete and statuses["error"] == 0
              and len(eligible) >= MIN_COVERED_CASES,
              "cases": per_case}
    atomic_json(report, output / "source_audit.json")
    print(f"Source audit: {report['completed_sources']}/{batch} complete; "
          f"{len(eligible)} cases with two covered intermediate facts; "
          f"ready={report['ready_for_text']}")
    return {"report": report, "eligible": eligible}


def freeze_eligible(output: Path, audit: dict) -> list[dict]:
    if not audit["report"]["ready_for_text"]:
        raise RuntimeError("Source viability gate failed or generation incomplete; inspect source_audit.json")
    rows = audit["eligible"]
    freeze_json(output / "eligible_manifest.json", {
        "batch": audit["report"]["batch"], "eligible": rows,
        "source_inputs_sha256": file_digest(output / "source_inputs.json"),
        "evaluation_manifest_sha256": file_digest(output / "evaluation_manifest.json")})
    return rows


def memory_text(item: dict, source: dict) -> str:
    return (f"Original question: {item['question']}\n"
            f"Completed reasoning:\n{source['reasoning']}\n"
            f"Original final answer: {source['answer']}")


def score_text(args, output: Path, sources: list[dict], evaluation: list[dict]) -> None:
    if (output / "eligible_manifest.json").is_file():
        held = load_json(output / "eligible_manifest.json")
        batch = int(held["batch"])
    else:
        batch = args.batch
    audit = audit_sources(output, sources, evaluation, batch)
    eligible = freeze_eligible(output, audit)
    model_path = absolute(args.model_path)
    runtime_identity(output, model_path)
    processor = load_processor(model_path)
    model = load_model(model_path)
    source_by_id = {x["id"]: x for x in sources}
    deadline = time.monotonic() + args.max_runtime_hours * 3600
    for case in eligible:
        cid = case["id"]
        path = output / "sources" / cid / "source.json"
        if file_digest(path) != case["source_sha256"]:
            raise RuntimeError(f"Frozen CoT changed: {cid}")
        source = load_json(path)
        text = memory_text(source_by_id[cid], source)
        for fact in case["facts"]:
            for condition in CONDITIONS:
                result_path = output / "facts" / fact["fact_id"] / f"{condition}.json"
                if result_path.is_file() and not (args.retry_errors and load_json(result_path)["status"] == "error"):
                    continue
                if time.monotonic() >= deadline:
                    print("Runtime allowance reached between facts; rerun to resume.")
                    return
                try:
                    prompt = reader_prompt(processor, fact["question"],
                                           text if condition == "full_text" else None)
                    inference = generate_text(model, processor, prompt,
                                              max_input=args.max_input_tokens,
                                              max_new=args.max_answer_tokens)
                    raw = inference["decoded"]
                    complete = "</answer>" in raw
                    prediction = raw.split("</answer>", 1)[0].strip() if complete else ""
                    if prediction.startswith("<answer>"):
                        prediction = prediction[len("<answer>"):].strip()
                    em, f1 = answer_scores(prediction, [fact["answer"]])
                    record = {"status": "ok", "case_id": cid, "fact_id": fact["fact_id"],
                              "condition": condition, "prediction": prediction,
                              "complete_answer": complete, "em": em, "f1": f1,
                              "source_sha256": case["source_sha256"], **inference}
                except Exception as exc:
                    record = {"status": "error", "case_id": cid, "fact_id": fact["fact_id"],
                              "condition": condition, "error": repr(exc),
                              "traceback": traceback.format_exc(),
                              "source_sha256": case["source_sha256"]}
                atomic_json(record, result_path)
                print(f"text {fact['fact_id']} {condition}: {record['status']} "
                      f"EM={record.get('em')}", flush=True)
                if record["status"] == "error":
                    raise RuntimeError(f"Text scoring failed; see {result_path}")
                gc.collect()
    write_report(output)


def paired_interval(cases: list[tuple[float, float]], draws: int = 2000) -> list[float]:
    rng = random.Random(SEED)
    differences = []
    for _ in range(draws):
        sample = [cases[rng.randrange(len(cases))] for _ in cases]
        differences.append(sum(a - b for a, b in sample) / len(sample))
    differences.sort()
    return [differences[int(0.025 * draws)], differences[int(0.975 * draws)]]


def write_report(output: Path) -> dict:
    held = load_json(output / "eligible_manifest.json")
    cases = held["eligible"]
    total = 2 * len(cases)
    scores = {name: [] for name in CONDITIONS}
    paired = []
    errors = []
    for case in cases:
        c = {name: [] for name in CONDITIONS}
        for fact in case["facts"]:
            for name in CONDITIONS:
                path = output / "facts" / fact["fact_id"] / f"{name}.json"
                if not path.is_file():
                    continue
                row = load_json(path)
                if row["source_sha256"] != case["source_sha256"]:
                    raise ValueError(f"Scored fact belongs to different CoT: {path}")
                if row["status"] == "ok":
                    c[name].append(row)
                    scores[name].append(row)
                else:
                    errors.append(str(path))
        if all(len(c[name]) == 2 for name in CONDITIONS):
            paired.append((sum(r["em"] for r in c["full_text"]) / 2,
                           sum(r["em"] for r in c["no_memory"]) / 2))
    variants = {name: {"planned": total, "finished": len(rows),
                       "em": sum(r["em"] for r in rows) / len(rows) if rows else None,
                       "f1": sum(r["f1"] for r in rows) / len(rows) if rows else None,
                       "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / len(rows) if rows else None}
                for name, rows in scores.items()}
    complete = len(paired) == len(cases) and not errors
    lift = (variants["full_text"]["em"] - variants["no_memory"]["em"]) if complete else None
    report = {"version": VERSION, "eligible_cases": len(cases), "facts": total,
              "all_scored": complete, "errors": errors,
              "variants": variants, "paired_case_count": len(paired),
              "full_text_minus_no_memory_em": lift,
              "paired_case_bootstrap_95": paired_interval(paired) if complete else None,
              "text_gate_passed": bool(complete and lift >= MIN_TEXT_LIFT and
                                      paired_interval(paired)[0] > 0),
              "note": "Development preflight only. A gold answer string occurring in CoT is a coverage heuristic, not proof of a faithful reasoning step. No image conditions have run."}
    atomic_json(report, output / "text_report.json")
    print(f"Text gate: scored={complete}, EM={variants['no_memory']['em']} -> "
          f"{variants['full_text']['em']}, lift={lift}, passed={report['text_gate_passed']}")
    return report


def main(argv=None) -> None:
    args = args_parser(argv)
    output = absolute(args.output_dir)
    with RunLock(output):
        if args.stage == "prepare":
            prepare(args, output)
            return
        _, sources, evaluation = frozen(output)
        if args.stage == "generate":
            generate_sources(args, output, sources)
        elif args.stage == "audit":
            audit_sources(output, sources, evaluation, args.batch)
        elif args.stage == "score":
            score_text(args, output, sources, evaluation)
        else:
            write_report(output)


if __name__ == "__main__":
    main()
