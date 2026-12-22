from __future__ import annotations

import importlib.util
import re
import sys
import time
from pathlib import Path

from .budgets import verify_budget
from .io_utils import PROJECT_ROOT, file_digest


SYSTEM_PROMPT = (
    "Solve the math problem using the supplied recorded reasoning, if any. "
    "The recorded reasoning has had explicit final-answer statements removed. "
    "Return only the final mathematical answer. Do not repeat or extend the reasoning. "
    "Finish the answer with </answer>."
)
FINAL_INSTRUCTION = "Recover the final answer. Output the answer only."


def build_messages(question: str, *, reasoning: str | None = None, image: bool = False) -> list[dict]:
    if reasoning is not None and image:
        raise ValueError("A memory condition must contain either text or an image.")
    content = [{"type": "text", "text": "Problem:\n" + question}]
    if image:
        content.append({"type": "image"})
    elif reasoning is not None:
        content.append({"type": "text", "text": "Recorded reasoning:\n" + reasoning})
    content.append({"type": "text", "text": FINAL_INSTRUCTION})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content}]


def answer_prompt(processor, messages: list[dict]) -> str:
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # GLM/Glyph templates can open <think> automatically. Close that empty block
    # before the forced answer prefix; apply the same rule to every condition.
    if prompt.rstrip().endswith("<think>"):
        prompt = prompt.rstrip() + "</think>"
    return prompt + "<answer>"


def parse_answer(raw: str) -> tuple[str, bool]:
    # The opening answer tag is supplied in the assistant prefill.
    if "</answer>" not in raw:
        return "", False
    body = raw.split("</answer>", 1)[0].strip()
    if body.startswith("<answer>"):
        body = body[len("<answer>"):].strip()
    if not body or re.search(r"</?think>|<\|", body):
        return "", False
    return body, True


def unwrap_answer(value: str) -> str:
    value = value.strip()
    for _ in range(6):
        previous = value
        if value.startswith("$") and value.endswith("$"):
            value = value.strip("$").strip()
        if value.startswith("\\(") and value.endswith("\\)"):
            value = value[2:-2].strip()
        sign = ""
        body = value
        if body.startswith(("+", "-")):
            sign, body = body[0], body[1:].strip()
        match = re.match(r"\\(?:boxed|fbox)\s*\{", body)
        if match:
            depth, end = 1, match.end()
            while end < len(body) and depth:
                depth += (body[end] == "{") - (body[end] == "}")
                end += 1
            if depth == 0 and not body[end:].strip():
                value = sign + body[match.end():end-1].strip()
        if previous == value:
            break
    return value


def load_math_grader():
    path = PROJECT_ROOT / "evaluation" / "grader.py"
    name = "posthoc_official_math_grader"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].math_equal


def model_files_identity(model_path: Path) -> dict:
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Local model directory not found: {model_path}")
    names = ("config.json", "generation_config.json", "preprocessor_config.json",
             "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
             "model.safetensors.index.json")
    files = {name: file_digest(model_path / name) for name in names if (model_path / name).is_file()}
    shards = [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
              for p in sorted(model_path.glob("*.safetensors"))]
    if not shards:
        raise FileNotFoundError(f"No model safetensors in {model_path}")
    return {"model_path": str(model_path), "config_hashes": files, "weight_inventory": shards}


def load_processor(model_path: Path):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)


def load_model(model_path: Path):
    import torch
    from transformers import AutoModelForImageTextToText
    if not torch.cuda.is_available():
        raise RuntimeError("GPU evaluation requires CUDA. Use --prepare_only for local CPU preparation.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This frozen protocol requires a BF16-capable GPU.")
    # One complete model on one GPU. Never silently spill layers to CPU/disk.
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path), dtype=torch.bfloat16, device_map={"": 0},
        local_files_only=True, trust_remote_code=True, attn_implementation="sdpa",
    )
    model.eval()
    model.requires_grad_(False)
    return model


def generate_unit(model, processor, question: str, *, reasoning: str | None,
                  image_path: Path | None, budget_plan: dict | None,
                  reference_answer: str, max_new_tokens: int,
                  max_input_tokens: int, math_equal) -> dict:
    import torch
    from PIL import Image
    from transformers import StoppingCriteria, StoppingCriteriaList

    device = next(model.parameters()).device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    messages = build_messages(question, reasoning=reasoning, image=image_path is not None)
    prompt = answer_prompt(processor, messages)
    if image_path is None:
        batch = processor(text=[prompt], return_tensors="pt")
        visual = {"visual_tokens": 0, "image_grid_thw": None}
    else:
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
            batch = processor(text=[prompt], images=[image], return_tensors="pt")
            image.close()
        visual = verify_budget(batch, processor, budget_plan)
        image_id = getattr(model.config, "image_token_id", None)
        if image_id is not None:
            counted = int((batch["input_ids"] == int(image_id)).sum().item())
            if counted != visual["visual_tokens"]:
                raise ValueError(f"Actual image placeholders {counted} != grid tokens {visual['visual_tokens']}.")
            visual["image_placeholder_count"] = counted
    prompt_tokens = int(batch["input_ids"].shape[-1])
    if prompt_tokens > max_input_tokens:
        raise ValueError(f"Input has {prompt_tokens} tokens, exceeds {max_input_tokens}; refusing to truncate full CoT.")
    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    torch.cuda.synchronize(device)
    preprocessed = time.perf_counter()

    class AnswerClosed(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            tail = input_ids[0, max(prompt_tokens, input_ids.shape[-1] - 32):]
            return "</answer>" in processor.tokenizer.decode(tail, skip_special_tokens=False)

    with torch.inference_mode():
        output = model.generate(
            **batch, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
            return_dict_in_generate=False, output_scores=False,
            output_attentions=False, output_hidden_states=False,
            stopping_criteria=StoppingCriteriaList([AnswerClosed()]),
        )
    torch.cuda.synchronize(device)
    generated_at = time.perf_counter()
    new_tokens = output[0, prompt_tokens:]
    raw = processor.tokenizer.decode(new_tokens, skip_special_tokens=False)
    prediction, complete = parse_answer(raw)
    normalized = unwrap_answer(prediction)
    # Standard math equivalence, with percentage factor guessing disabled.
    correct = bool(complete and math_equal(normalized, unwrap_answer(str(reference_answer)),
                                           include_percentage=False, timeout=True))
    ended = time.perf_counter()
    result = {
        "status": "ok", "raw_output_text": raw, "prediction": normalized,
        "complete_answer": complete, "correct": correct,
        "hit_token_limit": int(new_tokens.numel()) >= max_new_tokens,
        "generated_tokens": int(new_tokens.numel()), "prompt_tokens": prompt_tokens,
        "prompt_text": prompt, "assistant_prefill": "<answer>",
        "image_path": str(image_path) if image_path else None, **visual,
        "preprocess_seconds": preprocessed - started,
        "generation_seconds": generated_at - preprocessed,
        "grading_seconds": ended - generated_at, "elapsed_seconds": ended - started,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
    }
    del output, new_tokens, batch
    return result
