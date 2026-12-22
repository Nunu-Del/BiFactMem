from __future__ import annotations

import math

from PIL import Image


def visual_metrics(batch, processor) -> dict:
    grid = batch.get("image_grid_thw")
    if grid is None:
        raise ValueError("Processor did not return image_grid_thw; visual budget cannot be verified.")
    if hasattr(grid, "detach"):
        values = grid.detach().cpu().reshape(-1).tolist()
    else:
        import numpy as np
        values = np.asarray(grid).reshape(-1).tolist()
    values = [int(value) for value in values]
    if len(values) != 3 or min(values) <= 0:
        raise ValueError(f"Expected exactly one valid image grid, got {values}.")
    ip = processor.image_processor
    merge = getattr(ip, "merge_size", None)
    if merge is None or int(merge) < 1:
        raise ValueError("Unknown image merge_size; refusing to guess visual token count.")
    merge = int(merge)
    raw = math.prod(values)
    if values[1] % merge or values[2] % merge:
        raise ValueError(f"Image grid {values} is not divisible by merge_size={merge}.")
    return {"image_grid_thw": values, "merge_size": merge,
            "raw_grid_tokens": raw, "visual_tokens": raw // (merge * merge)}


def resolve_budgets(processor, budgets: list[int], canvas: tuple[int, int]) -> dict:
    """Choose common dimensions then verify them with the real processor on CPU."""
    ip = processor.image_processor
    patch = getattr(ip, "patch_size", None)
    merge = getattr(ip, "merge_size", None)
    if not isinstance(patch, int) or not isinstance(merge, int) or patch <= 0 or merge <= 0:
        raise ValueError("This runner requires a processor with integer patch_size and merge_size.")
    block = patch * merge
    max_width, max_height = canvas
    ratio = max_width / max_height
    plans = {}
    for budget in budgets:
        candidates = []
        for gw in range(1, max_width // block + 1):
            for gh in range(1, max_height // block + 1):
                tokens = gw * gh
                error = abs(math.log((gw / gh) / ratio))
                if tokens <= budget and error <= 0.08:
                    candidates.append((tokens, error, gw * block, gh * block))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        tried = []
        for _, _, width, height in candidates[:32]:
            with Image.new("RGB", (width, height), "white") as image:
                encoded = ip(images=[image], return_tensors="pt")
            metrics = visual_metrics(encoded, processor)
            del encoded
            tried.append({"width": width, "height": height, "actual": metrics["visual_tokens"]})
            if metrics["visual_tokens"] <= budget:
                plans[str(budget)] = {"target_budget": budget, "width": width, "height": height,
                                      **metrics, "pixel_block": block}
                break
        else:
            raise ValueError(f"Cannot realize budget <= {budget}; processor may upsample small images. Tried: {tried}")
    if len({p["visual_tokens"] for p in plans.values()}) != len(plans):
        raise ValueError(f"Requested budgets collapse to the same actual token count: {plans}")
    return plans


def verify_budget(batch, processor, expected: dict) -> dict:
    metrics = visual_metrics(batch, processor)
    if metrics["visual_tokens"] > expected["target_budget"]:
        raise ValueError(f"Actual visual budget exceeded: {metrics} vs {expected}.")
    if metrics["image_grid_thw"] != expected["image_grid_thw"] or metrics["visual_tokens"] != expected["visual_tokens"]:
        raise ValueError(f"Image processing changed the common budget: {metrics} vs {expected}.")
    return metrics
