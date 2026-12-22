from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

from experiments.posthoc_cot_compression.grounded_chain_memory import algorithm as grounded
from experiments.posthoc_cot_compression.musique_text_budget import run_text_budget as legacy
from .segmentation import split_steps


CONDITIONS = ("salience_repaired_b247", "nolink_repaired_b247", "linked_repaired_b247")
CONTROL = {"salience_repaired_b247": "salience_b247",
           "nolink_repaired_b247": "no_link_b247",
           "linked_repaired_b247": "grounded_chain_b247"}


def make_memories(processor, question, reasoning, answer, count_tokens):
    """Serial execution; patch only the splitter and the requested link switch."""
    from time import perf_counter
    result = {}
    for condition in CONDITIONS:
        start = perf_counter()
        with ExitStack() as stack:
            if condition.startswith("salience"):
                stack.enter_context(patch.object(legacy, "split_steps", split_steps))
                stack.enter_context(patch.object(legacy, "incremental_tokens", count_tokens))
                text = legacy.salience_excerpt(processor, question, reasoning, answer)
                steps = split_steps(reasoning)
                selected = set(text.splitlines())
                record = {"memory_text": text, "source_sentence_count": len(steps),
                          "selected_source_indices": [i for i, step in enumerate(steps) if step in selected],
                          "index_note": "All matching source occurrences; duplicate verbatim sentences may share text."}
            else:
                stack.enter_context(patch.object(grounded, "split_steps", split_steps))
                if condition.startswith("nolink"):
                    stack.enter_context(patch.object(grounded, "antecedent_index", return_value=None))
                record = grounded.select_memory(processor, question, reasoning, answer,
                                                 count_tokens, 247)
            record["incremental_memory_tokens"] = count_tokens(
                processor, question, record["memory_text"], answer)
            if record["incremental_memory_tokens"] > 247:
                raise AssertionError("Memory exceeds frozen 247-token cap")
        result[condition] = {**record, "compression_seconds": perf_counter() - start}
    return result
