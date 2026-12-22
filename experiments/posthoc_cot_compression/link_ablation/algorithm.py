from __future__ import annotations

from unittest.mock import patch

from experiments.posthoc_cot_compression.grounded_chain_memory import algorithm as original


VERSION = "grounded_chain_without_antecedent_links_v1"


def select_without_links(processor, old_question: str, reasoning: str,
                         old_answer: str, incremental_tokens, budget: int = 247) -> dict:
    """Execute the frozen selector with only antecedent lookup disabled.

    This selector is called serially; the patch is always restored on exit.
    Candidate segmentation, scoring, de-duplication and budget packing remain
    in the original function and are not copied into this ablation.
    """
    with patch.object(original, "antecedent_index", return_value=None):
        result = original.select_memory(processor, old_question, reasoning,
                                        old_answer, incremental_tokens, budget)
    if result["antecedent_links"]:
        raise AssertionError("No-link ablation unexpectedly retained a link")
    return {**result, "method_version": VERSION}
