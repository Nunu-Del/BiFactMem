"""Compose the frozen stages without introducing new selection rules."""
from __future__ import annotations

from collections.abc import Callable

BUDGETS = (128, 192, 256)
ALGORITHM_VERSION = 'v22_joint_precision_evidence_budget_v1'


def construct_memory(old_question: str, old_answer: str, reasoning: str, *,
                     count_tokens: Callable[[str, str, str], int], budget: int = 128,
                     use_attribute: bool = False, rewrite: Callable | None = None) -> dict:
    """Construct one memory using only the completed historical task.

    ``count_tokens(old_question, memory_text, old_answer)`` must measure the
    complete placeholder-reader prompt increment with the original processor.
    No future questions, labels or predictions are accepted by this interface.
    Supplying ``rewrite=None`` disables the optional bounded rewrite stage;
    that execution mode must not be presented as a new reproduction of the
    paper's full configuration.
    """
    if budget not in BUDGETS:
        raise ValueError(f'The frozen selector supports budgets {BUDGETS}')
    if not isinstance(use_attribute, bool):
        raise TypeError('use_attribute must be a Boolean fixed from the old task')
    for name, value in [('old_question', old_question), ('old_answer', old_answer), ('reasoning', reasoning)]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be a nonempty string')
    if not callable(count_tokens):
        raise TypeError('A complete-input token counter is required')

    from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import algorithm as core
    from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization import algorithm as utilization
    from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence import protection
    from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence import algorithm as precision
    from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_joint_budget import algorithm as final

    options = dict(budget=budget, use_attribute=use_attribute)
    base = core.select_memory(old_question, reasoning, old_answer, count_tokens, rewrite=rewrite, **options)
    budgeted = utilization.select_memory(old_question, reasoning, old_answer, count_tokens, baseline=base, **options)
    protected = protection.select(old_question, reasoning, old_answer, count_tokens,
                                  controls={'v22_budget': budgeted}, **options)
    anchored = precision.select_precision(old_question, reasoning, old_answer, count_tokens,
                                         baseline=protected, **options)
    result = final.select_combined(old_question, reasoning, old_answer, count_tokens,
                                  baseline=protected, precision=anchored, **options)
    if result['core_facts'] != protected['core_facts']:
        raise RuntimeError('Frozen core identities changed during composition')
    if result['combo_precision_cards'] != anchored['ab_selected']:
        raise RuntimeError('Locked precision fields changed during composition')
    text = result['memory_text']
    actual_placeholder_cost = count_tokens(old_question, text, old_answer) if text else 0
    if actual_placeholder_cost != result['placeholder_incremental_tokens']:
        raise RuntimeError('Complete-input counter differs from the saved selection cost')
    if not 0 <= actual_placeholder_cost <= budget - 3:
        raise RuntimeError('Constructed memory exceeds the placeholder allowance')
    return result
