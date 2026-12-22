"""Isolated rule fixes, without changing the hash-frozen parent modules."""
from types import FunctionType, SimpleNamespace
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair import evidence, algorithm


def fork(module, **overrides):
    """Give local functions a private globals dictionary; no global monkeypatch."""
    ns = dict(vars(module))
    for name, value in list(ns.items()):
        if isinstance(value, FunctionType) and value.__module__ == module.__name__:
            fn = FunctionType(value.__code__, ns, value.__name__, value.__defaults__, value.__closure__)
            fn.__kwdefaults__ = value.__kwdefaults__
            ns[name] = fn
    ns.update(overrides)
    return SimpleNamespace(**ns)


# Only the discourse marker So is added; title/name matching otherwise stays
# exactly as in the frozen implementation.
value = SimpleNamespace(**{**vars(evidence.old.value), 'STOP': set(evidence.old.value.STOP) | {'so'}})
old = SimpleNamespace(**{**vars(evidence.old), 'value': value})
relations = {**evidence.RELATIONS,
    'publication': r'\b(?:releas\w*|publish\w*|came out|come out|made available)\b'}
ev = fork(evidence, old=old, RELATIONS=relations)
repair = fork(algorithm, ev=ev)


def select(question, reasoning, answer, count_tokens, *, controls, budget, use_attribute=False):
    # Rerun the SAME parent selection against the original budget control.
    # Feeding the already-repaired memory would silently skip these fixes.
    result = repair.select_memory(question, reasoning, answer, count_tokens,
        baseline=controls['v22_budget'], budget=budget, use_attribute=use_attribute)
    result['version'] = 'v22_shared_source_protection_v1'
    return result
