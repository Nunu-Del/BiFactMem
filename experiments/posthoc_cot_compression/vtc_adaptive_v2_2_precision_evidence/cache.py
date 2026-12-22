"""Reuse exact model inputs from the completed targeted-repair experiment."""
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_targeted_repair.cache import ReferenceCache as ParentCache


class ReferenceCache(ParentCache):
    def __init__(self,root,config,weights):
        # The inherited validator is unchanged; point it at the immediate parent.
        adapted = {**config,'budget_reference_config_sha256':config['repair_reference_config_sha256']}
        super().__init__(root,adapted,weights)
        self.config = config
