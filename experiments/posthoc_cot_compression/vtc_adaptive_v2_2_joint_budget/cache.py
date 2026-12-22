"""Exact-input response reuse from the completed independent A/B experiment."""
from experiments.posthoc_cot_compression.vtc_adaptive_v2_2_precision_evidence.cache import ReferenceCache as ParentCache


class ReferenceCache(ParentCache):
    def __init__(self,root,config,weights):
        adapted={**config,'repair_reference_config_sha256':config['ab_reference_config_sha256']}
        super().__init__(root,adapted,weights)
        self.config=config
