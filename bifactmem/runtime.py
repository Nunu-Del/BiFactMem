"""Use the original VTC processor, prompt wrapper and generation functions."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path


class VTCReader:
    def __init__(self, model_path: str | Path, *, verify_weights: bool = False):
        from experiments.posthoc_cot_compression.model_io import load_processor
        self.path = Path(model_path).expanduser().resolve()
        self.processor = load_processor(self.path)
        self._model = None
        self.rewrite_requests = 0
        identity = json.loads((Path(__file__).resolve().parent / 'resources/checkpoint_identity.json').read_text('utf-8'))
        hashes = {}
        for name in identity['processor_hashes']:
            p = self.path / name
            if p.is_file(): hashes[name] = self._file_hash(p)
        self.identity = {'kind': 'vtc_complete_input_placeholder', 'processor_hashes': hashes,
                         'reported_processor_matches': hashes == identity['processor_hashes'],
                         'weight_hashes_verified': False}
        if verify_weights:
            for name, expected in identity['weight_sha256'].items():
                if self._file_hash(self.path / name) != expected:
                    raise ValueError('Checkpoint weight identity differs: ' + name)
            if not self.identity['reported_processor_matches']:
                raise ValueError('Processor/configuration identity differs from the reported checkpoint')
            self.identity['weight_hashes_verified'] = True

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
        return h.hexdigest()

    @property
    def model(self):
        if self._model is None:
            from experiments.posthoc_cot_compression.model_io import load_model
            self._model = load_model(self.path)
        return self._model

    @lru_cache(maxsize=8192)
    def placeholder_count(self, old_question: str, memory: str, old_answer: str) -> int:
        from experiments.posthoc_cot_compression.link_ablation.run_ablation import incremental_tokens
        return incremental_tokens(self.processor, old_question, memory, old_answer)

    def make_prompt(self, question: str, old_question: str, memory: str, old_answer: str) -> str:
        from experiments.posthoc_cot_compression.musique_prompt_repair.run_prompt_repair import build_prompt
        return build_prompt(self.processor, new_question=question, old_question=old_question,
                            reasoning=memory, old_answer=old_answer,
                            condition='full_question_last' if memory else 'no_memory')

    def count_prompt(self, prompt: str) -> int:
        from experiments.posthoc_cot_compression.musique_text_budget.run_text_budget import prompt_tokens
        return prompt_tokens(self.processor, prompt)

    def generate(self, prompt: str, *, max_new: int = 64) -> dict:
        from experiments.posthoc_cot_compression.musique_preflight.run_preflight import generate_text
        return generate_text(self.model, self.processor, prompt, max_input=8192, max_new=max_new)

    def rewriter(self, old_question: str, old_answer: str):
        from experiments.posthoc_cot_compression.vtc_adaptive_v2_2 import run_batch as frozen
        from experiments.posthoc_cot_compression.vtc_adaptive_v2_1.rewrite_parse import parse_rewrite_completion
        # The selector itself enforces the four-unique-request ceiling.
        cache = {}
        def rewrite(text: str, **kwargs):
            key = (text, tuple(sorted(kwargs.items())))
            if key in cache: return cache[key]
            budget = kwargs['budget']
            remaining = max(1, budget - 3 - self.placeholder_count(old_question, '', old_answer))
            suggested = max(1, remaining // 2 if kwargs['side'] in ('left', 'right') else remaining)
            prompt = frozen.rewrite_prompt(self.processor, old_question, old_answer, text,
                                             **kwargs, suggested_line_tokens=suggested)
            if self.count_prompt(prompt) > 8192:
                result = {'text': '', 'rewrite_status': 'prompt_too_long'}
            else:
                self.rewrite_requests += 1
                info = self.generate(prompt, max_new=128)
                proposal, status = parse_rewrite_completion(info)
                result = {'text': proposal, 'parse_status': status}
            cache[key] = result
            return result
        return rewrite
