"""Reuse sealed raw generations only after source/model/prompt identity checks."""
from pathlib import Path
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT, load_json, digest, file_digest
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load, sealed_save, input_identity
from experiments.posthoc_cot_compression.vtc_adaptive_v2_1.rewrite_parse import parse_rewrite_completion


class ReuseCache:
    def __init__(self, root: Path, config: dict, weights: dict):
        self.root, self.config = root, config
        self.old_config = load_json(root / 'run_config.json')
        self.old_digest = digest(self.old_config)
        if self.old_config['version'] != 'vtc_adaptive_v2_1_four_budget_source_only_v1':
            raise ValueError('Cache must be the sealed V2.1 run')
        for key in ('source_hash', 'evaluation_hash', 'model_identity', 'code_identity',
                    'reader_max_input_tokens', 'reader_max_answer_tokens',
                    'rewrite_prompt_version', 'rewrite_max_new_tokens'):
            if self.old_config[key] != config[key]:
                raise ValueError(f'Cache configuration differs: {key}')
        code_root = PROJECT_ROOT / 'experiments/posthoc_cot_compression'
        for name, expected in self.old_config['v2_code_identity'].items():
            if file_digest(code_root / name) != expected:
                raise ValueError(f'Cached V2.1 code differs: {name}')
        self.runtime = {}
        for name in ('reader_runtime.json', 'rewrite_runtime.json'):
            if (root / name).is_file():
                runtime = load_json(root / name)
                if (runtime['weight_sha256'] != weights['sha256'] or
                        runtime['processor_hashes'] != config['model_identity']['config_hashes']):
                    raise ValueError(f'Cache model/processor differs: {name}')
                self.runtime[name] = runtime
        self.rewrite_hits = 0

    def _provenance(self, path):
        return {'run_directory': str(self.root), 'relative_file': path.relative_to(self.root).as_posix(),
                'file_sha256': file_digest(path), 'old_config_sha256': self.old_digest}

    def rewrite(self, key, prompt_sha256, source_text_sha256):
        path = self.root / 'rewrites' / f'{key}.json'
        if 'rewrite_runtime.json' not in self.runtime or not path.is_file():
            return None
        record = sealed_load(path)
        if (record['key'] != key or record['config_sha256'] != self.old_digest or
                record['prompt_sha256'] != prompt_sha256 or record['source_text_sha256'] != source_text_sha256):
            raise ValueError(f'Cached rewrite identity differs: {path}')
        proposal, status = parse_rewrite_completion(record['inference'])
        if proposal != record['proposal'] or status != record['parse_status']:
            raise ValueError(f'Cached rewrite parsing differs: {path}')
        self.rewrite_hits += 1
        return {**record, 'config_sha256': digest(self.config),
                'origin': 'verified_v21_reuse', 'reuse_provenance': self._provenance(path)}

    def reader_responses(self, output, plan, processor):
        if 'reader_runtime.json' not in self.runtime:
            return 0
        old_plan = sealed_load(self.root / 'job_plan.json')
        if old_plan['config_sha256'] != self.old_digest:
            raise ValueError('Cached reader plan identity differs')
        old_jobs = {j['key']: j for j in old_plan['jobs']}
        current_jobs = {j['key']: j for j in plan['jobs']}
        reused = 0
        for key, job in current_jobs.items():
            target = output / 'responses' / f'{key}.json'
            source = self.root / 'responses' / f'{key}.json'
            if target.is_file() or key not in old_jobs or not source.is_file():
                continue
            prior = old_jobs[key]
            if prior['prompt'] != job['prompt'] or prior['prompt_tokens'] != job['prompt_tokens']:
                raise ValueError('Shared cache key has a different reader prompt')
            recomputed, length = input_identity(processor, prior['prompt'], self.old_config)
            if recomputed != key or length != job['prompt_tokens']:
                raise ValueError('Cached input token identity differs')
            response = sealed_load(source)
            if (response['key'] != key or response['config_sha256'] != self.old_digest or
                    response['inference']['prompt_tokens'] != length):
                raise ValueError(f'Cached raw reader response differs: {source}')
            sealed_save({'key': key, 'config_sha256': digest(self.config),
                         'origin': 'verified_v21_reuse', 'reuse_provenance': self._provenance(source),
                         'inference': response['inference']}, target)
            reused += 1
        return reused
