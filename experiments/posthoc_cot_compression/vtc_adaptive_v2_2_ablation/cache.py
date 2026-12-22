"""Import only identity-checked raw generations from the sealed V2.2 run."""
from pathlib import Path
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT, digest, file_digest, load_json
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load, sealed_save, input_identity
from experiments.posthoc_cot_compression.vtc_adaptive_v2_1.rewrite_parse import parse_rewrite_completion


class Cache:
    def __init__(self, root, config, weights=None):
        self.root, self.config = Path(root), config
        self.old = load_json(self.root / 'run_config.json')
        self.old_digest = digest(self.old)
        if self.old['version'] != 'vtc_adaptive_v2_2_three_budget_source_repair_v1':
            raise ValueError('Cache must be the original complete V2.2 run')
        for key in ('source_hash', 'evaluation_hash', 'model_identity', 'code_identity',
                    'reader_max_input_tokens', 'reader_max_answer_tokens',
                    'rewrite_prompt_version', 'rewrite_max_new_tokens', 'max_input_tokens', 'max_new_tokens'):
            if self.old[key] != config[key]:
                raise ValueError(f'V2.2 cache configuration differs: {key}')
        for name, expected in self.old['v2_code_identity'].items():
            if file_digest(PROJECT_ROOT / 'experiments/posthoc_cot_compression' / name) != expected:
                raise ValueError(f'Frozen V2.2 code differs: {name}')
        if file_digest(self.root / 'run_config.json') != config['reference_config_sha256']:
            raise ValueError('V2.2 reference config changed')
        self.weights = load_json(self.root / 'vtc_weights_sha256.json')['sha256']
        if weights is not None and self.weights != weights['sha256']:
            raise ValueError('VTC weight shards differ from the V2.2 control')
        self.runtime = {}
        for name in ('reader_runtime.json', 'rewrite_runtime.json'):
            path = self.root / name
            if path.exists():
                rec = load_json(path)
                if rec['weight_sha256'] != self.weights or rec['processor_hashes'] != config['model_identity']['config_hashes']:
                    raise ValueError(f'V2.2 cache model/processor differs: {name}')
                self.runtime[name] = rec
        if 'reader_runtime.json' not in self.runtime:
            raise ValueError('V2.2 reader runtime is required')

    def check_runtime(self):
        import platform
        import torch
        import transformers
        now = dict(python=platform.python_version(), torch=str(torch.__version__),
                   transformers=transformers.__version__, cuda=str(torch.version.cuda),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        for name, runtime in self.runtime.items():
            if any(runtime[k] != now[k] for k in now):
                raise ValueError(f'Runtime differs from frozen V2.2: {name}; {now}')
        return {**now, 'weight_sha256': self.weights,
                'processor_hashes': self.config['model_identity']['config_hashes']}

    def provenance(self, path):
        return dict(relative_file=path.relative_to(self.root).as_posix(), file_sha256=file_digest(path),
                    old_config_sha256=self.old_digest, run_directory=str(self.root))

    def rewrite(self, key, prompt_sha256, source_text_sha256):
        path = self.root / 'rewrites' / f'{key}.json'
        if 'rewrite_runtime.json' not in self.runtime or not path.is_file():
            return None
        rec = sealed_load(path)
        if (rec['key'] != key or rec['config_sha256'] != self.old_digest or
                rec['prompt_sha256'] != prompt_sha256 or rec['source_text_sha256'] != source_text_sha256):
            raise ValueError(f'Rewrite cache identity differs: {path}')
        proposal, status = parse_rewrite_completion(rec['inference'])
        if (proposal, status) != (rec['proposal'], rec['parse_status']):
            raise ValueError(f'Rewrite cache parsing differs: {path}')
        return {**rec, 'config_sha256': digest(self.config), 'origin': 'verified_v22_reuse',
                'reuse_provenance': self.provenance(path)}

    def control_memory(self, item, output):
        path = self.root / 'cases/b128' / item['cohort'] / f"{item['id']}.json"
        rec = sealed_load(path)
        if (rec['config_sha256'] != self.old_digest or rec['source_sha256'] != item['source_sha256'] or
                rec['source_reasoning_sha256'] != item['reasoning_sha256'] or rec['budget'] != 128):
            raise ValueError(f'Full V2.2 control identity differs: {path}')
        for attempt in rec['rewrite_attempts']:
            info = attempt.get('rewrite_info') or {}
            key = info.get('rewrite_key')
            if key:
                old = sealed_load(self.root / 'rewrites' / f'{key}.json')
                reused = self.rewrite(key, old['prompt_sha256'], old['source_text_sha256'])
                if reused is None:
                    raise ValueError('Missing original control rewrite')
                target = output / 'rewrites' / f'{key}.json'
                if not target.exists():
                    sealed_save(reused, target)
        return {**rec, 'config_sha256': digest(self.config), 'fresh_rewrite_calls': 0,
                'control_provenance': self.provenance(path)}

    def import_responses(self, output, plan, processor):
        prior = sealed_load(self.root / 'job_plan.json')
        if prior['config_sha256'] != self.old_digest:
            raise ValueError('Cached V2.2 reader plan identity differs')
        old_jobs = {x['key']: x for x in prior['jobs']}
        jobs = {x['key']: x for x in plan['jobs']}
        count = 0
        for key, job in jobs.items():
            target = output / 'responses' / f'{key}.json'
            path = self.root / 'responses' / f'{key}.json'
            if target.exists() or key not in old_jobs or not path.exists():
                continue
            old = old_jobs[key]
            if (old['prompt'], old['prompt_tokens']) != (job['prompt'], job['prompt_tokens']):
                raise ValueError('Shared reader key has different prompt')
            if input_identity(processor, old['prompt'], self.old) != (key, job['prompt_tokens']):
                raise ValueError('Cached reader token identity differs')
            rec = sealed_load(path)
            if (rec['key'] != key or rec['config_sha256'] != self.old_digest or
                    rec['inference']['prompt_tokens'] != job['prompt_tokens']):
                raise ValueError('Cached raw reader response differs')
            sealed_save(dict(key=key, config_sha256=digest(self.config), origin='verified_v22_reuse',
                             reuse_provenance=self.provenance(path), inference=rec['inference']), target)
            count += 1
        return count
