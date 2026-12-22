"""Reuse only exact-input raw responses from the completed budget experiment."""
from pathlib import Path
import platform
from experiments.posthoc_cot_compression.io_utils import digest,file_digest,load_json
from experiments.posthoc_cot_compression.segmentation_batch.execution import sealed_load,sealed_save,input_identity


class ReferenceCache:
    def __init__(self,root,config,weights):
        self.root=Path(root);self.config=config;self.old=load_json(self.root/'run_config.json')
        if file_digest(self.root/'run_config.json')!=config['budget_reference_config_sha256']:
            raise ValueError('Budget reference configuration changed')
        for k in ('source_hash','evaluation_hash','model_identity','code_identity',
                  'reader_max_input_tokens','reader_max_answer_tokens','max_input_tokens','max_new_tokens'):
            if self.old[k]!=config[k]:raise ValueError(f'Reference setting differs: {k}')
        self.weights=load_json(self.root/'vtc_weights_sha256.json')['sha256']
        if self.weights!=weights['sha256']:raise ValueError('VTC weights differ from completed budget experiment')
        self.runtime=load_json(self.root/'reader_runtime.json')
        if self.runtime['weight_sha256']!=self.weights or self.runtime['processor_hashes']!=config['model_identity']['config_hashes']:
            raise ValueError('Reference runtime model/processor differs')

    def check_runtime(self):
        import torch,transformers
        current=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,
                     cuda=str(torch.version.cuda),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        if any(self.runtime[k]!=v for k,v in current.items()):
            raise ValueError(f'Use the same frozen VTC environment: {current}')
        return {**current,'weight_sha256':self.weights,'processor_hashes':self.config['model_identity']['config_hashes']}

    def import_responses(self,output,plan,processor):
        old_plan=sealed_load(self.root/'job_plan.json')
        if old_plan['config_sha256']!=digest(self.old):raise ValueError('Reference plan configuration differs')
        prior={j['key']:j for j in old_plan['jobs']}
        count=0
        for key,job in {j['key']:j for j in plan['jobs']}.items():
            target=output/'responses'/f'{key}.json'
            if target.exists() or key not in prior:continue
            old_job=prior[key];path=self.root/'responses'/f'{key}.json'
            if (old_job['prompt'],old_job['prompt_tokens'])!=(job['prompt'],job['prompt_tokens']):
                raise ValueError('Shared response key has different actual prompt')
            if input_identity(processor,old_job['prompt'],self.old)!=(key,job['prompt_tokens']):
                raise ValueError('Reference tokenized input identity differs')
            raw=sealed_load(path)
            if raw['key']!=key or raw['config_sha256']!=digest(self.old) or raw['inference']['prompt_tokens']!=job['prompt_tokens']:
                raise ValueError('Reference raw response differs')
            sealed_save(dict(key=key,config_sha256=digest(self.config),origin='verified_budget_reference_reuse',
                reuse_provenance=dict(relative_file=path.relative_to(self.root).as_posix(),file_sha256=file_digest(path),
                    old_config_sha256=digest(self.old),run_directory=str(self.root),prior_origin=raw.get('origin')),
                inference=raw['inference']),target)
            count+=1
        return count
