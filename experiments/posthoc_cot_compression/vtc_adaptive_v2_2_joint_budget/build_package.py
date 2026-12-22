"""Package the independent precision/evidence V2.2 experiments and portable completed-reference memories."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT,file_digest
import experiments.posthoc_cot_compression.vtc_adaptive_v2_2.build_server_package as builder
from . import run_batch as run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output_dir',type=Path,default=run.OUTPUT)
    p.add_argument('--archive',type=Path,default=PROJECT_ROOT/'vtc_adaptive_v2_2_joint_budget_server_v1.zip')
    a=p.parse_args();run.frozen(a.output_dir);seeds=builder.SEEDS
    try:
        builder.SEEDS=seeds+tuple('experiments.posthoc_cot_compression.vtc_adaptive_v2_2_joint_budget.'+n
            for n in ('run_batch','algorithm','evidence','cache','audit_download','build_package','test_algorithm','test_pipeline','verify_package'))
        files=set(builder.dependencies())
    finally:builder.SEEDS=seeds
    root=PROJECT_ROOT/'experiments/posthoc_cot_compression'
    for folder in ('vtc_adaptive_v2_2_joint_budget','vtc_adaptive_v2_2_precision_evidence','vtc_adaptive_v2_2_targeted_repair','vtc_adaptive_v2_2_budget_utilization'):
        files.update(f for f in (root/folder).iterdir() if f.suffix in ('.py','.md','.sh'))
    for name in ('run_config.json','source_only.json','evaluation.json','reference_memories.json','vtc_weights_sha256.json','rule_preflight.json'):
        f=a.output_dir/name
        if f.exists():files.add(f)
    if a.archive.exists():raise FileExistsError('Use a new archive name instead of overwriting a frozen package')
    manifest={f.relative_to(PROJECT_ROOT).as_posix():file_digest(f) for f in sorted(files)}
    with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
        for f in sorted(files):z.write(f,f.relative_to(PROJECT_ROOT).as_posix())
        z.writestr('v22_joint_budget_package_sha256.json',json.dumps(manifest,indent=2)+'\n')
    print(f'{a.archive}: {len(files)} files, {a.archive.stat().st_size} bytes')


if __name__=='__main__':main()
