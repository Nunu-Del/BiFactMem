"""Package V2.2 budget experiment without importing V2.3 selection modules."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT,file_digest
import experiments.posthoc_cot_compression.vtc_adaptive_v2_2.build_server_package as builder
from . import run_batch as run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output_dir',type=Path,default=run.OUTPUT)
    p.add_argument('--archive',type=Path,default=PROJECT_ROOT/'vtc_adaptive_v2_2_budget_utilization_server_v1.zip')
    a=p.parse_args();run.frozen(a.output_dir)
    seeds=builder.SEEDS
    try:
        builder.SEEDS=seeds+tuple('experiments.posthoc_cot_compression.vtc_adaptive_v2_2_budget_utilization.'+n
            for n in ('run_batch','algorithm','audit_download','build_package','test_budget','verify_package'))
        files=set(builder.dependencies())
    finally:builder.SEEDS=seeds
    root=PROJECT_ROOT/'experiments/posthoc_cot_compression'
    files.update(f for f in (root/'vtc_adaptive_v2_2_budget_utilization').iterdir() if f.suffix in ('.py','.md'))
    for name in ('run_config.json','source_only.json','evaluation.json','baseline_memories.json','rule_preflight.json'):
        f=a.output_dir/name
        if f.exists():files.add(f)
    if a.archive.exists():raise FileExistsError('Use a new archive path')
    manifest={f.relative_to(PROJECT_ROOT).as_posix():file_digest(f) for f in sorted(files)}
    with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
        for f in sorted(files):z.write(f,f.relative_to(PROJECT_ROOT).as_posix())
        z.writestr('v22_budget_package_sha256.json',json.dumps(manifest,indent=2)+'\n')
    print(f'{a.archive}: {len(files)} files, {a.archive.stat().st_size} bytes')


if __name__=='__main__':main()
