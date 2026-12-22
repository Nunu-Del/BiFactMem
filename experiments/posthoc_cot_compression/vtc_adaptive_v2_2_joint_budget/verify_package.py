"""Strict code/data verification; legacy Markdown differences are informational."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT,file_digest
from . import run_batch as run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--output_dir',type=Path,default=run.OUTPUT)
    a=p.parse_args()
    with ZipFile(a.archive) as z:
        manifest=json.loads(z.read('v22_joint_budget_package_sha256.json'))
    docs=[]
    for name,expected in manifest.items():
        path=PROJECT_ROOT/name
        if not path.is_file() or file_digest(path)!=expected:
            if path.suffix=='.md' and 'vtc_adaptive_v2_2_joint_budget/' not in name:
                docs.append(name)
            else:
                raise ValueError(f'Installed code/data differs: {name}; preserve historical experiment files')
    cfg,source,labels=run.frozen(a.output_dir,evaluation=True)
    run.references(a.output_dir,cfg)
    print(dict(code_data_verified=True,sources=len(source),facts=sum(len(e['facts']) for e in labels),
        budgets=cfg['budgets'],historical_document_differences=docs))


if __name__=='__main__':
    main()
