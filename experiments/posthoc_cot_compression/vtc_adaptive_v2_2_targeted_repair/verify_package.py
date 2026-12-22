"""Verify installed files against the targeted-repair upload manifest."""
import argparse,json
from zipfile import ZipFile
from experiments.posthoc_cot_compression.io_utils import PROJECT_ROOT,file_digest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive');a=p.parse_args()
    with ZipFile(a.archive) as z:manifest=json.loads(z.read('v22_targeted_repair_package_sha256.json'))
    for name,sha in manifest.items():
        f=(PROJECT_ROOT/name).resolve()
        if not f.is_relative_to(PROJECT_ROOT.resolve()) or not f.is_file() or file_digest(f)!=sha:
            raise ValueError(f'Installed file differs: {name}; preserve existing experiment files')
    print(f'Verified {len(manifest)} files')
