"""Fetch pinned Securitas inputs and run both V100 policy comparisons."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'upstream/Securitas-main/web_securitas_training'
REVISION = '8abb07184976e2c923d5e44c3001880300d8aa29'
RAW_URL = f'https://raw.githubusercontent.com/xgr19/Securitas/{REVISION}/web_securitas_training'
FILES = {
    'train_securitas.py': '0f795fdf459db17e84636f93019d521d05628bff19431c24324ecb4a18b5c149',
    'BSCAttack_agents.py': '702ab65093d1ddf06034b9e14d0be98a5e29a2267668305bd2bdd1490b026f4d',
    'iscx_data.py': '81b20949f7edb358ed969ae1f05d4342d9444872357effa8aa9b17ada7fcac89',
    'model.py': '9dad082ac59eea33b4783982373035232d0bb68f9c16ddeb02ad68888fa096ae',
    'utils.py': '62191440cd2f96afe86d609e4b4b9fee99acefc35f89dbbfdab320944521f707',
    'data/iscx_session.pkl': 'a7c8d26914b8dbcb0c25fc4c05d63262c37e5b6794d4627a9b3749e4c4283533',
    'models/APP_net.pth': 'f41f5b20fa37542ce0f144e006dba17f4b0870289dfd8cbca9c712275cbe0b99',
}


def has_checksum(path, checksum):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum


def fetch_file(item):
    name, checksum = item
    target = UPSTREAM / name
    if has_checksum(target, checksum):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    if not has_checksum(partial, checksum):
        print(f'Downloading {name} from the Securitas authors', flush=True)
        download = ['curl', '--fail', '--location', '--connect-timeout', '15',
                    '--retry', '3', '--output', str(partial)]
        url = f'{RAW_URL}/{name}'
        result = subprocess.run([*download, '--continue-at', '-', url])
        if result.returncode == 33 and partial.is_file():
            partial.unlink()
            subprocess.run([*download, url], check=True)
        else:
            result.check_returncode()
        if not has_checksum(partial, checksum):
            partial.unlink()
            raise RuntimeError(f'SHA-256 mismatch for {name}')
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Install dependencies and download inputs')
    args = parser.parse_args()
    subprocess.run([sys.executable, '-c', 'import torch; print("PyTorch", torch.__version__)'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    '--no-input', '--timeout', '20', '--retries', '2', '-r', str(ROOT / 'requirements.txt')],
                   check=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        for _ in workers.map(fetch_file, FILES.items()):
            pass
    print('All author inputs verified by SHA-256.', flush=True)
    if args.prepare_only:
        return

    tag = time.strftime('v100-%Y%m%d-%H%M%S')
    suite = ROOT / 'run_h800_suite.py'
    for seed in (2023, 19):
        anchor = ROOT / 'checkpoints' / f'v100-s{seed}-epoch-0500-actions.json'
        subprocess.run([sys.executable, '-u', str(suite), 'compare', '--anchor', str(anchor),
                        '--tag', f'{tag}-s{seed}'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
