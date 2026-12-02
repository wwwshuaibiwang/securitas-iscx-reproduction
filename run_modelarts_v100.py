"""ModelArts launcher for the Securitas ISCX smoke run and two independent seeds."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def check_gpus(count):
    import numpy
    import torch
    import tqdm

    print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}, '
          f'NumPy {numpy.__version__}, tqdm {tqdm.__version__}', flush=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() < count:
        sys.exit(f'This run needs {count} visible CUDA GPU(s); found {torch.cuda.device_count()}')
    torch.ones(1).numpy()
    for gpu in range(count):
        device = torch.device(f'cuda:{gpu}')
        x = torch.ones((32, 32), device=device)
        if (x @ x)[0, 0].item() != 32:
            sys.exit(f'CUDA computation failed on {device}')
        print(f'GPU {gpu}: {torch.cuda.get_device_name(device)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'full'))
    parser.add_argument('--tag', default='v100', help='Use a new tag for another run')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.tag):
        parser.error('--tag must use letters, numbers, underscores or hyphens')
    full = args.stage == 'full'
    seeds = (2023, 19) if full else (2023,)
    epochs = 500 if full else 8
    names = [f'{args.tag}-{args.stage}-s{seed}' for seed in seeds]
    for name in names:
        if (ROOT / 'results' / name).exists():
            parser.error(f'Result directory already exists: {name}. Use a new --tag.')
    check_gpus(len(seeds))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible is not None else [str(index) for index in range(len(seeds))]
    jobs = []
    for device, seed, name in zip(devices, seeds, names):
        log_path = ROOT / 'results' / f'{name}.launcher.log'
        log_path.parent.mkdir(exist_ok=True)
        command = [sys.executable, '-u', str(ROOT / 'run_author_gpu.py'), '--name', name,
                   '--epochs', str(epochs), '--seed', str(seed)]
        print(f'Seed {seed} on GPU {device}. Log: {log_path}', flush=True)
        if full:
            with log_path.open('a', encoding='utf-8') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env={**os.environ, 'CUDA_VISIBLE_DEVICES': device})
        else:
            process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': device})
        jobs.append((name, process))
    status = 0
    for name, process in jobs:
        code = process.wait()
        print(f'{name}: exit status {code}', flush=True)
        if code:
            status = 1
    sys.exit(status)


if __name__ == '__main__':
    main()
