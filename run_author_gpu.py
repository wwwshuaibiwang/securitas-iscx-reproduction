"""Run the released ISCX policy on CUDA and save fixed-epoch checkpoints."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from run_author_iscx import ROOT, replace_once


def prepare(source, work, epochs):
    work.mkdir()
    for name in ('iscx_data.py', 'model.py', 'utils.py'):
        shutil.copy2(source / name, work / name)
    entry = (source / 'train_securitas.py').read_text(encoding='utf-8')
    entry = replace_once(entry, 'def main():',
                         "class MetadataUnpickler(pickle.Unpickler):\n"
                         "    def find_class(self, module, name):\n"
                         "        raise pickle.UnpicklingError(f'Unexpected global {module}.{name}')\n\n\n"
                         "def main():")
    entry = replace_once(entry, 'pickle.load(pkl)', 'MetadataUnpickler(pkl).load()')
    entry = replace_once(entry, "    with open(results_path, 'w') as log:",
                         "    print(f'CUDA device: {torch.cuda.get_device_name(device)}', flush=True)\n"
                         "    with open(results_path, 'w') as log:")
    entry = replace_once(entry, '        log.flush()',
                         "        log.flush()\n"
                         "        print(f'No defense: App-Net accuracy = {acc:.2%}', flush=True)")
    agent = (source / 'BSCAttack_agents.py').read_text(encoding='utf-8')
    agent = replace_once(agent, '    def test_acc(', '    @torch.no_grad()\n    def test_acc(')
    agent = replace_once(agent, '        num_classes = 6', '        original_bytes = extra_bytes = 0\n        num_classes = 6')
    agent = replace_once(agent, 'new_clip_batch, _, _ = self.apply_patch(combo, clip_batch, test_direction)',
                         'new_clip_batch, flow_bytes, added_bytes = self.apply_patch(combo, clip_batch, test_direction)\n'
                         '            original_bytes += int(flow_bytes)\n'
                         '            extra_bytes += int(added_bytes)')
    agent = replace_once(agent, '        return acc, avg_acc', '        return acc, avg_acc, original_bytes, extra_bytes')
    agent = replace_once(agent, 'acc, avg_acc = actor.test_acc(model=model, test_data=test_data)',
                         'acc, avg_acc, original_bytes, extra_bytes = actor.test_acc(model=model, test_data=test_data)')
    milestones = sorted({epoch for epoch in (8, 100, 200, 400, 500, epochs) if epoch <= epochs})
    agent = replace_once(agent, '            f.flush()',
                         '            overhead = extra_bytes / original_bytes if original_bytes else 0.0\n'
                         "            f.write(f'estimated overhead = {overhead:.4%} ({extra_bytes}/{original_bytes} bytes)\\n')\n"
                         '            f.flush()\n'
                         f'            if now_epoch + 1 in {milestones!r}:\n'
                         "                weights = {name: tensor.cpu() for name, tensor in actor.mind.state_dict().items()}\n"
                         "                torch.save(weights, model_save_dir + f'epoch-{now_epoch + 1:04d}.pth')\n"
                         "                print(f'Epoch {now_epoch + 1}: App-Net accuracy = {acc:.2%}, "
                         "estimated overhead = {overhead:.4%}', flush=True)")
    for name, code in (('train_securitas.py', entry), ('BSCAttack_agents.py', agent)):
        compile(code, name, 'exec')
        (work / name).write_text(code, encoding='utf-8')
    return milestones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name) or args.epochs < 1:
        parser.error('Use a positive epoch count and a directory name made of letters, digits, underscores or hyphens')
    source = ROOT / 'upstream' / 'Securitas-main' / 'web_securitas_training'
    data = source / 'data' / 'iscx_session.pkl'
    proxy = source / 'models' / 'APP_net.pth'
    for filename in (data, proxy):
        if not filename.is_file():
            parser.error(f'Missing author input: {filename}')
    output = ROOT / 'results' / args.name
    output.mkdir(parents=True, exist_ok=False)
    code = output / 'cuda-source'
    milestones = prepare(source, code, args.epochs)
    command = [sys.executable, '-u', str(code / 'train_securitas.py'), '--gpu', '0',
               '--data', str(data), '--checkpoint', str(proxy), '--epochs', str(args.epochs),
               '--batch-size', '256', '--lr', '0.001', '--seed', str(args.seed),
               '--output-root', str(output), '--output-dir', 'training']
    (output / 'run.json').write_text(json.dumps({'command': command, 'checkpoints': milestones,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'evaluation_split': 'author test split, kept for baseline comparison'}, indent=2), encoding='utf-8')
    print(f'Results directory: {output}', flush=True)
    if args.prepare_only:
        return
    with (output / 'console.log').open('w', encoding='utf-8') as log, subprocess.Popen(
        command, cwd=code, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
    ) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        exit_code = process.wait()
    if exit_code:
        sys.exit(exit_code)
    for epoch in milestones:
        checkpoint = output / 'training' / f'epoch-{epoch:04d}.pth'
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            sys.exit(f'Training finished without the expected checkpoint: {checkpoint}')


if __name__ == '__main__':
    main()
