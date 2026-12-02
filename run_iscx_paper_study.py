"""Reproduce the public ISCX experiment and compare one controlled policy change."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
from statistics import mean, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from compare_iscx_templates import MetadataUnpickler, evaluate, load_experiment, make_templates, metrics
from iscx_position_rules import apply_position_rules, load_position_rules
from run_h800_from_github import FILES, REVISION, ROOT, UPSTREAM, fetch_file


EVAL_SEEDS = (19, 47, 83)
PAPER_ACCURACY = 0.312
PAPER_OVERHEAD = 0.0621
FIELDS = ('epoch', 'simulation_seed', 'split', 'sessions', 'accuracy', 'confidence', 'extra_bytes', 'overhead')


def audit():
    for item in FILES.items():
        fetch_file(item)
    with (UPSTREAM / 'data/iscx_session.pkl').open('rb') as handle:
        data = MetadataUnpickler(handle).load()
    counts = {split: {label: len(rows) for label, rows in classes.items()} for split, classes in data.items()}
    if set(counts) != {'train', 'test'} or any(len(classes) != 6 for classes in counts.values()):
        raise ValueError('Expected the pinned six-class public data with train and test splits')
    if {split: sum(classes.values()) for split, classes in counts.items()} != {'train': 2200, 'test': 500}:
        raise ValueError('Unexpected session counts in the pinned public release')
    return {
        'source_commit': REVISION, 'source_sha256': FILES, 'public_split_counts': counts,
        'paper_targets': {'appnet_accuracy': PAPER_ACCURACY, 'extra_bandwidth': PAPER_OVERHEAD},
        'paper_split_description': {'classes': 7, 'train': 0.70, 'validation': 0.10, 'test': 0.20},
        'fixed_evaluation_seeds': list(EVAL_SEEDS),
        'environment': {
            'platform': platform.platform(), 'python': platform.python_version(),
            'torch': str(torch.__version__), 'numpy': np.__version__, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'visible_gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        },
    }


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2)


def save_csv(path, fields, values):
    with TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        with staging.open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
        staging.replace(path)


def train(tag, batch, seed, epochs, credit, provenance, position_selection=None, track_policy_change=False):
    method = credit
    if position_selection is not None:
        method = 'position-only' if credit == 'released' else f'position-{credit}'
    name = f'{tag}-b{batch}-s{seed}-{method}'
    run = ROOT / 'results' / name
    configuration = {
        'epochs': epochs, 'batch_size': batch, 'training_seed': seed, 'learning_rate': 0.001,
        'action_length': 204, 'steps': 1, 'split_ratio': 0.7,
        'loss_weights': [0.6, 0.2, 0.2], 'credit_assignment': credit, **provenance,
    }
    configuration['runner_sha256'] = hashlib.sha256((ROOT / 'run_author_gpu.py').read_bytes()).hexdigest()
    if track_policy_change:
        configuration['policy_change_recorded'] = True
    if credit == 'paired-shrinkage':
        configuration['rollouts_per_session'] = 2
        configuration['paired_baseline_sha256'] = hashlib.sha256(
            (ROOT / 'iscx_paired_baseline.py').read_bytes()).hexdigest()
    if position_selection is not None:
        configuration['position_selection_sha256'] = hashlib.sha256(position_selection.read_bytes()).hexdigest()
        configuration['position_rule_code_sha256'] = hashlib.sha256(
            (ROOT / 'iscx_position_rules.py').read_bytes()).hexdigest()
    manifest_path = run / 'condition_audit.json'
    if run.exists():
        if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding='utf-8')) == configuration:
            print(f'Reusing completed training run {name}', flush=True)
            return run
        raise FileExistsError(f'{run} already exists with incomplete or different settings. Use a new tag.')
    command = [sys.executable, '-u', str(ROOT / 'run_author_gpu.py'), '--name', name,
               '--batch-size', str(batch), '--epochs', str(epochs), '--seed', str(seed),
               '--log-objective', '--credit-assignment', credit]
    if position_selection is not None:
        command.extend(['--position-selection', str(position_selection)])
    if track_policy_change:
        command.append('--track-policy-change')
    subprocess.run(command, cwd=ROOT, check=True)
    save_json(manifest_path, configuration)
    return run


def replay(run):
    output = run / 'fixed_eval.csv'
    if output.exists():
        with output.open(encoding='utf-8', newline='') as handle:
            return list(csv.DictReader(handle))
    checkpoints = sorted((run / 'training').glob('epoch-*.pth'))
    if not checkpoints:
        raise FileNotFoundError(f'No fixed-epoch checkpoints under {run}')
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=run) as temporary:
        entry, flows, net, actor = load_experiment(Path(temporary))
    lengths, labels, directions = entry.clean_data(*entry.load_epoch_data(flows, 'test'))
    train_lengths, _, train_directions = entry.clean_data(*entry.load_epoch_data(flows, 'train'))
    labels = labels.ravel()
    seen = {(x.tobytes(), d.tobytes()) for x, d in zip(train_lengths, train_directions)}
    keep = []
    for i, (x, d) in enumerate(zip(lengths, directions)):
        key = (x.tobytes(), d.tobytes())
        if key not in seen:
            keep.append(i)
            seen.add(key)
    subsets = {'public_test': np.arange(len(labels)), 'exact_dedup_test': np.asarray(keep)}
    original_sizes = lengths.sum(axis=1)
    lengths, directions = torch.as_tensor(lengths), torch.as_tensor(directions)
    if len(labels) != 500 or len(keep) != 406:
        raise ValueError(f'Public dataset failed the expected 500/406 check: {len(labels)}/{len(keep)}')
    rows = []
    position_selection = run / 'cuda-source' / 'position_selection.json'
    rules = load_position_rules(position_selection) if position_selection.is_file() else None
    first_packets = lengths[:, 0].numpy()

    def record(epoch, seed, outcome):
        for split, indices in subsets.items():
            selected = tuple(values[indices] for values in outcome)
            measurement = metrics(selected, original_sizes[indices])
            rows.append(dict(epoch=epoch, simulation_seed=seed, split=split,
                             sessions=len(indices), **measurement))

    record(0, '', evaluate(net, actor, lengths, directions, labels, None))
    for checkpoint in sorted(checkpoints, key=lambda path: int(path.stem.split('-')[1])):
        epoch = int(checkpoint.stem.split('-')[1])
        actor.mind.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        bank, _ = make_templates(actor)
        for seed in EVAL_SEEDS:
            starts = np.random.RandomState(seed).randint(0, len(bank), size=len(labels))
            actions = bank[starts]
            if rules is not None:
                actions = apply_position_rules(actions, first_packets, rules)
            record(epoch, seed, evaluate(net, actor, lengths, directions, labels, actions,
                                         seed=seed, stable=True))
        first = rows[-2 * len(EVAL_SEEDS)]
        print(f'Replayed {run.name}, epoch {epoch}, {first["sessions"]} full-test sessions', flush=True)
    save_csv(output, FIELDS, rows)
    print(f'Fixed-seed replay: {output}', flush=True)
    return rows


def summarize(tag, runs, epochs):
    output = ROOT / 'results' / f'{tag}-paper-study.csv'
    if output.exists():
        print(f'Existing summary: {output}', flush=True)
        return
    summary = []
    for batch, credit, run in runs:
        rows = replay(run)
        for split in ('public_test', 'exact_dedup_test'):
            chosen = [row for row in rows if int(row['epoch']) == epochs and row['split'] == split]
            if len(chosen) != len(EVAL_SEEDS):
                raise RuntimeError(f'Incomplete final-epoch replay for {run.name} on {split}')
            summary.append({'batch_size': batch, 'credit_assignment': credit, 'split': split, 'epoch': epochs,
                            'sessions': chosen[0]['sessions'],
                            'mean_accuracy': mean(float(row['accuracy']) for row in chosen),
                            'mean_overhead': mean(float(row['overhead']) for row in chosen)})
    fields = ('batch_size', 'credit_assignment', 'split', 'epoch', 'sessions', 'mean_accuracy', 'mean_overhead')
    save_csv(output, fields, summary)
    print(f'Study summary: {output}', flush=True)


def get_position_selection(tag, path):
    if path is not None:
        path = path.resolve()
        load_position_rules(path)
        return path
    results = ROOT / 'results'
    historical = results / 'v100-20261202-172115-s19-suite' / 'selection.json'
    if historical.is_file():
        load_position_rules(historical)
        return historical

    parent = f'{tag}-position-parent'
    windows = f'{tag}-position-windows'
    parent_selection = results / parent / 'selection.json'
    selection = results / windows / 'selection.json'
    if not parent_selection.is_file() and not selection.is_file():
        anchor = ROOT / 'checkpoints' / 'v100-s19-epoch-0500-actions.json'
        subprocess.run([sys.executable, '-u', 'compare_iscx_templates.py', '--name', parent,
                        '--anchor', str(anchor), '--stable-search', '--selection-only'], cwd=ROOT, check=True)
    if not selection.is_file():
        subprocess.run([sys.executable, '-u', 'compare_iscx_windows.py', '--name', windows,
                        '--parent', str(parent_selection), '--selection-only', '--keep-budget-miss'],
                       cwd=ROOT, check=True)
    load_position_rules(selection)
    return selection


def read_training_history(run, epochs):
    with (run / 'training' / 'training_metrics.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))[:epochs]
    if ([int(row['epoch']) for row in rows] != list(range(1, epochs + 1))
            or not all(math.isfinite(float(row['objective'])) for row in rows)):
        raise ValueError(f'Incomplete or nonfinite training history in {run}: expected {epochs} epochs')
    return rows


def report_training_curves(tag, runs, epochs):
    trajectory, windows = [], []
    for _, method, run in runs:
        rows = read_training_history(run, epochs)
        objectives = [float(row['objective']) for row in rows]
        for index, row in enumerate(rows):
            trajectory.append({'method': method, **row,
                               'objective_rolling_25': mean(objectives[max(0, index - 24):index + 1])})
        for start in range(0, epochs, 50):
            values = objectives[start:start + 50]
            windows.append({'method': method, 'start_epoch': start + 1, 'end_epoch': start + len(values),
                            'mean_objective': mean(values), 'std_objective': pstdev(values),
                            'min_objective': min(values), 'max_objective': max(values)})
    for suffix, rows in (('epoch-curves', trajectory), ('loss-windows', windows)):
        output = ROOT / 'results' / f'{tag}-{suffix}.csv'
        fields = tuple(dict.fromkeys(key for row in rows for key in row))
        save_csv(output, fields, rows)
        print(f'Training record: {output}', flush=True)


def check_credit_assignment(tag, baseline, seed, epochs, provenance, train_only,
                            credit='per-trace', stage='credit-check', position_selection=None):
    baseline = baseline.resolve()
    reference = json.loads((baseline / 'condition_audit.json').read_text(encoding='utf-8'))
    required = {
        'credit_assignment': 'released', 'training_seed': seed, 'batch_size': 256,
        'learning_rate': 0.001, 'action_length': 204, 'steps': 1, 'split_ratio': 0.7,
        'loss_weights': [0.6, 0.2, 0.2], 'source_sha256': provenance['source_sha256'],
    }
    mismatches = [key for key, value in required.items() if reference.get(key) != value]
    if mismatches or 'position_selection_sha256' in reference:
        raise ValueError(f'Choose a matching released baseline. Incompatible conditions: {mismatches}')
    if reference['environment'] != provenance['environment']:
        print('Recorded runtime environments differ. Treat this as a cross-environment comparison.', flush=True)
    read_training_history(baseline, epochs)
    if not train_only and not (baseline / 'training' / f'epoch-{epochs:04d}.pth').is_file():
        raise FileNotFoundError(f'Reference needs a saved checkpoint at epoch {epochs}. '
                                'Use a saved epoch or --train-only to compare loss curves alone.')
    method = 'position-only' if position_selection is not None else credit
    print(f'Reusing released baseline from {baseline}. Training {method}.', flush=True)
    candidate = train(tag, 256, seed, epochs, credit, provenance, position_selection=position_selection,
                      track_policy_change=True)
    runs = [(256, 'released', baseline), (256, method, candidate)]
    report_training_curves(tag, runs, epochs)
    if not train_only:
        summarize(tag + '-' + stage, runs, epochs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('audit', 'baseline', 'figure25', 'paired', 'position-paired',
                                         'credit-check', 'position-check', 'shrinkage-check', 'all', 'evaluate'))
    parser.add_argument('--tag', default='iscx-paper-study')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--train-only', action='store_true', help='Train under a legacy PyTorch environment')
    parser.add_argument('--run', type=Path, help='Path to a completed training run for the evaluate stage')
    parser.add_argument('--baseline-run', type=Path, help='Completed released run to reuse in credit checks')
    parser.add_argument('--position-selection', type=Path,
                        help='Existing position-window selection JSON for position-paired or position-check')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.tag) or not 0 <= args.seed < 2**32 or args.epochs < 1:
        parser.error('Use a valid tag, training seed and positive epoch count')
    if (args.stage == 'evaluate') != (args.run is not None):
        parser.error('--run is required only for the evaluate stage')
    credit_checks = {'credit-check': 'per-trace', 'position-check': 'released',
                     'shrinkage-check': 'paired-shrinkage'}
    if (args.stage in credit_checks) != (args.baseline_run is not None):
        parser.error('--baseline-run is required only for credit-check, position-check and shrinkage-check')
    if args.stage == 'position-check' and args.position_selection is None:
        parser.error('position-check requires --position-selection from the completed combined run')
    if args.position_selection is not None and args.stage not in ('position-paired', 'position-check'):
        parser.error('--position-selection is available only with position-paired or position-check')

    provenance = audit()
    print(json.dumps(provenance, indent=2), flush=True)
    if args.stage == 'audit':
        return
    if args.stage == 'evaluate':
        replay(args.run.resolve())
        return
    if not torch.cuda.is_available():
        parser.error('Policy training needs a CUDA GPU. Use the audit or evaluate stage on CPU.')
    if args.stage in credit_checks:
        selection = get_position_selection(args.tag, args.position_selection) if args.stage == 'position-check' else None
        check_credit_assignment(args.tag, args.baseline_run, args.seed, args.epochs, provenance, args.train_only,
                                credit_checks[args.stage], args.stage, selection)
        return
    selection = None
    if args.stage == 'position-paired':
        selection = get_position_selection(args.tag, args.position_selection)
        print(f'Transferring position rules from {selection}', flush=True)
    candidates = [(batch, 'released') for batch in ((256, 128, 512) if args.stage in ('figure25', 'all') else (256,))]
    if args.stage in ('paired', 'all'):
        candidates.append((256, 'per-trace'))
    runs = []
    for batch, credit in candidates:
        run = train(args.tag, batch, args.seed, args.epochs, credit, provenance)
        runs.append((batch, credit, run))
    if selection is not None:
        run = train(args.tag, 256, args.seed, args.epochs, 'per-trace', provenance, selection)
        runs.append((256, 'position-per-trace', run))
    if args.stage in ('paired', 'position-paired'):
        report_training_curves(args.tag, runs, args.epochs)
    if not args.train_only:
        summarize(args.tag + '-' + args.stage, runs, args.epochs)


if __name__ == '__main__':
    main()
