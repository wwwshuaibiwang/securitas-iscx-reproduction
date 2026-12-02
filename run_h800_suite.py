"""Run Securitas benchmarks, single-GPU baselines, and the prior ISCX comparisons."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from statistics import mean

from run_modelarts_v100 import check_gpus


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def cpu_limit():
    if hasattr(os, 'sched_getaffinity'):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count() or 1
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.is_file():
        amount, period = quota.read_text().split()
        if amount != 'max':
            available = min(available, max(1, int(amount) // int(period)))
    return max(1, available)


def run_step(script, *arguments):
    command = [sys.executable, '-u', str(ROOT / script), *map(str, arguments)]
    print(f'Running {script} {" ".join(map(str, arguments))}', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def train_group(tag, seeds, epochs):
    threads = max(1, min(4, cpu_limit() // len(seeds)))
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[variable] = str(threads)
    start = time.monotonic()
    children = []
    failures = []
    RESULTS.mkdir(exist_ok=True)
    for seed in seeds:
        name = f'{tag}-s{seed}'
        log = RESULTS / f'{name}.launcher.log'
        if (RESULTS / name).exists() or log.exists():
            raise FileExistsError(f'{name} already exists. Set a new --tag.')
    print(f'GPU {device}, seeds {seeds}, {threads} CPU threads per job, {epochs} epochs', flush=True)
    for seed in seeds:
        name = f'{tag}-s{seed}'
        log = RESULTS / f'{name}.launcher.log'
        command = [sys.executable, '-u', str(ROOT / 'run_author_gpu.py'), '--name', name,
                   '--epochs', str(epochs), '--seed', str(seed)]
        with log.open('x', encoding='utf-8') as output:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        print(f'PID {child.pid}, log {log}', flush=True)
        children.append((child, log))
    for child, log in children:
        code = child.wait()
        if code:
            failures.append(f'{log}: exit {code}')
    if failures:
        raise RuntimeError('; '.join(failures))
    return time.monotonic() - start


def benchmark(tag):
    check_gpus(1)
    solo = train_group(f'{tag}-bench-solo', [47], 8)
    report = {'solo_seconds': solo, 'recommended_jobs': 1}
    try:
        dual = train_group(f'{tag}-bench-dual', [47, 83], 8)
        speedup = 2 * solo / dual
        report.update(dual_seconds=dual, aggregate_speedup=speedup,
                      recommended_jobs=2 if speedup >= 1.10 else 1)
    except RuntimeError as error:
        report['dual_error'] = str(error)
    save_json(RESULTS / f'{tag}-benchmark.json', report)
    print(json.dumps(report, indent=2), flush=True)


def train(tag, seeds, jobs):
    check_gpus(1)
    benchmark_path = RESULTS / f'{tag}-benchmark.json'
    count = load_json(benchmark_path)['recommended_jobs'] if jobs == 'auto' and benchmark_path.is_file() else (
        1 if jobs == 'auto' else int(jobs))
    for offset in range(0, len(seeds), count):
        train_group(f'{tag}-author', seeds[offset:offset + count], 500)
    return RESULTS / f'{tag}-author-s{seeds[0]}' / 'training/epoch-0500.pth'


def add_controls(selection, source, names):
    for name, chosen_name in names.items():
        if name not in source['chosen']:
            print(f'{chosen_name}: no eligible candidate in validation', flush=True)
            continue
        candidate = source['chosen'][name]
        indices = []
        for i, index in enumerate(candidate['policy']):
            label = f'{chosen_name}_{i}'
            indices.append(len(selection['template_order']))
            selection['template_order'].append(label)
            selection['templates'][label] = source['templates'][source['template_order'][index]]
        selection['chosen'][chosen_name] = {
            'policy': indices, 'edges': source['edges'], 'router': candidate.get('router', 'size'),
        }


def summarize(test_file, output):
    by_method = {}
    with test_file.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            by_method.setdefault(row['method'], []).append(row)
    metrics = ('overhead', 'app_accuracy', 'rf_accuracy', 'boost_accuracy')
    with output.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('method', 'runs', *(f'mean_{metric}' for metric in metrics)))
        for name, rows in by_method.items():
            writer.writerow((name, len(rows), *(mean(float(row[metric]) for row in rows) for metric in metrics)))


def compare(tag, anchor):
    anchor = anchor.resolve()
    if not anchor.is_file():
        raise FileNotFoundError(anchor)
    suite = RESULTS / f'{tag}-suite'
    suite.mkdir(parents=True, exist_ok=False)
    standard = f'{tag}-stable'
    earlier = f'{tag}-budget'
    windows = f'{tag}-windows'
    screen = f'{tag}-screen'
    test = f'{tag}-disjoint'
    standard_selection = RESULTS / standard / 'selection.json'
    earlier_selection = RESULTS / earlier / 'selection.json'
    window_selection = RESULTS / windows / 'selection.json'
    combined = suite / 'selection.json'
    run_step('compare_iscx_templates.py', '--name', standard, '--anchor', anchor, '--stable-search', '--selection-only')
    run_step('compare_iscx_templates.py', '--name', earlier, '--anchor', anchor, '--constrained', '--selection-only')
    run_step('compare_iscx_windows.py', '--name', windows, '--parent', standard_selection, '--selection-only', '--keep-budget-miss')
    selection = load_json(window_selection)
    add_controls(selection, load_json(standard_selection),
                 {'global': 'global_selected', 'adaptive_direction': 'size_and_direction'})
    add_controls(selection, load_json(earlier_selection), {'adaptive': 'size_router_first_version'})
    save_json(combined, selection)
    run_step('screen_iscx_robustness.py', '--name', screen, '--selection', combined, '--all-methods', '--selection-only')
    run_step('screen_iscx_robustness.py', '--name', test, '--selection', combined,
             '--disjoint-replay', RESULTS / screen / 'selection.json')
    summary = suite / 'summary.csv'
    summarize(RESULTS / test / 'test.csv', summary)
    save_json(suite / 'run.json', {
        'anchor': str(anchor), 'validation_results': str(RESULTS / screen / 'validation.csv'),
        'test_results': str(RESULTS / test / 'test.csv'), 'summary': str(summary),
    })
    print(f'All comparisons complete: {summary}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('benchmark', 'train', 'compare', 'all'))
    parser.add_argument('--tag', default='h800')
    parser.add_argument('--jobs', choices=('auto', '1', '2'), default='auto')
    parser.add_argument('--seeds', type=int, nargs='+', default=[47, 83])
    parser.add_argument('--anchor', type=Path, help='Use an existing checkpoint or exported actions for the comparisons')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.tag):
        parser.error('--tag must use letters, numbers, underscores or hyphens')
    if len(args.seeds) != len(set(args.seeds)) or any(seed < 0 for seed in args.seeds):
        parser.error('--seeds must be distinct nonnegative integers')
    if args.stage == 'compare' and args.anchor is None:
        parser.error('compare requires --anchor')
    if args.stage == 'benchmark':
        benchmark(args.tag)
    elif args.stage == 'train':
        train(args.tag, args.seeds, args.jobs)
    elif args.stage == 'compare' or args.anchor is not None:
        compare(args.tag, args.anchor)
    else:
        compare(args.tag, train(args.tag, args.seeds, args.jobs))


if __name__ == '__main__':
    main()
