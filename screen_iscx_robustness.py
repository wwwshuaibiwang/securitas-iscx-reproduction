"""Screen offline ISCX privacy defenses against classifier retraining."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from audit_iscx_templates import actions_for, fit_classifier, trace_features, transform
from compare_iscx_templates import BATCH, BUDGET, ROOT, load_experiment, split_train


WINDOW = ROOT / 'results' / 'iscx-window-cpu-01' / 'selection.json'
SEEDS = (19, 47, 83)
HISTORY = ('anchor', 'global32', 'parent_size_router', 'position_windows', 'shuffled_positions')


def candidate_specs():
    yield from ({'name': name, 'kind': 'fixed'} for name in ('no_defense', *HISTORY))
    for end in (12, 24, 48):
        for tail in (0, 2):
            yield {'name': f'front_{end}_{tail * 8}', 'kind': 'front', 'end': end, 'tail': tail}
    for other in ('anchor', 'parent_size_router', 'shuffled_positions'):
        for rate in (0.30, 0.65):
            yield {'name': f'mix_{other}_{rate}', 'kind': 'mix', 'other': other, 'rate': rate}
    for radius in (1, 2):
        yield {'name': f'jitter_{radius * 8}', 'kind': 'jitter', 'radius': radius}


def design(spec, selection, x, direction, seed):
    name, kind = spec['name'], spec['kind']
    rng = np.random.default_rng(seed + 457)
    if name == 'global32':
        return np.full((len(x), 204), 4, dtype=np.int64)
    if kind == 'fixed':
        return actions_for(selection, name, x, direction, seed)
    if kind == 'front':
        base = np.full((len(x), 204), spec['tail'], dtype=np.int64)
        # Pick each trace's early action size independently of the class and prefix.
        base[:, :spec['end']] = rng.choice([4, 8, 10], size=(len(x), 1))
        return base
    base = actions_for(selection, 'position_windows', x, direction, seed)
    if kind == 'mix':
        other = actions_for(selection, spec['other'], x, direction, seed)
        return np.where(rng.random((len(x), 1)) < spec['rate'], other, base)
    noise = rng.integers(-spec['radius'], spec['radius'] + 1, size=base.shape)
    return np.where(base > 0, np.clip(base + noise, 1, 11), 0)


def fitting_data(actor, selection, spec, data, seed):
    x, y, direction = data
    modified, _ = transform(actor, x, direction, design(spec, selection, x, direction, seed), seed)
    return trace_features(modified), y


@torch.inference_mode()
def app_accuracy(net, modified, y):
    correct = 0
    for offset in range(0, len(y), BATCH):
        batch = slice(offset, offset + BATCH)
        predicted = net(torch.as_tensor(modified[batch])).argmax(dim=1).numpy()
        correct += int((predicted == y[batch]).sum())
    return correct / len(y)


def score(actor, net, selection, spec, train, heldout, seed, second_classifier=False):
    x, y, direction = heldout
    actions = design(spec, selection, x, direction, seed)
    modified, overhead = transform(actor, x, direction, actions, seed)
    features, train_y = fitting_data(actor, selection, spec, train, seed + 1000)
    test_features = trace_features(modified)
    forest = fit_classifier(features, train_y)
    row = {
        'method': spec['name'], 'seed': seed, 'overhead': overhead,
        'app_accuracy': app_accuracy(net, modified, y),
        'rf_accuracy': float((forest.predict(test_features) == y).mean()),
        'rf_log_loss': float(log_loss(y, forest.predict_proba(test_features), labels=forest.classes_)),
    }
    if second_classifier:
        boosted = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=seed)
        boosted.fit(features, train_y)
        row['boost_accuracy'] = float((boosted.predict(test_features) == y).mean())
    print(row, flush=True)
    return row


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace_keys(x, direction):
    return [row.tobytes() + signs.tobytes() for row, signs in zip(x, direction)]


def run_test(entry, flows, actor, net, selection, train, manifest, output, train_keys=None):
    test_x, test_y, test_d = entry.clean_data(*entry.load_epoch_data(flows, 'test'))
    test_y = test_y.ravel()
    if train_keys is not None:
        seen = set(train_keys)
        keep = []
        for index, key in enumerate(trace_keys(test_x, test_d)):
            if key not in seen:
                keep.append(index)
                seen.add(key)
        print(f'Exact trace separation: test rows retained = {len(keep)}/{len(test_y)}', flush=True)
        test_x, test_y, test_d = test_x[keep], test_y[keep], test_d[keep]
    test = test_x, test_y, test_d
    (output / 'test_setup.json').write_text(json.dumps({'test_sessions': len(test_y),
        'train_sessions': len(train[1]), 'exact_trace_separation': train_keys is not None}, indent=2), encoding='utf-8')
    partial = output / 'test.partial.csv'
    columns = ['method', 'seed', 'overhead', 'app_accuracy', 'rf_accuracy', 'rf_log_loss', 'boost_accuracy']
    with partial.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for seed in manifest['test_seeds']:
            for method in manifest['methods']:
                row = score(actor, net, selection, manifest['specs'][method], train, test, seed, second_classifier=True)
                writer.writerow(row)
                handle.flush()
    partial.replace(output / 'test.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--selection', type=Path, default=WINDOW)
    parser.add_argument('--selection-only', action='store_true')
    parser.add_argument('--all-methods', action='store_true', help='Freeze every prespecified candidate for testing')
    parser.add_argument('--disjoint-replay', type=Path, help='Test a frozen manifest after removing exact trace overlaps')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('name must use letters, numbers, underscores or hyphens')
    if args.selection_only and args.disjoint_replay:
        parser.error('--selection-only and --disjoint-replay are mutually exclusive')
    output = ROOT / 'results' / args.name
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    entry, flows, net, actor = load_experiment(output)
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    train_x, train_y, train_d = entry.clean_data(*entry.load_epoch_data(flows, 'train'))
    train_y = train_y.ravel()
    if args.disjoint_replay:
        manifest = json.loads(args.disjoint_replay.read_text(encoding='utf-8'))
        recorded_source = Path(manifest['selection_source'])
        if recorded_source.resolve() != args.selection.resolve():
            parser.error('--selection must match the frozen manifest')
        validation = np.asarray(manifest['validation_indices'])
        keys = trace_keys(train_x, train_d)
        seen = {keys[index] for index in validation}
        fit = []
        for index, key in enumerate(keys):
            if key not in seen:
                fit.append(index)
                seen.add(key)
        train = train_x[fit], train_y[fit], train_d[fit]
        (output / 'selection.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        run_test(entry, flows, actor, net, selection, train, manifest, output, train_keys=keys)
        return
    _, validation = split_train(train_y)
    fit = np.setdiff1d(np.arange(len(train_y)), validation)
    train = train_x[fit], train_y[fit], train_d[fit]
    val = train_x[validation], train_y[validation], train_d[validation]
    specs = {spec['name']: spec for spec in candidate_specs()}
    extras = [name for name in selection['chosen'] if name not in specs]
    for name in extras:
        specs[name] = {'name': name, 'kind': 'fixed'}
    print(f'Offline screen: train={len(fit)}; validation={len(validation)}; candidates={len(specs)}', flush=True)
    rows = [score(actor, net, selection, spec, train, val, 2023) for spec in specs.values()]
    write_rows(output / 'validation.csv', rows)
    eligible = [row for row in rows if 0 < row['overhead'] <= BUDGET]
    if not eligible:
        raise RuntimeError('No defended candidate within the validation byte budget')
    app_pick = min(eligible, key=lambda row: (row['app_accuracy'], row['overhead']))['method']
    robust_pick = min(eligible, key=lambda row: (max(row['app_accuracy'], row['rf_accuracy']),
                                               -row['rf_log_loss'], row['overhead']))['method']
    new_eligible = [row for row in eligible if specs[row['method']]['kind'] != 'fixed']
    new_pick = min(new_eligible, key=lambda row: (max(row['app_accuracy'], row['rf_accuracy']),
                                                -row['rf_log_loss'], row['overhead']))['method'] if new_eligible else None
    methods = list(specs) if args.all_methods else list(dict.fromkeys(
        ['no_defense', *HISTORY, *extras, app_pick, robust_pick, new_pick]))
    methods = [method for method in methods if method is not None]
    manifest = {
        'budget': BUDGET, 'selection_source': str(args.selection.resolve()), 'methods': methods,
        'specs': specs, 'validation_indices': validation.tolist(), 'app_pick': app_pick,
        'robust_pick': robust_pick, 'best_new_candidate': new_pick, 'test_seeds': SEEDS,
    }
    (output / 'selection.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if args.selection_only:
        return
    print(f'Frozen picks: App-Net={app_pick}, robust={robust_pick}, new={new_pick}', flush=True)
    run_test(entry, flows, actor, net, selection, train, manifest, output)


if __name__ == '__main__':
    main()
