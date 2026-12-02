"""Evaluate frozen ISCX defenses with an independent offline classifier."""

import argparse
import csv
import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

from compare_iscx_templates import BATCH, ROOT, SEED, load_experiment, policy_actions, router_groups


def trace_features(x):
    features = [x[:, :32]]
    for offset, end in zip((0, 16, 32, 64, 128, 256), (16, 32, 64, 128, 256, 512)):
        block = x[:, offset:end]
        features += [np.count_nonzero(block, axis=1), block.sum(axis=1), block.std(axis=1), block.max(axis=1)]
        for low, high in zip((1, 33, 65, 129, 257, 513, 1025), (33, 65, 129, 257, 513, 1025, 1600)):
            features.append(((block >= low) & (block < high)).sum(axis=1))
    return np.column_stack(features)


def transform(actor, x, direction, actions, seed):
    if actions is None:
        return x, 0.0
    random.seed(seed)
    output, extra = [], 0
    for offset in range(0, len(x), BATCH):
        batch = slice(offset, offset + BATCH)
        modified, _, added = actor.apply_patch(torch.as_tensor(actions[batch]), torch.as_tensor(x[batch]),
                                             torch.as_tensor(direction[batch]))
        output.append(modified.numpy())
        extra += added.sum()
    return np.concatenate(output), float(extra / x.sum())


def actions_for(selection, method, x, direction, seed):
    if method == 'no_defense':
        return None
    if method == 'anchor':
        return np.asarray(selection['anchor_start_actions'])[np.random.RandomState(seed).randint(0, 8, size=len(x))]
    bank = np.asarray([selection['templates'][name] for name in selection['template_order']])
    candidate = selection['chosen'][method]
    groups = router_groups(x, direction, candidate.get('router', 'size'), candidate.get('edges', selection['edges']))
    return policy_actions(candidate['policy'], groups, bank)


def fit_classifier(features, labels):
    return RandomForestClassifier(n_estimators=160, min_samples_leaf=2, n_jobs=4,
                                  random_state=SEED).fit(features, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--selection', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('name must use letters, numbers, underscores or hyphens')
    output = ROOT / 'results' / args.name
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    entry, flows, _, actor = load_experiment(output)
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    (output / 'setup.json').write_text(json.dumps({
        'selection': str(args.selection.resolve()), 'trees': 160, 'min_samples_leaf': 2,
        'model_seed': SEED, 'train_simulation_seed': SEED, 'test_simulation_seed': 47,
    }, indent=2), encoding='utf-8')
    train_x, train_y, train_d = entry.clean_data(*entry.load_epoch_data(flows, 'train'))
    test_x, test_y, test_d = entry.clean_data(*entry.load_epoch_data(flows, 'test'))
    train_y, test_y = train_y.ravel(), test_y.ravel()
    frozen = fit_classifier(trace_features(train_x), train_y)
    rows = []
    for method in ('no_defense', 'anchor', *selection['chosen']):
        test_modified, overhead = transform(actor, test_x, test_d,
                                            actions_for(selection, method, test_x, test_d, 47), 47)
        test_features = trace_features(test_modified)
        if method != 'no_defense':
            train_modified, _ = transform(actor, train_x, train_d,
                                          actions_for(selection, method, train_x, train_d, SEED), SEED)
            retrained = fit_classifier(trace_features(train_modified), train_y)
        else:
            retrained = frozen
        for mode, model in (('frozen', frozen), ('retrained', retrained)):
            pred = model.predict(test_features)
            accuracy = float((pred == test_y).mean())
            macro = float(balanced_accuracy_score(test_y, pred))
            rows.append({'method': method, 'model': mode, 'accuracy': accuracy,
                         'class_average': macro, 'overhead': overhead})
            print(f'{method}, RF {mode}: accuracy={accuracy:.2%}, class average={macro:.2%}, overhead={overhead:.4%}', flush=True)
    with (output / 'test.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
