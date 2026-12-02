"""Screen position-specific defenses on CPU and retain matched controls."""

import argparse
import itertools
import json
from pathlib import Path
import re

import numpy as np
import torch

from compare_iscx_templates import (
    BUDGET, ROOT, SEED, evaluate, load_experiment, metrics, split_train, test_selection,
)


PARENT = ROOT / 'results' / 'iscx-template-stable-01' / 'selection.json'
WINDOWS = [(0, 4), (4, 12), (12, 32), (32, 64), (64, 204)]
VERIFY_SEEDS = [19, 47, 83, 2023, 2024]


def run_subset(net, actor, x, y, direction, template):
    actions = np.repeat(template[None, :], len(y), axis=0)
    return evaluate(net, actor, torch.as_tensor(x), torch.as_tensor(direction), y, actions, stable=True)


def summarize(evaluation):
    confidence, correct, added = evaluation
    return np.array([correct.sum(), confidence.sum(), added.sum()])


def make_variants(net, actor, x, y, direction, parent):
    candidates = {'parent': parent}
    for start, stop in WINDOWS:
        for action in (0, 2, 10):
            new = parent.copy()
            new[start:stop] = action
            if not any(np.array_equal(new, old) for old in candidates.values()):
                candidates[f'window_{start}_{stop}_{action * 8}'] = new
    scored = {name: summarize(run_subset(net, actor, x, y, direction, template))
              for name, template in candidates.items()}
    baseline = scored['parent']
    effects = {name: (score - baseline).tolist() for name, score in scored.items()}
    # Combine lower-cost windows with changes that reduced classifier confidence.
    donors = sorted((name for name in scored if effects[name][2] < 0),
                    key=lambda name: effects[name][1] / -effects[name][2])[:3]
    receivers = sorted((name for name in scored if effects[name][1] < 0),
                       key=lambda name: effects[name][1])[:3]
    for donor, receiver in itertools.product(donors, receivers):
        _, a, b, _ = donor.split('_')
        _, c, d, _ = receiver.split('_')
        if (a, b) == (c, d):
            continue
        combo = candidates[donor].copy()
        combo[int(c):int(d)] = candidates[receiver][int(c):int(d)]
        name = f'{donor}+{receiver}'
        candidates[name] = combo
        scored[name] = summarize(run_subset(net, actor, x, y, direction, combo))
    return candidates, scored, effects


def shortlist(fit_scores, fit_bytes):
    combinations = []
    for names in itertools.product(*(tuple(scores) for scores in fit_scores)):
        score = sum(scores[name] for scores, name in zip(fit_scores, names))
        combinations.append((names, *map(float, score)))
    chosen = {('parent',) * len(fit_scores)}
    for cap in (0.050, 0.0525, 0.055, 0.0565, 0.058, 0.060):
        candidates = (row for row in combinations if row[3] <= cap * fit_bytes)
        chosen.update(row[0] for row in sorted(candidates, key=lambda row: row[1:])[:4])
    return sorted(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='iscx-window-cpu-01')
    parser.add_argument('--parent', type=Path, default=PARENT, help='Selection JSON from the first-packet template experiment')
    parser.add_argument('--selection-only', action='store_true', help='Save the candidate selection without testing it')
    parser.add_argument('--keep-budget-miss', action='store_true', help='Keep the lowest-overhead window candidate if none meets the budget')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('name must use letters, numbers, underscores or hyphens')
    output = ROOT / 'results' / args.name
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    entry, flows, net, actor = load_experiment(output)
    parent = json.loads(args.parent.read_text(encoding='utf-8'))
    parent_bank = np.array([parent['templates'][name] for name in parent['template_order']])
    x, y, direction = entry.clean_data(*entry.load_epoch_data(flows, 'train'))
    y = y.ravel()
    fit, validation = split_train(y)
    edges = np.unique(parent['edges'])
    original_groups = np.searchsorted(parent['edges'], x[:, 0], side='right')
    groups = np.searchsorted(edges, x[:, 0], side='right')
    parent_kind = 'adaptive' if 'adaptive' in parent['chosen'] else 'global'
    if parent_kind == 'global':
        print('No eligible size router; using the global template as the window search starting point.', flush=True)
    parent_policy = np.asarray(parent['chosen'][parent_kind]['policy'])
    representatives = np.r_[0, np.searchsorted(parent['edges'], edges, side='right')]
    parent_actions = parent_bank[parent_policy[representatives]]
    if not np.array_equal(parent_actions[groups], parent_bank[parent_policy[original_groups]]):
        raise ValueError('Compressed groups must reproduce the frozen parent policy')
    print(f'Fit={len(fit)}, validation={len(validation)}, edges={edges.tolist()}', flush=True)

    banks, fit_scores, effects = [], [], []
    for group, template in enumerate(parent_actions):
        members = fit[groups[fit] == group]
        bank, score, effect = make_variants(net, actor, x[members], y[members], direction[members], template)
        banks.append(bank)
        fit_scores.append(score)
        effects.append(effect)
        print(f'Group {group}: fit={len(members)}, candidate windows={len(bank)}', flush=True)

    fit_candidates = shortlist(fit_scores, x[fit].sum())
    val_inputs = torch.as_tensor(x[validation]), torch.as_tensor(direction[validation]), y[validation]
    val_groups = groups[validation]
    val_bytes = x[validation].sum(axis=1)

    def validation_metrics(templates):
        return metrics(evaluate(net, actor, *val_inputs, templates[val_groups], stable=True), val_bytes)

    candidates = []
    for choice in fit_candidates:
        templates = np.stack([bank[name] for bank, name in zip(banks, choice)])
        score = validation_metrics(templates)
        candidates.append({'choice': list(choice), **score})
        print(f'{choice}: val acc={score["accuracy"]:.2%}, overhead={score["overhead"]:.2%}', flush=True)

    alternatives = [row for row in candidates if row['choice'] != ['parent'] * len(banks)]
    eligible = [row for row in alternatives if row['overhead'] <= BUDGET]
    if not eligible:
        if not (args.keep_budget_miss and alternatives):
            raise RuntimeError('No window alternative was within the validation budget')
        print('All window candidates exceed the cap; retaining the lowest-overhead one as a flagged comparison.', flush=True)
        winner = min(alternatives, key=lambda row: (row['overhead'], row['accuracy'], row['confidence']))
    else:
        winner = min(eligible, key=lambda row: (row['accuracy'], row['confidence'], row['overhead']))
    actions = np.stack([bank[name] for bank, name in zip(banks, winner['choice'])])
    shuffled_candidates = []
    for seed in (11, 37, 83, 125, 2023):
        rng = np.random.default_rng(seed)
        shuffled = np.stack([rng.permutation(template) for template in actions])
        shuffled_candidates.append((seed, shuffled, validation_metrics(shuffled)))
    # Select the control by bandwidth only, without looking at its accuracy.
    shuffled_seed, shuffled, shuffle_metrics = min(
        shuffled_candidates, key=lambda row: abs(row[2]['overhead'] - winner['overhead']))

    template_order, templates, chosen = [], {}, {}
    for method, vectors in (('parent_size_router', parent_actions), ('position_windows', actions),
                            ('shuffled_positions', shuffled)):
        indices = []
        for i, vector in enumerate(vectors):
            name = f'{method}_{i}'
            indices.append(len(template_order))
            template_order.append(name)
            templates[name] = vector.tolist()
        chosen[method] = {'policy': indices}
    selection = {
        'budget': BUDGET, 'windows': WINDOWS, 'edges': edges.tolist(), 'fit_effects': effects,
        'parent_selection': str(args.parent.resolve()),
        'parent_kind': parent_kind, 'window_met_budget': bool(eligible),
        'validation': candidates, 'winner': winner, 'chosen': chosen, 'template_order': template_order,
        'templates': templates, 'anchor_start_actions': parent['anchor_start_actions'],
        'validation_shuffle_controls': {str(seed): score for seed, _, score in shuffled_candidates},
        'selected_shuffle_seed': shuffled_seed, 'selected_shuffle': shuffle_metrics,
        'fit_indices': fit.tolist(), 'validation_indices': validation.tolist(),
        'seed': SEED,
    }
    (output / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print(f'Frozen policy: {winner}. Bandwidth-matched shuffle: {shuffle_metrics}', flush=True)
    if not args.selection_only:
        test_selection(entry, flows, net, actor, selection, VERIFY_SEEDS, output)


if __name__ == '__main__':
    main()
