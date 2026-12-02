"""Compare offline Securitas template selectors under an estimated byte budget."""

import argparse
import csv
import importlib
import json
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

from run_author_iscx import ROOT, prepare_cpu_copy, replace_once


RELEASE = ROOT / 'upstream' / 'Securitas-main' / 'web_securitas_training'
ANCHOR = ROOT / 'results' / 'author-iscx-vscode-01' / 'training' / 'best_mind.pth'
BUDGET = 0.0565
BATCH = 128
SEED = 2023


class MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Unexpected global {module}.{name}')


def load_experiment(output, anchor=None):
    work = output / 'cpu-source'
    prepare_cpu_copy(RELEASE, work)
    agent_path = work / 'BSCAttack_agents.py'
    source = agent_path.read_text(encoding='utf-8')
    source = replace_once(source, 'batch_overhead = 0',
                          'batch_overhead = np.zeros(clip_batch_np.shape[0], dtype=np.int64)')
    source, replaced = re.subn(r'batch_overhead \+=', 'batch_overhead[dim_1] +=', source)
    if replaced != 4:
        raise RuntimeError(f'Unexpected upstream byte counters: {replaced}')
    source = replace_once(source, 'totals[1] += int(extra_bytes)',
                          'totals[1] += int(extra_bytes.sum())')
    source = replace_once(source, 'def apply_patch(self, combo, clip_batch, direction):',
                          'def apply_patch(self, combo, clip_batch, direction, row_seeds=None):')
    source = replace_once(source, '            dim_2 = 0',
                          '            if row_seeds is not None:\n'
                          '                random.seed(int(row_seeds[dim_1]))\n'
                          '            dim_2 = 0')
    agent_path.write_text(source, encoding='utf-8')
    sys.path.insert(0, str(work))
    entry = importlib.import_module('train_securitas')
    with (RELEASE / 'data' / 'iscx_session.pkl').open('rb') as handle:
        flows = MetadataUnpickler(handle).load()
    net = entry.APPNet()
    checkpoint = torch.load(RELEASE / 'models' / 'APP_net.pth', map_location='cpu', weights_only=True)
    net.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
    net.eval()
    actor = entry.agent(net, None, None, 204, [0.6, 0.2, 0.2], 0.7)
    actor.build_robot(8, 0.001)
    if anchor is not None and anchor.suffix != '.json':
        actor.mind.load_state_dict(torch.load(anchor, map_location='cpu', weights_only=True))
    actor.mind.eval()
    return entry, flows, net, actor


@torch.inference_mode()
def make_templates(actor, anchor=None):
    if anchor is not None and anchor.suffix == '.json':
        original = np.asarray(json.loads(anchor.read_text(encoding='utf-8'))['actions'])
        if original.shape != (8, actor.combo_size) or original.dtype.kind not in 'iu':
            raise ValueError(f'Invalid action matrix in {anchor}')
        if np.any(original < 0) or np.any(original >= np.asarray(actor.space)):
            raise ValueError(f'Action indices out of range in {anchor}')
    else:
        state = torch.arange(8).reshape(-1, 1)
        actions = []
        for _ in range(actor.combo_size):
            state, _ = actor.select_action(state, mode='test')
            actions.append(state)
            actor.mind.increment_stage()
        actor.mind.reset()
        original = torch.cat(actions, dim=1).numpy()
    anchor = original[0]
    templates = {'anchor_fixed': anchor}
    for index, action in enumerate(original[1:], start=1):
        if not any(np.array_equal(action, previous) for previous in templates.values()):
            templates[f'anchor_start_{index}'] = action
    positions = np.arange(len(anchor))
    for size in (2, 4, 6, 8, 10):
        templates[f'constant_{size * 8}'] = np.full_like(anchor, size)
    templates['small_first'] = np.where(positions < 16, 3, anchor)
    templates['small_middle'] = np.where((positions >= 5) & (positions < 30), 3, anchor)
    templates['small_after_12'] = np.where(positions >= 12, 3, anchor)
    templates['large_first'] = np.where(positions < 12, 10, anchor)
    templates['large_first_small_rest'] = np.where(positions < 12, 10, 3)
    for period in (2, 3, 4):
        for offset in range(period):
            templates[f'anchor_skip_{period}_{offset}'] = np.where(positions % period == offset, 0, anchor)
    return original, templates


def split_train(labels):
    rng = np.random.default_rng(SEED)
    fit, validation = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        n = min(64, len(indices) // 3)
        fit.extend(indices[:n])
        validation.extend(indices[n:2 * n])
    return np.sort(fit), np.sort(validation)


@torch.inference_mode()
def evaluate(net, actor, lengths, directions, labels, actions, seed=SEED, stable=False):
    random.seed(seed)
    row_seeds = np.random.default_rng(seed).integers(0, 2**32, size=len(labels)) if stable else None
    probabilities, predictions, overheads = [], [], []
    for start in range(0, len(labels), BATCH):
        batch = slice(start, start + BATCH)
        modified = lengths[batch]
        added = np.zeros(len(modified), dtype=np.int64)
        if actions is not None:
            modified, _, added = actor.apply_patch(
                torch.as_tensor(actions[batch]), modified, directions[batch],
                row_seeds=None if row_seeds is None else row_seeds[batch],
            )
        scores = net(modified).softmax(dim=1)
        probabilities.extend(scores[torch.arange(len(scores)), labels[batch]].tolist())
        predictions.extend(scores.argmax(dim=1).tolist())
        overheads.extend(added.tolist())
    return np.asarray(probabilities), np.asarray(predictions) == labels, np.asarray(overheads)


def metrics(evaluation, byte_counts):
    confidence, correct, added = evaluation
    return {'accuracy': float(correct.mean()), 'confidence': float(confidence.mean()),
            'extra_bytes': int(added.sum()), 'overhead': float(added.sum() / byte_counts.sum())}


def policy_actions(policy, group, bank):
    return bank[np.asarray(policy)[group]]


def adaptive_policies(fit_results, groups, byte_counts):
    confidence = np.array([result[0] for result in fit_results])
    overhead = np.array([result[2] for result in fit_results])
    for weight in (0.25, 0.5, 1, 2, 4, 8):
        chosen = []
        for group in range(4):
            mask = groups == group
            if not mask.any():
                mask = np.ones(len(groups), dtype=bool)
            objective = confidence[:, mask].mean(axis=1) + weight * overhead[:, mask].sum(axis=1) / byte_counts[mask].sum()
            chosen.append(int(objective.argmin()))
        yield chosen


def constrained_policies(fit_results, groups, byte_counts, per_cap=2):
    """Shortlist combinations using fit-only estimates of cost and accuracy."""
    group_ids = range(4)
    count = len(fit_results)
    overhead = np.zeros((4, count), dtype=np.int64)
    correct = np.zeros((4, count), dtype=np.int64)
    confidence = np.zeros((4, count))
    for group in group_ids:
        mask = groups == group
        for index, (prob, hits, added) in enumerate(fit_results):
            overhead[group, index] = added[mask].sum()
            correct[group, index] = hits[mask].sum()
            confidence[group, index] = prob[mask].sum()
    choices = np.indices((count,) * 4, dtype=np.int16).reshape(4, -1)
    total_overhead = sum(overhead[group, choices[group]] for group in group_ids)
    total_correct = sum(correct[group, choices[group]] for group in group_ids)
    total_confidence = sum(confidence[group, choices[group]] for group in group_ids)
    adaptive = np.any(choices != choices[0], axis=0)
    selected = set()
    for cap in (0.050, 0.052, 0.054, 0.055, 0.056, 0.058):
        eligible = np.flatnonzero(adaptive & (total_overhead <= cap * byte_counts.sum()))
        ranked = np.lexsort((total_overhead[eligible], total_confidence[eligible], total_correct[eligible]))
        for index in eligible[ranked[:per_cap]]:
            selected.add(tuple(int(choice) for choice in choices[:, index]))
    return selected


def router_groups(x, direction, router, edges):
    if router == 'size_direction':
        return 2 * (x[:, 0] >= edges[1]).astype(int) + (direction[:, 0] < 0)
    return np.searchsorted(edges, x[:, 0], side='right')


def cached_metrics(results, policy, groups, byte_counts):
    columns = np.arange(len(groups))
    ids = np.asarray(policy)[groups]
    return metrics(tuple(field[ids, columns] for field in results), byte_counts)


def test_selection(entry, flows, net, actor, selection, seeds, output):
    test_x, test_y, test_direction = entry.clean_data(*entry.load_epoch_data(flows, 'test'))
    test_y = test_y.ravel()
    test_inputs = torch.as_tensor(test_x), torch.as_tensor(test_direction), test_y
    test_bytes = test_x.sum(axis=1)
    original = np.asarray(selection['anchor_start_actions'])
    bank = np.array([selection['templates'][name] for name in selection['template_order']])
    chosen = {}
    for kind, candidate in selection['chosen'].items():
        test_groups = router_groups(test_x, test_direction, candidate.get('router', 'size'), selection['edges'])
        chosen[kind] = policy_actions(candidate['policy'], test_groups, bank)
    clean = metrics(evaluate(net, actor, *test_inputs, None), test_bytes)
    rows = [{'method': 'no_defense', 'seed': '', **clean}]
    print(f'Test no_defense: accuracy={clean["accuracy"]:.2%}', flush=True)
    for seed in seeds:
        starts = np.random.RandomState(seed).randint(0, 8, size=len(test_y))
        for name, actions in {'anchor_random_start': original[starts], **chosen}.items():
            evaluation = evaluate(net, actor, *test_inputs, actions, seed=seed)
            result = metrics(evaluation, test_bytes)
            rows.append({'method': name, 'seed': seed, **result})
            print(f'Test {name}, seed={seed}: accuracy={result["accuracy"]:.2%}, overhead={result["overhead"]:.4%}', flush=True)
    with (output / 'test.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--anchor', type=Path, default=ANCHOR, help='Policy checkpoint (.pth) or exported actions (.json)')
    parser.add_argument('--verify-selection', type=Path, help='Reuse a frozen selection with additional simulation seeds')
    parser.add_argument('--selection-only', action='store_true', help='Save the candidate selection without testing it')
    parser.add_argument('--constrained', action='store_true', help='Shortlist more adaptive candidates under fit-only byte caps')
    parser.add_argument('--stable-search', action='store_true', help='Compare two routers using seed-aligned candidate scores')
    args = parser.parse_args()
    if args.selection_only and args.verify_selection:
        parser.error('--selection-only and --verify-selection are mutually exclusive')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('name must be a directory name using letters, numbers, underscores or hyphens')
    output = ROOT / 'results' / args.name
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    entry, flows, net, actor = load_experiment(output, None if args.verify_selection else args.anchor)
    if args.verify_selection:
        selection = json.loads(args.verify_selection.read_text(encoding='utf-8'))
        selection.setdefault('template_order', list(selection['templates']))
        (output / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
        test_selection(entry, flows, net, actor, selection, [19, 47, 83, 2023, 2024], output)
        return
    original, templates = make_templates(actor, args.anchor)
    names = list(templates)
    bank = np.stack(list(templates.values()))
    train_x, train_y, train_dir = entry.clean_data(*entry.load_epoch_data(flows, 'train'))
    train_y = train_y.ravel()
    fit, validation = split_train(train_y)
    # Use only the initial packet size for routing. Cut points are fixed from fit.
    edges = np.quantile(train_x[fit, 0], [0.25, 0.50, 0.75])

    def inputs(x, y, direction):
        return torch.as_tensor(x), torch.as_tensor(direction), y

    fit_inputs = inputs(train_x[fit], train_y[fit], train_dir[fit])
    validation_inputs = inputs(train_x[validation], train_y[validation], train_dir[validation])
    fit_groups = router_groups(train_x[fit], train_dir[fit], 'size', edges)
    validation_groups = router_groups(train_x[validation], train_dir[validation], 'size', edges)
    fit_bytes = train_x[fit].sum(axis=1)
    validation_bytes = train_x[validation].sum(axis=1)
    print(f'Fit sessions: {len(fit)}. Validation sessions: {len(validation)}. Templates: {len(names)}.', flush=True)
    fit_results, validation_results, candidates = [], [], []
    for index, name in enumerate(names):
        fit_results.append(evaluate(net, actor, *fit_inputs, np.broadcast_to(bank[index], (len(fit), 204)).copy(),
                                    stable=args.stable_search))
        policy = [index] * 4
        evaluation = evaluate(net, actor, *validation_inputs, policy_actions(policy, validation_groups, bank),
                              stable=args.stable_search)
        validation_results.append(evaluation)
        result = metrics(evaluation, validation_bytes)
        candidates.append({'kind': 'global', 'policy': policy, **result})
        print(f'{name}: validation accuracy={result["accuracy"]:.2%}, overhead={result["overhead"]:.2%}', flush=True)

    routers = ('size', 'size_direction') if args.stable_search else ('size',)
    for router in routers:
        fit_groups = router_groups(train_x[fit], train_dir[fit], router, edges)
        validation_groups = router_groups(train_x[validation], train_dir[validation], router, edges)
        policies = {tuple(p) for p in adaptive_policies(fit_results, fit_groups, fit_bytes)}
        if args.constrained or args.stable_search:
            policies.update(constrained_policies(fit_results, fit_groups, fit_bytes, per_cap=8 if args.stable_search else 2))
        cached = tuple(np.stack(field) for field in zip(*validation_results))
        for policy in sorted(policies):
            if len(set(policy)) == 1:
                continue
            if args.stable_search:
                result = cached_metrics(cached, policy, validation_groups, validation_bytes)
            else:
                result = metrics(evaluate(net, actor, *validation_inputs, policy_actions(policy, validation_groups, bank)), validation_bytes)
            kind = 'adaptive' if router == 'size' else 'adaptive_direction'
            candidates.append({'kind': kind, 'policy': list(policy), 'router': router, **result})
            print(f'{kind} {[names[i] for i in policy]}: accuracy={result["accuracy"]:.2%}, overhead={result["overhead"]:.2%}', flush=True)

    chosen = {}
    for kind in ('global', 'adaptive', 'adaptive_direction'):
        eligible = [candidate for candidate in candidates if candidate['kind'] == kind and candidate['overhead'] <= BUDGET]
        if eligible:
            chosen[kind] = min(eligible, key=lambda row: (row['accuracy'], row['confidence'], row['overhead']))
    report = {'budget': BUDGET, 'seed': SEED, 'constrained': args.constrained, 'stable_search': args.stable_search,
              'anchor_checkpoint': str(args.anchor.resolve()),
              'sizes': {'fit': len(fit), 'validation': len(validation)},
              'fit_indices': fit.tolist(), 'validation_indices': validation.tolist(), 'edges': edges.tolist(),
              'templates': {name: action.tolist() for name, action in templates.items()}, 'template_order': names,
              'anchor_start_actions': original.tolist(), 'validation': candidates, 'chosen': chosen}
    (output / 'selection.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    if not args.selection_only:
        test_selection(entry, flows, net, actor, report, [SEED], output)


if __name__ == '__main__':
    main()
