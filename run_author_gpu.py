"""Run the released ISCX policy on CUDA and save fixed-epoch checkpoints."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from run_author_iscx import ROOT, replace_once


CREDIT_MODES = ('released', 'per-trace', 'paired-shrinkage')


def assign_credit_per_trace(agent):
    agent = replace_once(agent, 'batch_overhead = 0',
                         'batch_overhead = np.zeros(clip_batch_np.shape[0], dtype=np.int64)')
    agent, updates = re.subn(r'batch_overhead \+=', 'batch_overhead[dim_1] +=', agent)
    if updates != 4:
        raise ValueError(f'Expected four author overhead updates, found {updates}')
    agent = replace_once(agent, 'extra_bytes += int(added_bytes)', 'extra_bytes += int(added_bytes.sum())')
    agent = replace_once(agent, 'loss_accuracy = p_correct.mean()', 'loss_accuracy = p_correct.flatten()')
    agent = replace_once(agent, 'loss_bandwidth = (flow_size + overhead) / (flow_size + eps)',
                         'loss_bandwidth = (flow_size + len(clip_batch) * overhead) / (flow_size + eps)')
    agent = replace_once(agent, 'loss_similarity = (l2_dist / (norm_factor + eps)).mean()',
                         'loss_similarity = l2_dist / (norm_factor + eps)')
    return replace_once(agent, 'log_p_combo.sum(dim=1) * total_loss_value.detach()',
                        'log_p_combo[:len(clip_batch)].sum(dim=1) * total_loss_value.detach()')


def log_objective(agent):
    agent = 'import csv\n' + agent
    agent = replace_once(agent, '        for tensor in self.training_data:',
                         '        observed_losses = []\n'
                         '        sample_count = 0\n'
                         '        for tensor in self.training_data:')
    agent = replace_once(agent, '                policy_loss.backward(retain_graph=True)',
                         '                scalars = (total_loss_value, loss_accuracy, loss_similarity, loss_bandwidth, policy_loss)\n'
                         '                batch_count = len(clip_batch)\n'
                         '                observed_losses.append(torch.stack([value.detach().mean() for value in scalars]) * batch_count)\n'
                         '                sample_count += batch_count\n'
                         '                policy_loss.backward(retain_graph=True)')
    reset = '                self.mind.reset()'
    agent = replace_once(agent, reset, reset + '\n        return (torch.stack(observed_losses).sum(dim=0) / sample_count).tolist(), sample_count')
    agent = replace_once(agent, '            actor.reinforcement_learn(steps=steps, f=f)',
                         '            training_metrics, samples = actor.reinforcement_learn(steps=steps, f=f)')
    return replace_once(agent, '            f.flush()\n',
                        '            with open(model_save_dir + "training_metrics.csv", "a", newline="") as training_log:\n'
                        '                writer = csv.writer(training_log)\n'
                        '                if now_epoch == 0:\n'
                        '                    writer.writerow(("epoch", "objective", "correct_confidence", "normalized_l2", "byte_ratio", "policy_surrogate", "samples", "original_test_accuracy", "original_test_overhead", "original_test_class_accuracy"))\n'
                        '                writer.writerow((now_epoch + 1, *training_metrics, samples, acc, overhead, avg_acc))\n'
                        '            if now_epoch == 0 or (now_epoch + 1) % 25 == 0:\n'
                        '                print(f"Epoch {now_epoch + 1}: objective = {training_metrics[0]:.6f}, "\n'
                        '                      f"App-Net = {acc:.2%}, overhead = {overhead:.4%}", flush=True)\n'
                        '            f.flush()\n')


def log_policy_change(agent):
    agent = replace_once(agent, '        for tensor in self.training_data:',
                         '        parameters = tuple(self.mind.parameters())\n'
                         '        vectors = torch.nn.utils.parameters_to_vector\n'
                         '        before = vectors(parameter.detach() for parameter in parameters)\n'
                         '        for batch_index, tensor in enumerate(self.training_data, 1):')
    agent = replace_once(agent, '                self.optimizer.step()',
                         '                if batch_index == len(self.training_data):\n'
                         '                    last_grad_norm = vectors(parameter.grad.detach() for parameter in parameters\n'
                         '                                             if parameter.grad is not None).norm()\n'
                         '                self.optimizer.step()')
    agent = replace_once(agent,
                         '        return (torch.stack(observed_losses).sum(dim=0) / sample_count).tolist(), sample_count',
                         '        mean_losses = torch.stack(observed_losses).sum(dim=0) / sample_count\n'
                         '        after = vectors(parameter.detach() for parameter in parameters)\n'
                         '        relative_step = (after - before).norm() / before.norm().clamp_min(eps)\n'
                         '        return torch.cat((mean_losses, last_grad_norm.reshape(1), relative_step.reshape(1))).tolist(), sample_count')
    return replace_once(agent, '"policy_surrogate", "samples"',
                        '"policy_surrogate", "last_batch_gradient_l2", "relative_epoch_parameter_change", "samples"')


def pair_rollouts(agent, work, record_objective):
    shutil.copy2(Path(__file__).with_name('iscx_paired_baseline.py'), work)
    agent = 'from iscx_paired_baseline import paired_shrinkage_advantage\n' + agent
    agent = replace_once(agent, 'def select_combo(self, mode):', 'def select_combo(self, mode, count=None):')
    agent = replace_once(agent, 'size=(self.rl_batch, 1)',
                         'size=(self.rl_batch if count is None else count, 1)')
    agent = replace_once(agent, '                combo, log_p_combo = self.select_combo(mode=\'train\')',
                         '                rollouts = clip_batch.repeat_interleave(2, dim=0)\n'
                         '                target_rows = target_batch.repeat_interleave(2, dim=0)\n'
                         '                direction_rows = train_direction.repeat_interleave(2, dim=0)\n'
                         '                combo, log_p_combo = self.select_combo(mode="train", count=len(rollouts))')
    agent = replace_once(agent, 'self.apply_patch(combo, clip_batch, train_direction)',
                         'self.apply_patch(combo, rollouts, direction_rows)')
    agent = replace_once(agent, 'output_tensor = self.model(new_clip_batch)',
                         'with torch.no_grad():\n'
                         '                    output_tensor = self.model(new_clip_batch)')
    agent = replace_once(agent, 'index=target_batch)', 'index=target_rows)')
    agent = replace_once(agent, 'len(clip_batch) * overhead', 'len(rollouts) * overhead')
    agent = replace_once(agent, 'new_clip_batch.float() - clip_batch.float()',
                         'new_clip_batch.float() - rollouts.float()')
    agent = replace_once(agent, 'norm_factor = torch.norm(clip_batch.float(), p=2, dim=-1)',
                         'norm_factor = torch.norm(rollouts.float(), p=2, dim=-1)')
    agent = replace_once(agent, 'log_p_combo[:len(clip_batch)].sum(dim=1) * total_loss_value.detach()',
                         'log_p_combo.sum(dim=1) * paired_shrinkage_advantage(total_loss_value)')
    if record_objective:
        agent = replace_once(agent, '"original_test_class_accuracy"))',
                             '"original_test_class_accuracy", "training_rollouts"))')
        agent = replace_once(agent, 'samples, acc, overhead, avg_acc))',
                             'samples, acc, overhead, avg_acc, 2 * samples))')
    return agent


def prepare(source, work, epochs, record_objective=False, credit_assignment='released', position_selection=None,
            track_policy_change=False):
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
    if credit_assignment != 'released':
        agent = assign_credit_per_trace(agent)
    if position_selection is not None:
        from iscx_position_rules import load_position_rules

        load_position_rules(position_selection)
        shutil.copy2(Path(__file__).with_name('iscx_position_rules.py'), work)
        shutil.copy2(position_selection, work / 'position_selection.json')
        agent = ('from pathlib import Path\n'
                 'from iscx_position_rules import apply_position_rules, load_position_rules\n'
                 'position_rules = load_position_rules(Path(__file__).with_name("position_selection.json"))\n'
                 + agent)
        line = '        clip_batch_np = clip_batch.cpu().numpy()'
        agent = replace_once(agent, line, line + '\n'
                             '        combo = apply_position_rules(combo, clip_batch_np[:, 0], position_rules)')
    if record_objective:
        agent = log_objective(agent)
    if track_policy_change:
        agent = log_policy_change(agent)
    if credit_assignment == 'paired-shrinkage':
        agent = pair_rollouts(agent, work, record_objective)
    for name, code in (('train_securitas.py', entry), ('BSCAttack_agents.py', agent)):
        compile(code, name, 'exec')
        (work / name).write_text(code, encoding='utf-8')
    return milestones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--log-objective', action='store_true')
    parser.add_argument('--track-policy-change', action='store_true')
    parser.add_argument('--credit-assignment', choices=CREDIT_MODES, default='released')
    parser.add_argument('--position-selection', type=Path)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name) or min(args.epochs, args.batch_size) < 1:
        parser.error('Use positive epoch and batch counts and a name containing letters, digits, underscores or hyphens')
    if args.track_policy_change and not args.log_objective:
        parser.error('--track-policy-change requires --log-objective')
    source = ROOT / 'upstream' / 'Securitas-main' / 'web_securitas_training'
    data = source / 'data' / 'iscx_session.pkl'
    proxy = source / 'models' / 'APP_net.pth'
    for filename in (data, proxy):
        if not filename.is_file():
            parser.error(f'Missing author input: {filename}')
    output = ROOT / 'results' / args.name
    output.mkdir(parents=True, exist_ok=False)
    code = output / 'cuda-source'
    milestones = prepare(source, code, args.epochs, args.log_objective, args.credit_assignment,
                         args.position_selection, args.track_policy_change)
    command = [sys.executable, '-u', str(code / 'train_securitas.py'), '--gpu', '0',
               '--data', str(data), '--checkpoint', str(proxy), '--epochs', str(args.epochs),
               '--batch-size', str(args.batch_size), '--lr', '0.001', '--seed', str(args.seed),
               '--patch-length', '204', '--steps', '1', '--split-ratio', '0.7', '--loss-weights', '0.6,0.2,0.2',
               '--output-root', str(output), '--output-dir', 'training']
    (output / 'run.json').write_text(json.dumps({'command': command, 'checkpoints': milestones,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'credit_assignment': args.credit_assignment, 'training_objective_recorded': args.log_objective,
        'policy_change_recorded': args.track_policy_change,
        'position_selection': str(args.position_selection.resolve()) if args.position_selection else None,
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
    if args.log_objective:
        with (output / 'training' / 'training_metrics.csv').open(newline='') as handle:
            completed_epochs = [int(row['epoch']) for row in csv.DictReader(handle)]
        if completed_epochs != list(range(1, args.epochs + 1)):
            sys.exit('Training objective history is incomplete')


if __name__ == '__main__':
    main()
