"""Run the author's ISCX experiment on CPU from an untouched source snapshot."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected upstream code near {before!r}")
    return source.replace(before, after, 1)


def prepare_cpu_copy(source, work):
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "model.py", work / "model.py")
    shutil.copy2(source / "iscx_data.py", work / "iscx_data.py")
    utils = (source / "utils.py").read_text(encoding="utf-8")
    utils = replace_once(utils, "src_seq.cuda(), gold.cuda()", "src_seq.cpu(), gold.cpu()")
    (work / "utils.py").write_text(utils, encoding="utf-8")

    agent = (source / "BSCAttack_agents.py").read_text(encoding="utf-8")
    agent = agent.replace(".cuda()", ".cpu()").replace("device='cuda'", "device='cpu'")
    agent = replace_once(agent, "    def test_acc(", "    @torch.no_grad()\n    def test_acc(")
    agent = replace_once(agent, "        num_classes = 6", "        totals = [0, 0]\n        num_classes = 6")
    agent = replace_once(
        agent, "            f.flush()",
        "            f.flush()\n"
        "            print(f'Epoch {now_epoch + 1}/{epochs}: App-Net accuracy = {acc:.2%}; "
        "class average = {avg_acc:.2%}; lowest so far = {test_best_acc:.2%}', flush=True)",
    )
    agent = replace_once(
        agent,
        "new_clip_batch, _, _ = self.apply_patch(combo, clip_batch, test_direction)",
        "new_clip_batch, original_bytes, extra_bytes = self.apply_patch(combo, clip_batch, test_direction)\n"
        "            totals[0] += int(original_bytes)\n"
        "            totals[1] += int(extra_bytes)",
    )
    agent = replace_once(
        agent, "        return acc, avg_acc",
        "        print(f'author estimated extra bytes = {totals[1]:,}/{totals[0]:,} "
        "({totals[1]/totals[0]:.4%})', flush=True)\n        return acc, avg_acc",
    )
    (work / "BSCAttack_agents.py").write_text(agent, encoding="utf-8")

    entry = (source / "train_securitas.py").read_text(encoding="utf-8")
    entry = replace_once(entry, "    device = set_device(args.gpu)\n"
                         "    if device.type != 'cuda':\n"
                         "        raise RuntimeError('Securitas policy training currently requires CUDA.')",
                         "    device = torch.device('cpu')\n    torch.set_num_threads(4)")
    entry = replace_once(entry, "def main():",
                         "class MetadataUnpickler(pickle.Unpickler):\n"
                         "    def find_class(self, module, name):\n"
                         "        raise pickle.UnpicklingError(f'Unexpected global {module}.{name}')\n\n\n"
                         "def main():")
    entry = replace_once(entry, "pickle.load(pkl)", "MetadataUnpickler(pkl).load()")
    entry = replace_once(entry, "map_location='cpu')", "map_location='cpu', weights_only=True)")
    entry = replace_once(entry, "    with open(results_path, 'w') as log:",
                         "    print(f'Sessions after author preprocessing: train={len(training_data.dataset)}, "
                         "test={len(test_data.dataset)}', flush=True)\n"
                         "    with open(results_path, 'w') as log:")
    entry = replace_once(
        entry, "        log.flush()",
        "        log.flush()\n"
        "        print(f'No defense: App-Net accuracy = {acc:.2%}; "
        "class average = {avg_acc:.2%}', flush=True)",
    )
    (work / "train_securitas.py").write_text(entry, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--name", default="author-iscx-cpu")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in {"", ".", ".."}:
        parser.error("--name must be a directory name")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    source = ROOT / "upstream" / "Securitas-main" / "web_securitas_training"
    output = ROOT / "results" / args.name
    output.mkdir(parents=True, exist_ok=False)
    work = output / "cpu-source"
    prepare_cpu_copy(source, work)
    command = [
        sys.executable, "-u", str(work / "train_securitas.py"),
        "--data", str(source / "data" / "iscx_session.pkl"),
        "--checkpoint", str(source / "models" / "APP_net.pth"),
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--output-root", str(output), "--output-dir", "training",
    ]
    (output / "command.txt").write_text(subprocess.list2cmdline(command) + "\n", encoding="utf-8")
    print(f"Results directory: {output}", flush=True)
    with subprocess.Popen(
        command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as process, (output / "console.log").open("w", encoding="utf-8") as log:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if process.wait():
            raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
