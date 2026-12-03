"""Evaluate frozen ISCX defenses on public IoT Sentinel setup captures."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

import compare_iscx_templates as iscx
from iscx_position_rules import apply_position_rules, load_position_rules
from run_h800_from_github import FILES, ROOT, fetch_file
from run_iscx_paper_study import EVAL_SEEDS, save_csv

AALTO_SOURCE = 'https://research.aalto.fi/files/13004478/captures_IoT_Sentinel.zip'
MIRROR_REVISION = '0ab9dc0447166a63cfd0c774b9ee7880198c395f'
MIRROR_SOURCE = f'https://codeload.github.com/andypitcher/IoT_Sentinel/zip/{MIRROR_REVISION}'
MIRROR_SHA256 = '620df36b94737aac50896ec4f1913a936b72df2e302d4d6de6dba4e75ea0276d'
DEFAULT_ARCHIVE = ROOT / 'data' / f'iot_sentinel_{MIRROR_REVISION[:7]}.zip'
BASELINE = ROOT / 'results' / 'h800-position-500-b256-s19-released'
COMBINED = ROOT / 'results' / 'h800-position-500-b256-s19-position-per-trace'
SEED = 19
MAX_CAPTURE_PACKETS = 256
ACTION_STEPS = 204
PAD_WIDTH = MAX_CAPTURE_PACKETS + 2 * ACTION_STEPS + 1
MAC = re.compile(rb'(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_archive(archive):
    if archive.is_file():
        return archive
    if archive != DEFAULT_ARCHIVE:
        raise FileNotFoundError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    temp = archive.with_suffix('.zip.part')
    for source in (MIRROR_SOURCE, AALTO_SOURCE):
        print(f'Downloading IoT Sentinel from {source}', flush=True)
        result = subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                                 '--connect-timeout', '15', '--max-time', '180', '--output',
                                 str(temp), source])
        if result.returncode == 0:
            if source == MIRROR_SOURCE and digest(temp) != MIRROR_SHA256:
                raise ValueError('Pinned GitHub dataset archive SHA-256 does not match')
            with ZipFile(temp) as data:
                if not any(PurePosixPath(name).name == '_iotdevice-mac.txt' for name in data.namelist()):
                    raise ValueError('Downloaded ZIP is missing IoT Sentinel device metadata')
            temp.replace(archive)
            return archive
    raise RuntimeError('Both public mirrors failed. Pass a downloaded ZIP with --archive PATH.')


def parse_trace(stream, device):
    header = stream.read(24)
    order = {bytes.fromhex(magic): order for magic, order in (
        ('d4c3b2a1','<'), ('4d3cb2a1','<'), ('a1b2c3d4','>'), ('a1b23c4d','>'),
    )}.get(header[:4])
    if not order or len(header) != 24 or struct.unpack_from(order + 'I', header, 20)[0] & 0xffff != 1:
        raise ValueError('Expected an Ethernet PCAP')
    lengths, directions = [], []
    while len(lengths) < MAX_CAPTURE_PACKETS:
        record = stream.read(16)
        if not record:
            break
        _, _, captured, _ = struct.unpack(order + 'IIII', record)
        if captured > 2**20:
            raise ValueError('Unexpected PCAP record size')
        frame = stream.read(captured)
        if len(frame) != captured:
            raise ValueError('Truncated PCAP')
        if len(frame) < 34 or device not in (frame[:6], frame[6:12]):
            continue
        protocol = frame[12:14]
        ip = 14
        while protocol in (b'\x81\x00', b'\x88\xa8') and len(frame) >= ip + 4:
            protocol = frame[ip+2:ip+4]
            ip += 4
        if protocol != b'\x08\x00' or len(frame) < ip + 20 or frame[ip] >> 4 != 4:
            continue
        size = int.from_bytes(frame[ip+2:ip+4], 'big') - 4 * (frame[ip] & 15)
        if frame[ip+9] in (6, 17) and 0 < size <= 1500:
            lengths.append(size)
            directions.append(1 if frame[6:12] == device else -1)
    return tuple(lengths), tuple(directions)


def read_captures(archive):
    rows, counts = {}, Counter()
    with ZipFile(archive) as data:
        names = sorted(PurePosixPath(name) for name in data.namelist()
                       if '__MACOSX' not in PurePosixPath(name).parts)
        devices = {}
        for name in names:
            if name.name != '_iotdevice-mac.txt':
                continue
            match = MAC.search(data.read(name.as_posix()))
            if match is not None:
                devices[name.parent] = bytes.fromhex(match[0].decode('ascii').replace(':', '').replace('-', ''))
        for name in names:
            if name.suffix.lower() != '.pcap' or name.parent not in devices or '-STA' not in name.stem:
                continue
            counts['pcap_inputs'] += 1
            with data.open(name.as_posix()) as stream:
                key = parse_trace(stream, devices[name.parent])
            if len(key[0]) < 8:
                counts['short_captures'] += 1
                continue
            row = (name.parent.name, name.name, key)
            if key not in rows:
                rows[key] = row
            elif rows[key] is not None and rows[key][0] != row[0]:
                rows[key] = None
                counts['ambiguous_sequences'] += 1
            else:
                counts['exact_overlaps'] += 1
    unique = [row for row in rows.values() if row is not None]
    labels = Counter(row[0] for row in unique)
    retained = [row for row in unique if labels[row[0]] >= 5]
    if len({row[0] for row in retained}) < 2:
        raise ValueError(f'Need at least two device directories with five unique valid captures: {labels}')
    return retained, dict(counts)


def features(lengths):
    packet_counts = (lengths > 0).sum(axis=1)
    bytes_seen = lengths.sum(axis=1)
    bins = [((lengths >= lo) & (lengths < hi)).sum(axis=1)
            for lo, hi in zip((1, 32, 64, 96, 128, 256, 512, 1024),
                              (32, 64, 96, 128, 256, 512, 1024, 1501))]
    return np.column_stack((packet_counts, bytes_seen, bytes_seen / packet_counts, lengths.max(axis=1),
                            *bins, lengths[:, :32]))


def transform(actor, lengths, directions, actions, seed):
    inputs, directions, actions = map(torch.as_tensor, (lengths, directions, actions))
    seeds = np.random.default_rng(seed).integers(0, 2**32, size=len(lengths))
    outputs, extra = [], []
    with torch.inference_mode():
        for start in range(0, len(lengths), iscx.BATCH):
            batch = slice(start, start + iscx.BATCH)
            adjusted, _, overhead = actor.apply_patch(actions[batch], inputs[batch], directions[batch],
                                                     row_seeds=seeds[batch])
            outputs.append(adjusted.numpy())
            extra.append(overhead)
    return np.concatenate(outputs), np.concatenate(extra)


def run(archive, output, baseline, combined):
    found, parse_counts = read_captures(archive)
    labels = np.asarray([row[0] for row in found])
    lengths = np.zeros((len(found), PAD_WIDTH), dtype=np.int64)
    directions = np.zeros_like(lengths)
    for index, (_, _, (sizes, signs)) in enumerate(found):
        lengths[index, :len(sizes)] = sizes
        directions[index, :len(signs)] = signs
    train, test = train_test_split(np.arange(len(labels)), stratify=labels, test_size=.25, random_state=SEED)
    test = np.sort(test)
    classifier = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4, class_weight='balanced')
    classifier.fit(features(lengths[train]), labels[train])
    print(f'Split: {len(train)} clean training captures, {len(test)} test captures, '
          f'{len(set(labels))} device directories', flush=True)
    torch.set_num_threads(4)
    selection_path = combined / 'cuda-source' / 'position_selection.json'
    rules = load_position_rules(selection_path)
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    frozen = np.asarray([selection['templates'][selection['template_order'][i]]
                         for i in selection['chosen']['position_windows']['policy']])
    test_sizes, test_directions = lengths[test], directions[test]
    original_bytes = int(test_sizes.sum())
    first_groups = np.searchsorted(rules[0], test_sizes[:, 0], side='right')

    records = []
    def score(method, seed, x, total_extra):
        prediction = classifier.predict(features(x))
        row = {'method': method, 'simulation_seed': seed, 'test_captures': len(test),
               'accuracy': accuracy_score(labels[test], prediction),
               'balanced_accuracy': balanced_accuracy_score(labels[test], prediction),
               'estimated_overhead': total_extra / original_bytes}
        records.append(row)
        print(f'{method} seed={seed} accuracy={row["accuracy"]:.2%} overhead={row["estimated_overhead"]:.2%}',
              flush=True)

    score('no_defense', '', test_sizes, 0)
    # Materialize the same released simulator used for the ISCX fixed-seed evaluation.
    _, _, _, actor = iscx.load_experiment(output)
    banks = {}
    checkpoint_hashes = {}
    for name, checkpoint_root in (('released', baseline), ('position_per_trace', combined)):
        checkpoint = checkpoint_root / 'training' / 'epoch-0500.pth'
        checkpoint_hashes[name] = digest(checkpoint)
        actor.mind.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        banks[name], _ = iscx.make_templates(actor)
    for seed in EVAL_SEEDS:
        starts = np.random.RandomState(seed).randint(0, 8, size=len(test))
        action_sets = {
            'released': banks['released'][starts],
            'frozen_position': frozen[first_groups],
            'position_per_trace': apply_position_rules(banks['position_per_trace'][starts],
                                                       test_sizes[:, 0], rules),
        }
        for method, actions in action_sets.items():
            x, overhead = transform(actor, test_sizes, test_directions, actions, seed)
            score(method, seed, x, int(overhead.sum()))

    metric_keys = ('accuracy', 'balanced_accuracy', 'estimated_overhead')
    summary = []
    for method in dict.fromkeys(row['method'] for row in records):
        rows = [row for row in records if row['method'] == method]
        summary.append({'method': method, 'evaluations': len(rows), 'test_captures': len(test),
                        **{key: float(np.mean([row[key] for row in rows])) for key in metric_keys}})
    save_csv(output / 'per_seed.csv', tuple(records[0]), records)
    save_csv(output / 'summary.csv', tuple(summary[0]), summary)
    save_csv(output / 'capture_split.csv', ('split', 'device_directory', 'capture'),
             [{'split': split, 'device_directory': found[i][0], 'capture': found[i][1]}
              for split, indices in (('train',train),('test',test)) for i in indices])
    data_sha256 = digest(archive)
    (output / 'run.json').write_text(json.dumps({
        'dataset': 'IoT Sentinel setup captures (Aalto University)',
        'dataset_doi': '10.24342/285a9b06-de31-4d8b-88e9-5bdba46cc161',
        'paper_replication': False, 'archive_sha256': data_sha256,
        'archive_source': MIRROR_SOURCE if data_sha256 == MIRROR_SHA256 else str(archive),
        'training_captures': len(train), 'test_captures': len(test),
        'retained_device_directories': dict(sorted(Counter(labels).items())),
        'capture_filters': parse_counts, 'seed': SEED, 'simulation_seeds': EVAL_SEEDS,
        'defense_training': 'frozen ISCX checkpoint or archived action template',
        'classifier': 'Random Forest over packet lengths; trained on clean IoT Sentinel training captures',
        'size_direction': 'IPv4 payload length including the TCP/UDP header; outbound +1, inbound -1',
        'max_original_packets': MAX_CAPTURE_PACKETS, 'baseline': str(baseline), 'combined': str(combined),
        'position_thresholds': rules[0].tolist(),
        'test_position_group_counts': np.bincount(first_groups, minlength=len(rules[0]) + 1).tolist(),
        'checkpoint_sha256': checkpoint_hashes, 'position_selection_sha256': digest(selection_path),
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Transfer evaluation complete: {output / "summary.csv"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='iot-sentinel-transfer-01')
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.tag):
        parser.error('Use a tag made of letters, numbers, underscores or hyphens')
    for required in (BASELINE / 'training/epoch-0500.pth', COMBINED / 'training/epoch-0500.pth',
                     COMBINED / 'cuda-source/position_selection.json'):
        if not required.is_file():
            parser.error(f'Missing archived result {required}. Pull the latest main branch.')
    archive = get_archive(args.archive.resolve())
    for item in FILES.items():
        fetch_file(item)
    output = ROOT / 'results' / args.tag
    output.mkdir(parents=True, exist_ok=False)
    run(archive, output, BASELINE, COMBINED)


if __name__ == '__main__':
    main()

