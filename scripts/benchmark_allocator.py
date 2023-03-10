"""Compare CUDA allocator reservation on identical augmented training steps.

Probe weights are disposable and never replace the evaluated checkpoint.
Run this after accuracy evaluation, with no other GPU work in progress.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import torch
import yaml


def measure(args):
    if args.pairs < 1 or args.seconds_per_probe <= 0:
        raise ValueError('pairs must be positive')
    if args.output.exists() and not args.summarize_existing:
        raise ValueError('Use a new output file to preserve previous measurements')
    config = yaml.safe_load(args.config.read_text())
    dataset = config['dataset']
    with Path(dataset['train_info']).open('rb') as handle:
        original = pickle.load(handle)
    if len(original['src']) < args.pairs:
        raise ValueError('Requested more pairs than the configured dataset contains')
    initial_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint.get('training_regime') != 'unsupervised':
        raise ValueError('The checkpoint must be verified as unsupervised')
    epoch = int(checkpoint['epoch']) + 1
    del checkpoint
    folder = args.output.with_suffix('')
    if args.summarize_existing:
        if not folder.is_dir():
            raise ValueError('No existing probe directory to summarize')
    else:
        folder.mkdir(parents=True)
    pairs = {key: list(original[key][:args.pairs]) for key in ('src', 'tgt')}
    pair_file = folder/'pairs.pkl'
    if not args.summarize_existing:
        with pair_file.open('wb') as handle:
            pickle.dump(pairs, handle)
    else:
        with pair_file.open('rb') as handle:
            assert pickle.load(handle) == pairs
    config['misc'].update(pretrain=str(args.checkpoint.resolve()), verbose=False, snapshot_freq=0)
    config['optimiser'].update(max_epoch=epoch, max_train_seconds=args.seconds_per_probe)
    dataset.update(train_info=str(pair_file.resolve()), max_input_points=0)
    config_file = folder/'config.yaml'
    if not args.summarize_existing:
        config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    else:
        assert yaml.safe_load(config_file.read_text()) == config
    source = Path(__file__).resolve().parents[1]
    results = {}
    for name, setting in [('native', 'backend:native'),
                          ('expandable', 'backend:native,expandable_segments:True')]:
        output = folder/name
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                   PYTORCH_CUDA_ALLOC_CONF=setting)
        # Newer PyTorch aliases must not override the explicit setting.
        env.pop('PYTORCH_ALLOC_CONF', None)
        log = folder/(name+'.log')
        if not args.summarize_existing:
            with log.open('w') as handle:
                subprocess.run([sys.executable, 'main.py', str(config_file.resolve()), '--device', 'cuda',
                                '--snapshot-dir', str(output.resolve())], cwd=source, env=env,
                               stdout=handle, stderr=subprocess.STDOUT, check=True)
        rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
        train = [row for row in rows if row['phase'] == 'train'][0]
        assert train['pairs'] == args.pairs
        results[name] = dict(allocator_setting=setting, measurement=train,
            supported='expandable_segments not supported' not in log.read_text(),
            log=str(log.resolve()))
    inputs = {name: {key: value for key, value in row['measurement']['input_points'].items()
                     if key != 'points_per_second'} for name, row in results.items()}
    assert inputs['native'] == inputs['expandable']
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == initial_hash
    record = dict(scope='Isolated resource probes, not accuracy training or convergence evidence.',
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=initial_hash,
        evaluated_checkpoint_modified=False, pairs=args.pairs, augmentation=True,
        gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, input_voxel_size_m=dataset['input_voxel_size'],
        input_point_count_cap=None, results=results,
        timing_note='One paired probe; includes all steps and cold process/model state. No statistical speedup claim.',
        reference='https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=128)
    parser.add_argument('--seconds-per-probe',type=float,default=120)
    parser.add_argument('--summarize-existing',action='store_true',
                        help='Validate and summarize saved measurements without training again.')
    result = measure(parser.parse_args())
    print(json.dumps({name: row['measurement']['peak_reserved_mib']
                      for name, row in result['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
