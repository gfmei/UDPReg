"""Prepare a four-arm, single-epoch unsupervised partial-view comparison."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

from scripts.prepare_development_split import cloud_identity, clouds


def prepare(args):
    if args.train_pairs < 1 or args.seconds_per_arm <= 0:
        raise ValueError('Pair count and time limit must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use an empty output directory to preserve earlier experiments')
    with args.train_info.open('rb') as handle:
        train = pickle.load(handle)
    with args.val_info.open('rb') as handle:
        validation = pickle.load(handle)
    validation = {key: list(validation[key]) for key in ('src', 'tgt')}
    held_out = clouds(validation)
    eligible = [i for i, (a, b) in enumerate(zip(train['src'], train['tgt']))
                if cloud_identity(a) not in held_out and cloud_identity(b) not in held_out]
    if len(eligible) < args.train_pairs:
        raise ValueError('Not enough training pairs after cloud isolation')
    indices = np.random.default_rng(args.seed).choice(len(eligible), args.train_pairs, replace=False)
    selected = [eligible[int(i)] for i in indices]
    pairs = {key: [train[key][i] for i in selected] for key in ('src', 'tgt')}
    assert not clouds(pairs) & held_out
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state.get('training_regime') != 'unsupervised':
        raise ValueError('The initial checkpoint must be verified as unsupervised')
    epoch = int(state['epoch']) + 1
    del state
    base = yaml.safe_load(args.config.read_text())
    base['misc'].update(pretrain=str(args.checkpoint.resolve()), verbose=False, snapshot_freq=0)
    base['optimiser'].update(max_epoch=epoch, max_train_seconds=args.seconds_per_arm)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('train_pairs', pairs), ('val_pairs', validation)]:
        with (args.output/(name+'.pkl')).open('wb') as handle:
            pickle.dump(data, handle)
    base['dataset'].update(train_info=str((args.output/'train_pairs.pkl').resolve()),
        val_info=str((args.output/'val_pairs.pkl').resolve()), self_view_probability=.25,
        augmentation_seed=args.seed, max_input_points=0, registration_readout='conditional')
    base['loss']['self_transport_prior'] = 'overlap'
    arms = [('control', False, 'least_squares'), ('partial', True, 'least_squares'),
            ('consensus', False, 'consensus'), ('combined', True, 'consensus')]
    for name, crop, teacher in arms:
        config = copy.deepcopy(base)
        config['dataset'].update(self_view_crop=crop, self_view_crop_min=.45, self_view_crop_max=.8)
        config['loss'].update(pose_teacher=teacher, w_self_view_overlap=.1 if crop else 0.)
        folder = args.output/name
        folder.mkdir()
        (folder/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    plan = dict(training_regime='unsupervised', train_pairs=len(pairs['src']),
        validation_pairs=len(validation['src']), shared_clouds=0, seed=args.seed,
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        seconds_per_arm=args.seconds_per_arm, arms=[arm[0] for arm in arms],
        real_annotation_fields_used=False, input_point_count_cap=None,
        augmentation_seed_scope='One-epoch ablation only; omit it in ordinary multi-epoch training.')
    (args.output/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    (args.output/'train_indices.json').write_text(json.dumps(selected)+'\n')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train/indoor.yaml'))
    parser.add_argument('--train-info', type=Path, required=True)
    parser.add_argument('--val-info', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-pairs', type=int, default=1280)
    parser.add_argument('--seconds-per-arm', type=float, default=420)
    parser.add_argument('--seed', type=int, default=20261127)
    print(json.dumps(prepare(parser.parse_args()), indent=2))


if __name__ == '__main__':
    main()
