"""Measure full-cloud model/loss/optimizer steps for spconv and KPConv."""

import argparse
import gc
import json
from pathlib import Path
import pickle
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from easydict import EasyDict
import numpy as np
import torch

from configs.models import architectures
from datasets.dataloader import get_dataloader
from datasets.indoor import IndoorDataset
from lib.utils import load_config, setup_seed
from models import build_model
from models.model import UDPReg
from lib.unsupervised_loss import UnsupervisedDistributionLoss


def measure(args, backbone):
    setup_seed(args.seed)
    config = EasyDict(load_config(args.config))
    config.training_regime = config.get('training_regime', 'unsupervised')
    config.update(backbone=backbone, mode='train', compute_superpoints=False, max_input_points=0,
                  architecture=architectures['indoor'], gpu_mode=True)
    if args.root:
        config.root = args.root
    if args.neighbor_backend:
        config.gmm_neighbor_backend = args.neighbor_backend
    with open(config.train_info, 'rb') as handle:
        full_info = pickle.load(handle)
    indices = np.linspace(0, len(full_info['src']) - 1, args.warmup + args.pairs, dtype=int)
    info = {key: [value[i] for i in indices] for key, value in full_info.items()}
    # Match exactly the same clouds/geometry across backbones. The network is
    # in training mode; only random input augmentation is disabled here.
    dataset = IndoorDataset(info, config, data_augmentation=False)
    limits = [41, 38, 38, 39] if backbone == 'kpconv' else []
    loader, _ = get_dataloader(dataset, num_workers=args.workers, shuffle=False, neighborhood_limits=limits)
    unsupervised = config.get('training_regime') == 'unsupervised'
    if config.training_regime not in ('unsupervised', 'supervised_legacy'):
        raise ValueError('Unknown training regime')
    if unsupervised and args.saliency:
        raise ValueError('--saliency is available only for explicit supervised_legacy diagnostics')
    model = (UDPReg(config) if unsupervised else build_model(config)).cuda().train()
    if unsupervised:
        loss_fn = UnsupervisedDistributionLoss(config)
    else:
        from lib.loss import MetricLoss
        loss_fn = MetricLoss(config)
    optimizer = (torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
                 if unsupervised else torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum))
    scaler = torch.cuda.amp.GradScaler()
    sizes, skips, measurements = [], 0, []
    started = None
    for index, batch in enumerate(loader):
        if index == args.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
        counts = batch['stack_lengths'][0].tolist()
        batch = {key: [value.cuda(non_blocking=True) for value in item] if isinstance(item, list)
                 else item.cuda(non_blocking=True) for key, item in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            output = model(batch)
        if unsupervised:
            stats = loss_fn(output)
            loss = stats['loss']
        else:
            features, overlap, saliency = output
            split = counts[0]
            stats = loss_fn(batch['src_pcd_raw'], batch['tgt_pcd_raw'], features[:split].float(),
                features[split:].float(), batch['correspondences'], batch['rot'], batch['trans'],
                overlap.float(), saliency.float(), compute_saliency=args.saliency)
            loss = stats['circle_loss'] + stats['overlap_loss']
            if args.saliency:
                loss = loss + stats['saliency_loss']
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{backbone} produced non-finite loss')
        scaler.scale(loss).backward()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if index >= args.warmup:
            skips += scaler.get_scale() < old_scale
            sizes.append(counts)
            measurements.append({name: float(value.detach()) if torch.is_tensor(value) else float(value)
                                 for name, value in stats.items()})
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    row = dict(backbone=backbone, pairs=len(sizes), warmup_pairs=args.warmup,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        duration_seconds=elapsed, pairs_per_second=len(sizes) / elapsed,
        points_per_second=sum(sum(pair) for pair in sizes) / elapsed,
        mean_points_per_cloud=float(np.mean(sizes)), min_points_per_cloud=int(np.min(sizes)),
        max_points_per_cloud=int(np.max(sizes)), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, amp_skipped_steps=int(skips),
        training_regime=config.get('training_regime', 'supervised_legacy'),
        neighbor_backend=config.get('gmm_neighbor_backend','auto'),
        mean_metrics={name: float(np.mean([item[name] for item in measurements])) for name in measurements[0]},
        final_losses={name:float(value) for name,value in stats.items() if 'loss' in name or name in
                      ('self_consistency','cross_consistency','local_contrastive',
                       'cross_pseudo','feature_variance','feature_covariance')})
    del loader, optimizer, model, batch, stats, loss, output
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/train/indoor.yaml')
    parser.add_argument('--root')
    parser.add_argument('--neighbor-backend', choices=('auto','exact','multicurve'))
    parser.add_argument('--backbones', nargs='+', choices=('spconv', 'kpconv'), default=['kpconv', 'spconv'])
    parser.add_argument('--pairs', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--saliency', action='store_true', help='Also supervise saliency (disabled during early training).')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1 or args.warmup < 1:
        parser.error('pairs and warmup must be positive')
    torch.set_num_threads(args.threads)
    rows = []
    for backbone in args.backbones:
        rows.append(measure(args, backbone))
        print(json.dumps(rows[-1]), flush=True)
    config = load_config(args.config)
    record = dict(gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
        input_voxel_size=config['input_voxel_size'], input_point_count_cap=None,
        clustering=dict(posterior=config.get('gmm_posterior', 'local_rope'),
                        neighbor_backend=args.neighbor_backend or config.get('gmm_neighbor_backend','auto'),
                        radius_m=config.get('gmm_radius', .4), spatial_sigma_m=config.get('gmm_spatial_sigma', .2)),
        saliency_supervision=args.saliency, augmentation=False,
        note='Training-mode steps including collation, configured objective and optimizer; different backbone parameter counts.',
        measurements=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
