"""Measure descriptor repeatability on generated rigid views of held-out clouds."""

import argparse
from functools import partial
import json
from pathlib import Path
import pickle
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from easydict import EasyDict
import numpy as np
import torch

from datasets.dataloader import collate_fn_descriptor
from datasets.indoor import IndoorDataset
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from lib.utils import load_config, setup_seed
from models.model import UDPReg


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2 ** 32)


def evaluate(args):
    if args.max_pairs < 1:
        raise ValueError('max-pairs must be positive')
    setup_seed(args.seed)
    torch.set_num_threads(4)
    config = EasyDict(load_config(args.config))
    config.update(training_regime='unsupervised', compute_superpoints=False, w_superpoint_consistency=0.,
                  self_view_probability=1., max_input_points=0, pseudo_view_info=None,
                  augment_noise=getattr(args,'noise',.005),self_view_noise=getattr(args,'noise',.005),
                  self_view_keep_probability=getattr(args,'keep_probability',1.))
    if getattr(args, 'superpoint_matching', None) is not None:
        config.superpoint_matching = args.superpoint_matching
    if getattr(args,'partial_views',False):
        config.self_view_crop=True
        config.augmentation_seed=args.seed
    if getattr(args, 'overlap_range', None) is not None:
        config.self_view_crop = True
        config.augmentation_seed = args.seed
        config.self_view_overlap_range = args.overlap_range
    if args.root:
        config.root = args.root
    if args.neighbor_backend:
        config.gmm_neighbor_backend = args.neighbor_backend
    with args.pairs.open('rb') as handle:
        original = pickle.load(handle)
    info = {key: original[key][:args.max_pairs] for key in ('src', 'tgt')}
    dataset = IndoorDataset(info, config, data_augmentation=True)
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=args.workers,
        generator=generator, worker_init_fn=seed_worker,
        collate_fn=partial(collate_fn_descriptor, config=config))
    device = torch.device(args.device)
    model = UDPReg(config).to(device).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint.get('training_regime') != 'unsupervised':
        raise ValueError('Only verified unsupervised checkpoints can be evaluated')
    model.load_state_dict(checkpoint['state_dict'])
    del checkpoint
    objective = UnsupervisedDistributionLoss(config)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            assert bool(batch.pop('self_view'))
            generated_pairs=batch.pop('self_view_pairs',None)
            assert set(batch).isdisjoint(('rot', 'trans', 'correspondences'))
            batch = {key: [value.to(device) for value in values] if isinstance(values, list)
                     else values.to(device) for key, values in batch.items()}
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            output = model(batch)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            inference_seconds = time.perf_counter() - started
            output['self_view'] = True
            if generated_pairs is not None:
                generated_pairs=generated_pairs.to(device)
                output['self_view_pairs']=generated_pairs
            loss, _, repeatability, cosine = objective.self_view_loss(output)
            source, target, pose = output['source'], output['target'], output['pose']
            source_ids,target_ids=(generated_pairs.unbind(-1) if generated_pairs is not None else
                (torch.arange(len(source['points']),device=device),torch.arange(len(target['points']),device=device)))
            aligned = source['points'][source_ids] @ pose[:3, :3].T + pose[:3, 3]
            identity_rmse = (aligned - target['points'][target_ids]).square().sum(-1).mean().sqrt()
            rows.append(dict(cloud=info['src'][index], input_points=len(source['points']),
                loss=float(loss), repeatability=float(repeatability), positive_cosine=float(cosine),
                estimated_pose_valid=bool(output['pose_valid']),
                augmentation_pose_rmse_m=float(identity_rmse), inference_seconds=inference_seconds))
            if args.matching_mode:
                from scripts.matching_diagnostic import score_generated_matching
                modes=('legacy','conditional','nn','mnn') if args.matching_mode=='all' else (args.matching_mode,)
                rows[-1]['matching']={mode:score_generated_matching(model,output,mode,1000,args.seed+index,generated_pairs)
                                      for mode in modes}
            rows[-1].update(target_points=len(target['points']), shared_points=len(source_ids),
                shared_fraction_of_smaller=len(source_ids) / min(len(source['points']), len(target['points'])))
    summary = dict(checkpoint=str(args.checkpoint.resolve()), pairs=len(rows), seed=args.seed,
        full_benchmark=False, input_voxel_size_m=config.input_voxel_size, input_point_count_cap=None,
        augmentation_noise=getattr(args,'noise',.005),
        generated_point_keep_probability=getattr(args,'keep_probability',1.),
        generated_partial_views=config.get('self_view_crop',False),
        superpoint_matching=config.get('superpoint_matching',False),
        generated_overlap_range=config.get('self_view_overlap_range'),
        mean_shared_fraction_of_smaller=float(np.mean([row['shared_fraction_of_smaller'] for row in rows])),
        augmentation_seed=config.get('augmentation_seed'),
        pose_teacher=config.get('pose_teacher','least_squares'),
        neighbor_backend=model.posterior.neighbor_backend,
        correspondence_sample_budget=config.get('self_view_samples', 512),
        repeatability_radius_m=config.get('self_view_exclusion_radius', .1),
        mean_repeatability=float(np.mean([row['repeatability'] for row in rows])),
        mean_positive_cosine=float(np.mean([row['positive_cosine'] for row in rows])),
        mean_contrastive_loss=float(np.mean([row['loss'] for row in rows])),
        estimated_pose_valid_fraction=float(np.mean([row['estimated_pose_valid'] for row in rows])),
        median_augmentation_pose_rmse_m=float(np.median([row['augmentation_pose_rmse_m'] for row in rows])),
        mean_points_per_cloud=float(np.mean([row['input_points'] for row in rows])),
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type=='cuda' else None,
        records=rows)
    if args.matching_mode:
        summary['matching']={mode:dict(
            mean_inlier_ratio=float(np.mean([row['matching'][mode]['inlier_ratio'] for row in rows])),
            mean_correspondences=float(np.mean([row['matching'][mode]['used_correspondences'] for row in rows])),
            pose_success_fraction=float(np.mean([row['matching'][mode]['success'] for row in rows])),
            median_pose_rmse_m=float(np.median([row['matching'][mode]['pose_rmse_m'] for row in rows])))
            for mode in rows[0]['matching']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key!='records'}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/train/indoor.yaml')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root')
    parser.add_argument('--neighbor-backend', choices=('auto','exact','multicurve'))
    parser.add_argument('--matching-mode',choices=('legacy','conditional','nn','mnn','all'))
    parser.add_argument('--partial-views',action='store_true')
    parser.add_argument('--superpoint-matching', action='store_true', default=None)
    parser.add_argument('--overlap-range', nargs=2, type=float, metavar=('MIN', 'MAX'))
    parser.add_argument('--max-pairs', type=int, default=16)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--noise',type=float,default=.005,
                        help='Use a fixed diagnostic noise amplitude across training configurations.')
    parser.add_argument('--keep-probability',type=float,default=1.,
                        help='Independently thin generated diagnostic views after cropping.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
