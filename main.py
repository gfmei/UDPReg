import argparse
import json
from pathlib import Path
import shutil

import torch
from easydict import EasyDict
from torch import optim

from datasets.dataloader import get_dataloader, get_datasets
from lib.trainer import Trainer, UnSupTrainer
from lib.utils import load_config, setup_seed
from models import build_model


def main():
    parser = argparse.ArgumentParser(description='Train or evaluate UDPReg.')
    parser.add_argument('config', help='Path to a YAML configuration.')
    parser.add_argument('--root', help='Override the dataset root.')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--mode', choices=('train', 'val', 'test'))
    parser.add_argument('--pretrain', help='Override the checkpoint path; use an empty string to start fresh.')
    parser.add_argument('--snapshot-dir', help='Override the experiment output directory.')
    parser.add_argument('--seed', type=int, help='Set the model and data-augmentation random seed.')
    parser.add_argument('--batch-size', type=int,
                        help='Registration pairs per batch; the sparse encoder processes them together.')
    parser.add_argument('--iter-size', type=int,
                        help='Batches accumulated per optimizer step.')
    parser.add_argument('--max-input-points', type=int)
    parser.add_argument('--self-view-probability', type=float,
                        help='Replace this fraction of training pairs with two generated views of one cloud.')
    parser.add_argument('--self-view-crop', action='store_true', default=None)
    parser.add_argument('--self-view-noise', type=float,
                        help='Independent coordinate-noise amplitude for generated training views.')
    parser.add_argument('--self-view-keep-probability',type=float,
                        help='Independently retain this fraction of each generated view.')
    parser.add_argument('--self-view-overlap-weight', dest='w_self_view_overlap', type=float)
    parser.add_argument('--self-view-overlap-range', nargs=2, type=float, metavar=('MIN', 'MAX'),
                        help='Control shared/smaller overlap for generated crops only; requires --self-view-crop.')
    parser.add_argument('--self-view-unmatched-samples', type=int,
                        help='Additional non-overlapping generated points used as contrastive negatives.')
    parser.add_argument('--pose-teacher', choices=('least_squares', 'consensus', 'fpfh'))
    parser.add_argument('--superpoint-weight', dest='w_superpoint_consistency', type=float)
    parser.add_argument('--superpoint-matching', action='store_true', default=None)
    parser.add_argument('--neighbor-backend', dest='gmm_neighbor_backend', choices=('auto','exact','multicurve'))
    parser.add_argument('--self-transport-prior', choices=('uniform','overlap'))
    parser.add_argument('--registration-readout',choices=('legacy','conditional'))
    parser.add_argument('--component-matching', dest='registration_component_matching',
                        choices=('mutual', 'threshold'))
    parser.add_argument('--max-train-seconds', type=float, help='Limit training time and save the final checkpoint.')
    parser.add_argument('--no-amp', action='store_true', help='Disable CUDA mixed precision.')
    args = parser.parse_args()
    config = EasyDict(load_config(args.config))
    config.training_regime = config.get('training_regime', 'unsupervised')
    if config.dataset != 'indoor':
        raise ValueError('Supported dataset: indoor (3DMatch/3DLoMatch)')
    if config.training_regime not in ('unsupervised', 'supervised_legacy'):
        raise ValueError('training_regime must be unsupervised or explicitly supervised_legacy')
    for name in ('root', 'mode', 'pretrain', 'seed', 'batch_size', 'iter_size', 'max_input_points', 'max_train_seconds',
                 'self_view_probability', 'gmm_neighbor_backend', 'self_transport_prior','registration_readout',
                 'registration_component_matching',
                 'self_view_crop', 'self_view_noise', 'self_view_keep_probability', 'w_self_view_overlap', 'pose_teacher',
                 'self_view_overlap_range', 'self_view_unmatched_samples',
                 'w_superpoint_consistency', 'superpoint_matching'):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    if args.no_amp:
        config.amp = False
    setup_seed(config.get('seed', 0))
    use_cuda = args.device == 'cuda' or (args.device == 'auto' and config.gpu_mode and torch.cuda.is_available())
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; use --device cpu')
    config.gpu_mode = use_cuda
    if not use_cuda:
        raise RuntimeError('The spconv backbone requires CUDA.')
    config.snapshot_dir = args.snapshot_dir or str(Path('snapshot') / config.exp_dir)
    config.tboard_dir = str(Path(config.snapshot_dir) / 'tensorboard')
    config.save_dir = str(Path(config.snapshot_dir) / 'checkpoints')
    for directory in (config.snapshot_dir, config.tboard_dir, config.save_dir):
        Path(directory).mkdir(parents=True, exist_ok=True)
    with (Path(config.snapshot_dir) / 'config.json').open('w') as handle:
        json.dump(config, handle, indent=4)
    config.device = torch.device('cuda' if use_cuda else 'cpu')

    if config.mode == 'train':
        for directory in ('models', 'datasets', 'lib', 'segmentator'):
            shutil.copytree(directory, Path(config.snapshot_dir) / directory, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2('main.py', config.snapshot_dir)

    unsupervised = config.get('training_regime', 'supervised_legacy') == 'unsupervised'
    if config.mode == 'test' and not unsupervised:
        raise ValueError('Benchmark evaluation requires an unsupervised checkpoint; use scripts/evaluate_registration.py')
    if unsupervised and config.mode == 'test':
        if config.dataset != 'indoor':
            raise ValueError('The unsupervised correspondence evaluator currently supports 3DMatch/3DLoMatch.')
        from scripts.evaluate_registration import evaluate
        evaluation = argparse.Namespace(config=Path(args.config), checkpoint=Path(config.pretrain),
            root=config.root, output=Path(config.snapshot_dir) / ('eval_' + config.benchmark),
            benchmark=config.benchmark, method='udp', max_pairs=config.get('eval_pairs', 0),
            device=str(config.device), workers=config.num_workers, threads=4,
            keypoints=config.get('registration_correspondences', 1000), seed=0,
            ransac_distance=.05, ransac_iterations=50000, clusters=config.n_clu,
            gmm_k=config.gmm_knn_k, gmm_window=config.gmm_candidate_window, gmm_iterations=config.gmm_iterations,
            no_amp=not config.get('amp', True), config_overrides={
                'gmm_neighbor_backend':config.get('gmm_neighbor_backend','auto'),
                'superpoint_matching':config.get('superpoint_matching',False),
                'registration_component_matching':config.get('registration_component_matching', 'mutual'),
                'registration_readout':config.get('registration_readout','legacy')})
        evaluate(evaluation)
        return
    if unsupervised:
        from models.model import UDPReg
        config.model = UDPReg(config)
    else:
        config.model = build_model(config)
    optimizer_name = config.optimizer
    if optimizer_name == 'SGD':
        config.optimizer = optim.SGD(config.model.parameters(), lr=config.lr,
                                     momentum=config.momentum, weight_decay=config.weight_decay)
    elif optimizer_name == 'ADAM':
        config.optimizer = optim.Adam(config.model.parameters(), lr=config.lr,
                                      betas=(0.9, 0.999), weight_decay=config.weight_decay)
    elif optimizer_name == 'ADAMW':
        config.optimizer = optim.AdamW(config.model.parameters(), lr=config.lr,
                                       betas=(0.9, 0.999), weight_decay=config.weight_decay)
    else:
        raise ValueError(f'unknown optimizer: {optimizer_name}')
    if config.get('scheduler', 'ExpLR') == 'StepLR':
        config.scheduler = optim.lr_scheduler.StepLR(config.optimizer,
            step_size=config.get('lr_step_size', 70), gamma=config.scheduler_gamma)
    else:
        config.scheduler = optim.lr_scheduler.ExponentialLR(config.optimizer, gamma=config.scheduler_gamma)

    train_set, val_set, test_set = get_datasets(config)
    config.train_loader = config.val_loader = config.test_loader = None
    splits = [('train', train_set), ('val', val_set)] if config.mode == 'train' else [
        (config.mode, val_set if config.mode == 'val' else test_set)]
    for split, dataset in splits:
        config[split + '_loader'] = get_dataloader(dataset, batch_size=config.batch_size,
                                                   shuffle=split == 'train', num_workers=config.num_workers)
    if unsupervised:
        from lib.unsupervised_loss import UnsupervisedDistributionLoss
        config.desc_loss = UnsupervisedDistributionLoss(config)
    else:
        from lib.loss import MetricLoss
        config.desc_loss = MetricLoss(config)
    trainer = UnSupTrainer(config) if unsupervised else Trainer(config)
    try:
        if config.mode == 'train':
            trainer.train()
        elif config.mode == 'val':
            trainer.eval()
    finally:
        trainer.writer.close()
        trainer.logger.close()


if __name__ == '__main__':
    main()
