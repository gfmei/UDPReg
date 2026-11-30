import importlib.abc
import importlib.util
from functools import partial
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict


SPCONV_AVAILABLE = importlib.util.find_spec('spconv') is not None


class RejectExtensions(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('cpp_wrappers', 'torch_cluster', 'cupy', 'cuml', 'libsegmentator', 'open3d')):
            raise ImportError(f'extension must not be imported by the indoor pipeline: {fullname}')


def config():
    from lib.utils import load_config
    cfg = EasyDict(load_config(str(Path(__file__).resolve().parents[1] / 'configs/train/indoor.yaml')))
    cfg.update(training_regime='supervised_legacy', backbone='spconv', gnn_feats_dim=32, final_feats_dim=8,
               augment_noise=0, input_voxel_size=0, input_voxel_method='barycenter',
               prevoxelized_input=False, pointcloud_suffix='.pth')
    cfg.update(pos_margin=.1, neg_margin=1.4, pos_radius=.0375, safe_radius=.1,
               matchability_radius=.05, w_circle_loss=1., w_overlap_loss=1., w_saliency_loss=0.)
    return cfg


def small_sparse_config():
    cfg = config()
    cfg.update(input_voxel_size=.02, sparse_channels=[8, 16, 24, 32], sparse_decoder_channels=[8, 16, 24],
               sparse_stem_kernel_size=5)
    return cfg


def identity_sample(count, seed):
    points = np.random.default_rng(seed).uniform(-0.4, 0.4, (count, 3)).astype(np.float32)
    return (points, points, np.ones((count, 1)), np.ones((count, 1)), np.eye(3), np.zeros(3),
            torch.arange(count)[:, None].repeat(1, 2), points, points, torch.ones(1))


def to_cuda(batch):
    return {key: [item.cuda() for item in value] if isinstance(value, list) else value.cuda()
            for key, value in batch.items()}


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.reject = RejectExtensions()
        sys.meta_path.insert(0, cls.reject)

    @classmethod
    def tearDownClass(cls):
        sys.meta_path.remove(cls.reject)

    def test_indoor_dataset_and_sparse_collate(self):
        from datasets.dataloader import collate_fn_descriptor, get_dataloader
        from datasets.indoor import IndoorDataset
        cfg = config()
        cfg.compute_superpoints = True
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            rng = np.random.default_rng(10)
            points = rng.uniform(-0.4, 0.4, (128, 3)).astype(np.float32)
            torch.save(points, Path(directory) / 'src.pth')
            torch.save(torch.from_numpy(points.copy()), Path(directory) / 'tgt.pth')
            infos = dict(rot=[np.eye(3)], trans=[np.zeros(3)], src=['src.pth'], tgt=['tgt.pth'])
            dataset = IndoorDataset(infos, cfg, data_augmentation=False)
            sample = dataset[0]
            self.assertEqual(len(sample), 12)
            self.assertFalse((Path(directory) / 'src.ply').exists())
            cfg.input_voxel_size = .02
            batch = collate_fn_descriptor([sample], cfg)
            self.assertEqual(len(batch['voxel_inverse']), 256)
            self.assertEqual(tuple(batch['correspondences'].shape[1:]), (2,))
            batch = next(iter(get_dataloader(dataset, num_workers=0, shuffle=False)))
            self.assertEqual(batch['features'].shape, (256, 1))

    def test_legacy_ten_field_samples_collate(self):
        from datasets.dataloader import collate_fn_descriptor
        points = np.random.default_rng(0).normal(size=(32, 3)).astype(np.float32)
        sample = (points, points, np.ones((32, 1)), np.ones((32, 1)), np.eye(3), np.zeros(3),
                  torch.empty(0, 2, dtype=torch.long), points, points, torch.ones(1))
        cfg = config()
        cfg.input_voxel_size = .02
        batch = collate_fn_descriptor([sample], cfg)
        self.assertEqual(tuple(batch['spts'][0].shape), (64, 0))
        self.assertEqual(tuple(batch['correspondences'].shape), (0, 2))

    def test_loss_handles_empty_and_single_correspondence(self):
        from lib.loss import MetricLoss
        points = torch.tensor([[0., 0, 0], [1., 0, 0]])
        for matches in (torch.empty(0, 2, dtype=torch.long), torch.tensor([[0, 0]])):
            feats = F.normalize(torch.randn(4, 8), dim=1).requires_grad_()
            overlap = torch.full((4,), 0.5, requires_grad=True)
            saliency = torch.full((4,), 0.5, requires_grad=True)
            stats = MetricLoss(config())(points, points, feats[:2], feats[2:], matches,
                                         torch.eye(3), torch.zeros(3, 1), overlap, saliency)
            loss = stats['circle_loss'] + stats['overlap_loss'] + stats['saliency_loss']
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_inactive_saliency_search_preserves_training_objective_and_gradients(self):
        from lib.loss import MetricLoss
        points = torch.rand(23, 3)
        correspondence = torch.arange(23)[:, None].repeat(1, 2)
        features = torch.randn(46, 8, requires_grad=True)
        overlap = torch.full((46,), .5, requires_grad=True)
        saliency = torch.full((46,), .5, requires_grad=True)
        values, gradients = [], []
        for compute_saliency in (True, False):
            stats = MetricLoss(config())(points, points, features[:23], features[23:], correspondence,
                torch.eye(3), torch.zeros(3, 1), overlap, saliency, compute_saliency=compute_saliency)
            objective = stats['circle_loss'] + stats['overlap_loss']
            values.append(objective.detach())
            gradients.append(torch.autograd.grad(objective, (features, overlap)))
        torch.testing.assert_close(values[0], values[1])
        for first, second in zip(*gradients):
            torch.testing.assert_close(first, second)

    @unittest.skipUnless(SPCONV_AVAILABLE and torch.cuda.is_available(), 'spconv and CUDA are required')
    def test_cuda_sparse_model_metric_loss_amp_backward(self):
        from datasets.dataloader import collate_fn_descriptor
        from lib.loss import MetricLoss
        from models import build_model
        cfg = small_sparse_config()
        batch = to_cuda(collate_fn_descriptor([identity_sample(128, 8)], cfg))
        model = build_model(cfg).cuda()
        with torch.cuda.amp.autocast():
            features, overlap, saliency = model(batch)
        stats = MetricLoss(cfg)(batch['src_pcd_raw'], batch['tgt_pcd_raw'], features[:128].float(), features[128:].float(),
                                batch['correspondences'], batch['rot'], batch['trans'], overlap.float(), saliency.float())
        loss = stats['circle_loss'] + stats['overlap_loss'] + stats['saliency_loss']
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    @unittest.skipUnless(SPCONV_AVAILABLE and torch.cuda.is_available(), 'spconv and CUDA are required')
    def test_trainer_epoch_and_checkpoint(self):
        from datasets.dataloader import collate_fn_descriptor
        from lib.loss import MetricLoss
        from lib.trainer import Trainer
        from models import build_model
        cfg = small_sparse_config()
        sample = identity_sample(64, 7)
        with tempfile.TemporaryDirectory() as directory:
            cfg.update(snapshot_dir=directory, save_dir=directory, tboard_dir=directory,
                       device=torch.device('cuda'), iter_size=2, max_epoch=1, verbose=False, pretrain='',
                       checkpoint_interval_seconds=1e-12, amp=False)  # fp32, so GradScaler cannot skip the first step
            cfg.model = build_model(cfg)
            cfg.optimizer = torch.optim.SGD(cfg.model.parameters(), lr=0.001)
            cfg.scheduler = torch.optim.lr_scheduler.ExponentialLR(cfg.optimizer, gamma=0.95)
            cfg.desc_loss = MetricLoss(cfg)
            cfg.train_loader = torch.utils.data.DataLoader([sample], batch_size=1,
                collate_fn=partial(collate_fn_descriptor, config=cfg))
            cfg.val_loader = cfg.test_loader = cfg.train_loader
            trainer = Trainer(cfg)
            before = {name: value.detach().clone() for name, value in cfg.model.state_dict().items()}
            try:
                meters = trainer.inference_one_epoch(1, 'train')
                self.assertTrue(np.isfinite(meters['circle_loss'].avg))
                self.assertTrue(any(not torch.equal(before[name], value)
                                    for name, value in cfg.model.state_dict().items()))
                self.assertTrue((Path(directory) / 'model_latest.pth').exists())
                trainer.inference_one_epoch(1, 'val')
                prediction = trainer.predict(to_cuda(next(iter(cfg.val_loader))))
                self.assertTrue(all(value.dtype == torch.float32 and torch.isfinite(value).all()
                                    for value in prediction))
                trainer._snapshot(1)
                self.assertTrue((Path(directory) / 'model_1.pth').exists())
                trainer._load_pretrain(str(Path(directory) / 'model_1.pth'))
                self.assertEqual(trainer.start_epoch, 2)
                class BrokenValidation:
                    def __len__(self): return 1
                    def __getitem__(self, index): raise RuntimeError('injected validation failure')
                trainer.max_epoch = 2
                trainer.loader['val'] = torch.utils.data.DataLoader(BrokenValidation(), batch_size=1)
                with self.assertRaisesRegex(RuntimeError, 'injected validation failure'):
                    trainer.train()
                latest = torch.load(Path(directory) / 'model_latest.pth', map_location='cpu', weights_only=False)
                self.assertEqual(latest['epoch'], 2)
                for name, value in cfg.model.state_dict().items():
                    torch.testing.assert_close(latest['state_dict'][name], value.cpu())
            finally:
                trainer.writer.close()
                trainer.logger.close()


if __name__ == '__main__':
    unittest.main()
