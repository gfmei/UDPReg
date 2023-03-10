import importlib.abc
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict


class RejectExtensions(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('cpp_wrappers', 'torch_cluster', 'cupy', 'cuml', 'libsegmentator', 'open3d')):
            raise ImportError(f'extension must not be imported by the indoor pipeline: {fullname}')


def config():
    from configs.models import architectures
    from lib.utils import load_config
    cfg = EasyDict(load_config(str(Path(__file__).resolve().parents[1] / 'configs/train/indoor.yaml')))
    cfg.update(training_regime='supervised_legacy', backbone='kpconv', first_feats_dim=32, gnn_feats_dim=32, final_feats_dim=8,
               architecture=architectures['indoor'], augment_noise=0,
               first_subsampling_dl=0.025, dgcnn_k=10, input_voxel_size=0, input_voxel_method='barycenter',
               prevoxelized_input=False, pointcloud_suffix='.pth')
    cfg.update(pos_margin=.1, neg_margin=1.4, pos_radius=.0375, safe_radius=.1,
               matchability_radius=.05, w_circle_loss=1., w_overlap_loss=1., w_saliency_loss=0.)
    return cfg


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.reject = RejectExtensions()
        sys.meta_path.insert(0, cls.reject)

    @classmethod
    def tearDownClass(cls):
        sys.meta_path.remove(cls.reject)

    def test_indoor_dataset_collate_model_loss_and_backward(self):
        from datasets.dataloader import collate_fn_descriptor, get_dataloader
        from datasets.indoor import IndoorDataset
        from lib.loss import MetricLoss
        from models.architectures import KPFCNN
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
            batch = collate_fn_descriptor([sample], cfg, [24] * cfg.num_layers)
            loader, _ = get_dataloader(dataset, num_workers=0, shuffle=False, neighborhood_limits=[24] * cfg.num_layers)
            self.assertEqual(next(iter(loader))['features'].shape, (256, 1))
            model = KPFCNN(cfg)
            feats, overlap, saliency = model(batch, is_normal=True)
            self.assertEqual(tuple(feats.shape), (256, 8))
            self.assertTrue(torch.isfinite(feats).all())
            stats = MetricLoss(cfg)(batch['src_pcd_raw'], batch['tgt_pcd_raw'], feats[:128], feats[128:],
                                    batch['correspondences'], batch['rot'], batch['trans'], overlap, saliency)
            loss = stats['circle_loss'] + stats['overlap_loss'] + stats['saliency_loss']
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
            self.assertTrue(any(grad.abs().sum() > 0 for grad in grads))

    def test_legacy_ten_field_samples_collate(self):
        from datasets.dataloader import collate_fn_descriptor
        points = np.random.default_rng(0).normal(size=(32, 3)).astype(np.float32)
        sample = (points, points, np.ones((32, 1)), np.ones((32, 1)), np.eye(3), np.zeros(3),
                  torch.empty(0, 2, dtype=torch.long), points, points, torch.ones(1))
        batch = collate_fn_descriptor([sample], config(), [16] * 4)
        self.assertEqual(tuple(batch['spts'][0].shape), (64, 0))
        self.assertEqual(tuple(batch['correspondences'].shape), (0, 2))

    def test_small_coarse_clouds(self):
        from models.gcn import GCN, get_graph_feature
        for n in (1, 2, 4):
            coords, features = torch.randn(1, 3, n), torch.randn(1, 32, n)
            graph = get_graph_feature(coords, features, k=10)
            self.assertEqual(graph.shape[2], n)
            outputs = GCN(4, 32, 10, ['self', 'cross', 'self'])(coords, coords, features, features)
            self.assertTrue(all(torch.isfinite(value).all() for value in outputs))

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

    def test_kpconv_chunking_preserves_outputs_and_gradients(self):
        from models.blocks import KPConv
        from lib.pointcloud import batch_radius_neighbors
        points = torch.rand(57, 3)
        neighbors = batch_radius_neighbors(points, points, [57], [57], 0.4, 12)
        a = KPConv(15, 3, 8, 12, 0.2, 0.4, query_chunk_size=13)
        b = KPConv(15, 3, 8, 12, 0.2, 0.4, query_chunk_size=0, checkpoint_kpconv=False)
        b.load_state_dict(a.state_dict())
        x = torch.randn(57, 8, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        actual, expected = a(points, points, neighbors, x), b(points, points, neighbors, y)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(x.grad, y.grad)
        torch.testing.assert_close(a.weights.grad, b.weights.grad)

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

    def test_kpconv_neighbor_count_does_not_depend_on_feature_sign(self):
        from models.blocks import KPConv
        points = torch.rand(13, 3)
        neighbors = torch.arange(13).repeat(13, 1)
        convolution = KPConv(15, 3, 4, 4, 1., 2., query_chunk_size=5)
        features = torch.ones(13, 4)
        positive = convolution(points, points, neighbors, features)
        negative = convolution(points, points, neighbors, -features)
        torch.testing.assert_close(positive, -negative)

    def test_trainer_cpu_epoch_and_checkpoint(self):
        from datasets.dataloader import collate_fn_descriptor
        from lib.loss import MetricLoss
        from lib.trainer import Trainer
        from models.architectures import KPFCNN
        cfg = config()
        points = np.random.default_rng(7).uniform(-0.4, 0.4, (64, 3)).astype(np.float32)
        sample = (points, points, np.ones((64, 1)), np.ones((64, 1)), np.eye(3), np.zeros(3),
                  torch.arange(64)[:, None].repeat(1, 2), points, points, torch.ones(1))
        with tempfile.TemporaryDirectory() as directory:
            cfg.update(snapshot_dir=directory, save_dir=directory, tboard_dir=directory,
                       device=torch.device('cpu'), iter_size=2, max_epoch=1, verbose=False, pretrain='',
                       checkpoint_interval_seconds=1e-12)
            cfg.model = KPFCNN(cfg)
            cfg.optimizer = torch.optim.SGD(cfg.model.parameters(), lr=0.001)
            cfg.scheduler = torch.optim.lr_scheduler.ExponentialLR(cfg.optimizer, gamma=0.95)
            cfg.desc_loss = MetricLoss(cfg)
            from functools import partial
            cfg.train_loader = torch.utils.data.DataLoader([sample], batch_size=1,
                collate_fn=partial(collate_fn_descriptor, config=cfg, neighborhood_limits=[16] * 4))
            cfg.val_loader = cfg.test_loader = cfg.train_loader
            trainer = Trainer(cfg)
            before = cfg.model.proj_score.weight.detach().clone()
            try:
                meters = trainer.inference_one_epoch(1, 'train')
                self.assertTrue(np.isfinite(meters['circle_loss'].avg))
                self.assertFalse(torch.equal(before, cfg.model.proj_score.weight))
                self.assertTrue((Path(directory) / 'model_latest.pth').exists())
                trainer.inference_one_epoch(1, 'val')
                prediction = trainer.predict(next(iter(cfg.val_loader)))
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
                torch.testing.assert_close(latest['state_dict']['proj_score.weight'], cfg.model.proj_score.weight)
            finally:
                trainer.writer.close()
                trainer.logger.close()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_legacy_knn_geometry_stays_float32_under_amp(self):
        from models.gcn import get_graph_feature
        coordinates = torch.randn(1, 3, 64, device='cuda') + 200
        features = torch.randn(1, 8, 64, device='cuda')
        expected = get_graph_feature(coordinates, features)
        with torch.cuda.amp.autocast():
            actual = get_graph_feature(coordinates, features)
        torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_cuda_full_model_amp_backward(self):
        from datasets.dataloader import collate_fn_descriptor
        from lib.loss import MetricLoss
        from models.architectures import KPFCNN
        cfg = config()
        points = np.random.default_rng(8).uniform(-0.4, 0.4, (128, 3)).astype(np.float32)
        sample = (points, points, np.ones((128, 1)), np.ones((128, 1)), np.eye(3), np.zeros(3),
                  torch.arange(128)[:, None].repeat(1, 2), points, points, torch.ones(1))
        batch = collate_fn_descriptor([sample], cfg, [24] * 4)
        batch = {key: [item.cuda() for item in value] if isinstance(value, list) else value.cuda()
                 for key, value in batch.items()}
        model = KPFCNN(cfg).cuda()
        with torch.cuda.amp.autocast():
            features, overlap, saliency = model(batch)
        stats = MetricLoss(cfg)(batch['src_pcd_raw'], batch['tgt_pcd_raw'], features[:128].float(), features[128:].float(),
                                batch['correspondences'], batch['rot'], batch['trans'], overlap.float(), saliency.float())
        loss = stats['circle_loss'] + stats['overlap_loss'] + stats['saliency_loss']
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_coarse_score_bridge_handles_large_logits_under_amp(self):
        from datasets.dataloader import collate_fn_descriptor
        from models.architectures import KPFCNN
        cfg = config()
        points = np.random.default_rng(17).uniform(-.4, .4, (64, 3)).astype(np.float32)
        sample = (points, points, np.ones((64, 1)), np.ones((64, 1)), np.eye(3), np.zeros(3),
                  torch.arange(64)[:, None].repeat(1, 2), points, points, torch.ones(1))
        batch = collate_fn_descriptor([sample], cfg, [16] * 4)
        batch = {key: [item.cuda() for item in value] if isinstance(value, list) else value.cuda()
                 for key, value in batch.items()}
        model = KPFCNN(cfg).cuda()
        with torch.no_grad():
            model.proj_score.weight.fill_(1e5)
            model.proj_score.bias.fill_(1e5)
        with torch.cuda.amp.autocast():
            output = model(batch)
        self.assertTrue(all(torch.isfinite(value).all() for value in output))


if __name__ == '__main__':
    unittest.main()
