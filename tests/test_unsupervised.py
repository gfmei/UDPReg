import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lib.probabilistic import partial_transport
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from models.model import UDPReg
from tests.test_pipeline import config


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Linear(3, 8)
        self.overlap = nn.Linear(3, 1)

    def forward(self, batch):
        points = batch['points'][0]
        features = F.normalize(self.feature(points), dim=-1)
        overlap = self.overlap(points).sigmoid().flatten()
        return features, overlap, torch.ones_like(overlap)


def setup_model():
    torch.manual_seed(7)
    cfg = config()
    # Eight toy anchors span a 2 m cube; overlapping supports are needed to
    # exercise posterior learning.
    cfg.update(training_regime='unsupervised', n_clu=9, gmm_knn_k=4, cluster_hidden_dim=16,
               posterior_chunk_size=19, transport_iterations=20, component_match_threshold=.01,
               gmm_radius=1.2, gmm_spatial_sigma=.6, gmm_rope_scale=.6)
    # The toy encoder replaces the CUDA sparse backbone in these CPU tests.
    with patch('models.model.build_model', return_value=nn.Identity()):
        model = UDPReg(cfg)
    model.encoder = ToyEncoder()
    points = torch.rand(59, 3) * 2 - 1
    batch = dict(points=[torch.cat((points, points))], stack_lengths=[torch.tensor([59, 59])])
    return cfg, model, batch


class UnsupervisedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_sparse_posterior_trains_cluster_head_and_all_losses_are_finite(self):
        cfg, model, batch = setup_model()
        output = model(batch)
        losses = UnsupervisedDistributionLoss(cfg)(output)
        for side in ('source', 'target'):
            d = output[side]
            self.assertTrue(d['assignment'].is_sparse)
            self.assertLessEqual(d['assignment']._nnz(), 59 * 4)
            torch.testing.assert_close(d['probability'].sum(-1), d['local_coverage'].float())
            self.assertEqual(int((d['probability'][~d['neighbor_mask']] != 0).sum()), 0)
            torch.testing.assert_close(d['mass'].sum() + d['outlier_mass'], torch.tensor(1.))
        for value in losses.values():
            self.assertTrue(torch.isfinite(value))
        self.assertTrue(bool(output['pose_valid']))
        self.assertGreater(float(losses['cross_consistency']), 0)
        losses['loss'].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.cluster.parameters() if p.grad is not None), 0)

    def test_annotations_cannot_change_unsupervised_loss_or_gradients(self):
        cfg, model, batch = setup_model()
        second = copy.deepcopy(model)
        poisoned = dict(batch, rot=torch.full((3, 3), float('nan')), trans=torch.full((3,), float('inf')),
                        correspondences=torch.tensor([[-999, 999999]]))
        a = UnsupervisedDistributionLoss(cfg)(model(batch))['loss']
        b = UnsupervisedDistributionLoss(cfg)(second(poisoned))['loss']
        torch.testing.assert_close(a, b)
        a.backward(); b.backward()
        for p, q in zip(model.parameters(), second.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad)

    def test_dataset_and_collator_work_without_any_transform_annotations(self):
        from datasets.indoor import IndoorDataset
        from datasets.dataloader import collate_fn_descriptor
        cfg = config()
        cfg.update(training_regime='unsupervised', backbone='spconv', input_voxel_size=.02,
                   prevoxelized_input=False, pointcloud_suffix='.pth')
        points = np.random.default_rng(3).normal(size=(60, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            torch.save(points, Path(directory) / 'cloud.pth')
            info = dict(src=['cloud.pth'], tgt=['cloud.pth'])
            with patch('datasets.indoor.point_correspondences', side_effect=AssertionError('GT matching called')):
                dataset = IndoorDataset(info, cfg, data_augmentation=True)
                self.assertEqual(len(dataset), 1)
                batch = collate_fn_descriptor([dataset[0]], cfg)
            self.assertTrue(set(batch).isdisjoint(('rot', 'trans', 'correspondences')))
            self.assertEqual(len(batch['points'][0]), 120)

    def test_batched_patch_transport_matches_independent_plans(self):
        torch.manual_seed(3)
        cost, p, q = torch.rand(3, 5, 4), torch.rand(3, 5), torch.rand(3, 4)
        result = partial_transport(cost, p, q)
        expected = torch.stack([partial_transport(c, a, b) for c, a, b in zip(cost, p, q)])
        torch.testing.assert_close(result, expected)

    def test_predicted_correspondences_require_no_annotations(self):
        cfg, model, batch = setup_model()
        output = model.eval()(batch)
        pairs, scores = model.point_correspondences(output)
        self.assertEqual(pairs.shape[1], 2)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue((pairs >= 0).all() and (pairs < 59).all())
        self.assertGreater(len(pairs), 0)

    def test_supervised_checkpoint_is_rejected_for_unsupervised_training(self):
        from lib.trainer import UnSupTrainer
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'supervised.pth'
            torch.save({'training_regime': 'supervised_legacy', 'state_dict': {}}, checkpoint)
            harness = SimpleNamespace(config={'training_regime': 'unsupervised'}, device=torch.device('cpu'))
            with self.assertRaisesRegex(ValueError, 'unsupervised run cannot resume'):
                UnSupTrainer._load_pretrain(harness, str(checkpoint))


if __name__ == '__main__':
    unittest.main()
