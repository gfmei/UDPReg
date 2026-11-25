import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from datasets.generated_views import partial_views
from datasets.indoor import IndoorDataset
from datasets.dataloader import collate_fn_descriptor
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from tests.test_pipeline import config
from tests.test_unsupervised import setup_model


class PartialViewTests(unittest.TestCase):
    def test_controlled_crops_cover_hard_overlap_and_scale_with_cloud_size(self):
        for count in (2000, 10000):
            points = np.random.default_rng(41).normal(size=(count, 3)).astype(np.float32)
            for ratio in (.1, .3, .5, .8, 1.):
                np.random.seed(23)
                source, target, pairs = partial_views(points, overlap_range=(ratio, ratio))
                self.assertAlmostEqual(len(pairs) / min(len(source), len(target)), ratio,
                                       delta=1 / min(len(source), len(target)))
                self.assertTrue(.45 * count <= len(source) <= .8 * count)
                self.assertTrue(.45 * count <= len(target) <= .8 * count)
                np.testing.assert_array_equal(source[pairs[:, 0]], target[pairs[:, 1]])

    def test_controlled_crops_reject_invalid_or_impossible_bounds(self):
        points = np.ones((2000, 3), dtype=np.float32)
        for bounds in ((0., .5), (.7, .3), (.5, 1.1)):
            with self.assertRaises(ValueError):
                partial_views(points, overlap_range=bounds)
        with self.assertRaises(ValueError):
            partial_views(points[:40], overlap_range=(.1, .1))
        with self.assertRaises(ValueError):
            partial_views(points, .8, .9, overlap_range=(.1, .1))

    def test_unmatched_negatives_receive_repulsive_gradients_with_spatial_mask(self):
        # Two shared positives plus an identical-descriptor distractor, far
        # from its corresponding positive in the reference cloud's own frame.
        source = torch.eye(3, requires_grad=True)
        target = torch.tensor([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.]], requires_grad=True)
        points = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        output = dict(self_view=True, self_view_pairs=torch.tensor([[0, 0], [1, 1]]),
            source=dict(features=source, points=points), target=dict(features=target, points=points))
        original = UnsupervisedDistributionLoss({}).self_view_loss(output)[0]
        objective = UnsupervisedDistributionLoss({'self_view_unmatched_samples': 256})
        loss = objective.self_view_loss(output)[0]
        self.assertGreater(float(loss), float(original))
        loss.backward()
        self.assertGreater(float(target.grad[2, 0]), 0.)
        self.assertTrue(torch.isfinite(source.grad).all())
        # Near-duplicate geometry must not be turned into a false negative.
        output['target']['points'] = points.clone()
        output['target']['points'][2] = points[0]
        near_loss = objective.self_view_loss(output)[0]
        self.assertLess(float(near_loss), float(loss))
        with self.assertRaises(ValueError):
            UnsupervisedDistributionLoss({'self_view_unmatched_samples': -1})

    def test_crops_preserve_known_shared_identities_without_fixed_count_cap(self):
        np.random.seed(12)
        points = np.random.randn(1000, 3).astype(np.float32)
        source, target, pairs = partial_views(points, .45, .8)
        self.assertTrue(450 <= len(source) <= 800 and 450 <= len(target) <= 800)
        self.assertGreaterEqual(len(pairs), 32)
        np.testing.assert_array_equal(source[pairs[:, 0]], target[pairs[:, 1]])
        self.assertEqual(len(np.unique(pairs[:, 0])), len(pairs))
        self.assertEqual(len(np.unique(pairs[:, 1])), len(pairs))

    def test_partial_identity_loss_has_finite_gradients_and_visibility_is_generated(self):
        features = torch.eye(16)
        pairs = torch.tensor([[2, 0], [5, 1], [9, 2], [12, 3]])
        target = features[pairs[:, 0]].clone().requires_grad_()
        source_overlap = torch.full((16,), .5, requires_grad=True)
        target_overlap = torch.full((4,), .5, requires_grad=True)
        points = torch.arange(16)[:, None].expand(-1, 3).float()
        output = dict(self_view=True, self_view_pairs=pairs,
            source=dict(features=features, points=points, overlap=source_overlap),
            target=dict(features=target, points=points[pairs[:, 0]]+3, overlap=target_overlap))
        objective = UnsupervisedDistributionLoss({'self_view_samples': 16})
        loss, active, repeatability, _ = objective.self_view_loss(output)
        visibility = objective.self_view_overlap_loss(output)
        self.assertEqual(float(active), 1)
        self.assertEqual(float(repeatability), 1)
        (loss + visibility).backward()
        self.assertTrue(torch.isfinite(target.grad).all())
        self.assertLess(float(source_overlap.grad[2]), 0)
        self.assertGreater(float(source_overlap.grad[0]), 0)
        self.assertTrue((target_overlap.grad < 0).all())

    def test_dataset_and_collator_keep_generated_pairs_outside_real_annotations(self):
        cfg = config()
        cfg.update(training_regime='unsupervised', backbone='spconv', self_view_probability=1.,
                   self_view_crop=True, input_voxel_size=0., prevoxelized_input=False,
                   pointcloud_suffix='.pth', max_input_points=0, augment_noise=0., augmentation_seed=33,
                   self_view_overlap_range=(.4, .4))
        with tempfile.TemporaryDirectory() as folder:
            cfg.root = folder
            torch.save(np.random.default_rng(21).normal(size=(200, 3)).astype(np.float32), Path(folder)/'a.pth')
            dataset = IndoorDataset({'src':['a.pth'], 'tgt':['missing.pth']}, cfg)
            sample = dataset[0]
            np.random.seed(777)
            repeated = dataset[0]
            torch.testing.assert_close(sample[0], repeated[0])
            torch.testing.assert_close(sample[1], repeated[1])
            # Use positive voxel resolution only for sparse collation.
            cfg.input_voxel_size = .02
            batch = collate_fn_descriptor([sample], cfg, [])
            self.assertTrue(bool(batch['self_view']))
            self.assertGreaterEqual(len(batch['self_view_pairs']), 32)
            self.assertTrue(set(batch).isdisjoint(('rot', 'trans', 'correspondences')))
            pairs = batch['self_view_pairs']
            a, b = sample[0][pairs[:, 0]].double(), sample[1][pairs[:, 1]].double()
            torch.testing.assert_close(torch.cdist(a, a), torch.cdist(b, b), atol=5e-6, rtol=5e-5)

    def test_partial_metadata_is_not_visible_to_the_encoder_or_real_annotations(self):
        cfg, model, batch = setup_model()
        second = copy.deepcopy(model)
        seen = []
        handle = model.encoder.register_forward_pre_hook(lambda _, args: seen.append(set(args[0])))
        pairs = torch.stack((torch.arange(32), torch.arange(32)), -1)
        first = model(dict(batch, self_view_pairs=pairs, self_view=True))
        handle.remove()
        self.assertTrue(all(not name.startswith('self_view') for name in seen[0]))
        poisoned = dict(batch, rot=torch.full((3,3), float('nan')), trans=torch.full((3,), float('inf')),
                        correspondences=torch.tensor([[-9,999999]]), self_view_pairs=pairs, self_view=True)
        other = second(poisoned)
        cfg.w_self_view_overlap = .1
        for output in (first, other):
            output.update(self_view=True, self_view_pairs=pairs)
        a, b = UnsupervisedDistributionLoss(cfg)(first)['loss'], UnsupervisedDistributionLoss(cfg)(other)['loss']
        torch.testing.assert_close(a, b)
        a.backward(); b.backward()
        for p, q in zip(model.parameters(), second.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad)


if __name__ == '__main__':
    unittest.main()
