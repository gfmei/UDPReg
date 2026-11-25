import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from datasets.generated_views import partial_views
from datasets.indoor import IndoorDataset
from datasets.superpoints import SuperpointCache
from lib.superpoints import consistency, distribution_from_superpoints, merge_correspondences, rigid_patch_mask
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from segmentator import segment_point
from tests.test_pipeline import config
from tests.test_registration_readout import distribution, matcher
from tests.test_unsupervised import setup_model


class SuperpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_local_consistency_has_gradients_and_respects_boundaries(self):
        features = torch.eye(2, requires_grad=True)
        points = torch.tensor([[0., 0, 0], [.02, 0, 0]])
        data = dict(features=features, points=points, superpoint_labels=torch.zeros(2, dtype=torch.long))
        cfg = dict(superpoint_min_points=2, superpoint_training_cell_size=.1)
        loss, coverage, groups = consistency(data, cfg)
        self.assertGreater(float(loss), 0.)
        self.assertEqual(float(coverage), 1.)
        self.assertEqual(float(groups), 1.)
        loss.backward()
        self.assertGreater(float(features.grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(features.grad).all())
        updated = F.normalize(features.detach() - .1 * features.grad, dim=-1)
        self.assertLess(float(consistency(dict(data, features=updated), cfg)[0]), float(loss))
        for changed in (dict(data, superpoint_labels=torch.tensor([0, 1])),
                        dict(data, points=torch.tensor([[0., 0, 0], [1., 0, 0]]))):
            self.assertEqual(float(consistency(changed, cfg)[0]), 0.)

    def test_labels_are_permutation_invariant_and_unassigned_points_are_ignored(self):
        features = F.normalize(torch.randn(8, 4), dim=-1).requires_grad_()
        points = torch.zeros(8, 3)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, -1])
        data = dict(features=features, points=points, superpoint_labels=labels)
        cfg = dict(superpoint_min_points=2)
        a = consistency(data, cfg)[0]
        b = consistency(dict(data, superpoint_labels=torch.tensor([15, 15, 15, 15, 3, 3, 3, -1])), cfg)[0]
        torch.testing.assert_close(a, b)
        a.backward()
        torch.testing.assert_close(features.grad[-1], torch.zeros(4))
        with self.assertRaises(ValueError):
            consistency(dict(data, superpoint_labels=labels.float()), cfg)
        with self.assertRaises(ValueError):
            UnsupervisedDistributionLoss({'w_superpoint_consistency': -.1})

    def test_cache_is_bounded_and_returned_labels_do_not_mutate_it(self):
        cfg = config()
        cfg.update(superpoint_cache_size=1, superpoint_graph_radius=.08)
        grid = np.stack(np.meshgrid(np.arange(9), np.arange(9)), -1).reshape(-1, 2) * .04
        points = np.column_stack((grid, np.zeros(len(grid)))).astype(np.float32)
        cache = SuperpointCache(cfg)
        with patch('datasets.superpoints.segment_point', wraps=segment_point) as segment:
            first = cache.labels('a', points)
            first[:] = 999
            self.assertFalse((cache.labels('a', points) == 999).any())
            self.assertEqual(segment.call_count, 1)
            cache.labels('b', points)
            cache.labels('a', points)
            self.assertEqual(segment.call_count, 3)
            self.assertEqual(len(cache.cache), 1)

    def test_crop_indices_preserve_parent_groups_without_changing_random_draws(self):
        points = np.random.default_rng(4).normal(size=(1000, 3)).astype(np.float32)
        for overlap in (None, (.2, .4)):
            np.random.seed(33)
            expected = partial_views(points, overlap_range=overlap)
            expected_next = np.random.random()
            np.random.seed(33)
            source, target, pairs, a, b = partial_views(points, overlap_range=overlap, return_indices=True)
            self.assertEqual(np.random.random(), expected_next)
            for x, y in zip((source, target, pairs), expected):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(source, points[a])
            np.testing.assert_array_equal(target, points[b])
            labels = np.arange(len(points)) // 9
            np.testing.assert_array_equal(labels[a][pairs[:, 0]], labels[b][pairs[:, 1]])

    def test_dataset_propagates_groups_through_caps_crops_and_rigid_augmentation(self):
        cfg = config()
        cfg.update(training_regime='unsupervised', w_superpoint_consistency=.05,
            self_view_probability=1., self_view_crop=True, self_view_overlap_range=(.4, .4),
            augmentation_seed=31, max_input_points=180, augment_noise=0., input_voxel_size=0.)
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            points = np.random.default_rng(17).normal(size=(300, 3)).astype(np.float32)
            torch.save(points, Path(directory)/'cloud.pth')
            dataset = IndoorDataset(dict(src=['cloud.pth'], tgt=['missing.pth']), cfg)
            with patch.object(dataset.superpoint_cache, 'labels', return_value=np.arange(300)//7):
                sample = dataset[0]
            pairs = sample[-1]['self_view_pairs']
            torch.testing.assert_close(sample[9][pairs[:, 0]], sample[10][pairs[:, 1]])
            self.assertEqual(len(sample[9]), len(sample[0]))
            self.assertEqual(len(sample[10]), len(sample[1]))
            baseline_cfg = copy.deepcopy(cfg)
            baseline_cfg.w_superpoint_consistency = 0.
            baseline = IndoorDataset(dataset.infos, baseline_cfg)[0]
            torch.testing.assert_close(sample[0], baseline[0], atol=0, rtol=0)
            torch.testing.assert_close(sample[1], baseline[1], atol=0, rtol=0)

    def test_superpoint_metadata_is_loss_only_and_annotations_cannot_affect_it(self):
        cfg, model, batch = setup_model()
        cfg.update(w_superpoint_consistency=.05, superpoint_training_cell_size=10., superpoint_min_points=2)
        labels = torch.arange(59) // 8
        batch['spts'] = [torch.cat((labels, labels + 50))]
        other = copy.deepcopy(model)
        seen = []
        handle = model.encoder.register_forward_pre_hook(lambda _, args: seen.append(set(args[0])))
        first = model(batch)
        handle.remove()
        self.assertNotIn('spts', seen[0])
        poisoned = dict(batch, rot=torch.full((3, 3), float('nan')),
                        trans=torch.full((3,), float('inf')), correspondences=torch.tensor([[-4, 999999]]))
        second = other(poisoned)
        a, b = [UnsupervisedDistributionLoss(cfg)(out) for out in (first, second)]
        self.assertGreater(float(a['superpoint_consistency']), 0.)
        torch.testing.assert_close(a['loss'], b['loss'])
        a['loss'].backward(); b['loss'].backward()
        for p, q in zip(model.parameters(), other.parameters()):
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
                torch.testing.assert_close(p.grad, q.grad)

    def test_superpoint_proposals_recover_matches_without_gmm_patch_coverage(self):
        source, target = distribution(16, .5), distribution(16, .8)
        source['superpoint_labels'] = torch.zeros(16, dtype=torch.long)
        target['superpoint_labels'] = torch.full((16,), 97, dtype=torch.long)
        source['local_coverage'].zero_()
        source['neighbor_mask'].zero_()
        output = dict(source=source, target=target, component_matches=torch.tensor([[0, 0]]),
                      component_confidence=torch.ones(1))
        model = matcher('conditional')
        self.assertEqual(len(model.point_correspondences(output)[0]), 0)
        model.config['superpoint_matching'] = True
        pairs, scores = model.point_correspondences(output)
        self.assertEqual(len(pairs), 16)
        torch.testing.assert_close(pairs[:, 0], pairs[:, 1])
        self.assertTrue(torch.isfinite(scores).all())
        target['features'] = -source['features']
        self.assertEqual(len(model.point_correspondences(output)[0]), 0)

    def test_bounded_group_bank_and_tiny_group_fallback(self):
        data = dict(points=torch.rand(60, 3), features=F.normalize(torch.rand(60, 8), dim=-1),
                    overlap=torch.ones(60), superpoint_labels=torch.arange(60)//4)
        cfg = dict(superpoint_matching_cell_size=10., superpoint_max_components=3)
        pooled = distribution_from_superpoints(data, cfg)
        self.assertLessEqual(len(pooled['centers']), 3)
        self.assertEqual(pooled['neighbors'].shape, (60, 1))
        self.assertLessEqual(int(pooled['local_coverage'].sum()), 12)
        data['superpoint_labels'] = torch.arange(60)
        self.assertIsNone(distribution_from_superpoints(data, cfg))
        data['superpoint_labels'] = torch.arange(60)//4
        data['overlap'].zero_()
        self.assertIsNone(distribution_from_superpoints(data, cfg))

    def test_merge_keeps_unique_real_candidates_with_maximum_confidence(self):
        a = (torch.tensor([[0, 2], [1, 3]]), torch.tensor([.2, .4]))
        b = (torch.tensor([[0, 2], [4, 1]]), torch.tensor([.8, .3]))
        pairs, scores = merge_correspondences(a, b, 5)
        torch.testing.assert_close(pairs, torch.tensor([[0, 2], [1, 3], [4, 1]]))
        torch.testing.assert_close(scores, torch.tensor([.8, .4, .3]))

    def test_patch_geometry_uses_rigid_invariants_and_rejects_nonrigid_matches(self):
        source = torch.randn(1, 20, 3)
        rotation, _ = torch.linalg.qr(torch.randn(3, 3))
        target = source @ rotation + torch.tensor([3., -4., 2.])
        keep = torch.ones(1, 20, dtype=torch.bool)
        self.assertTrue(rigid_patch_mask(source, target, keep, {}).all())
        source = torch.arange(20).float()[None, :, None].expand(-1, -1, 3)
        self.assertFalse(rigid_patch_mask(source, source * 2, keep, {}).any())
        sparse = torch.zeros_like(keep); sparse[:, :2] = True
        self.assertFalse(rigid_patch_mask(source, source, sparse, {}).any())


if __name__ == '__main__':
    unittest.main()
