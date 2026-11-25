import copy
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.fpfh import fpfh_pose, matched_components
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from tests.test_unsupervised import setup_model


class FPFHTests(unittest.TestCase):
    def test_insufficient_or_invalid_geometry_is_rejected(self):
        pose, accepted = fpfh_pose(np.zeros((2, 3)), np.zeros((2, 3)), {})
        self.assertFalse(accepted)
        np.testing.assert_array_equal(pose, np.eye(4))
        with self.assertRaises(ValueError):
            fpfh_pose(np.full((8, 3), np.nan), np.zeros((8, 3)), {})
        with self.assertRaises(ValueError):
            fpfh_pose(np.zeros((8, 3)), np.zeros((8, 3)), {'fpfh_voxel_size': 0})

    @unittest.skipUnless(importlib.util.find_spec('open3d'), 'Optional Open3D unavailable')
    def test_geometry_only_proposal_recovers_a_generated_translation(self):
        rng = np.random.default_rng(31)
        points = rng.uniform(-1, 1, (1800, 3))
        points[:600, 2] = 0
        points[600:1200, 1] = .4
        translation = np.array([.5, -.25, .75])
        pose, accepted = fpfh_pose(points, points + translation, {})
        self.assertTrue(accepted)
        np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-5)
        np.testing.assert_allclose(pose[:3, 3], translation, atol=1e-5)

    def test_estimated_component_pairs_and_loss_ignore_real_annotations(self):
        centers = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        pose = torch.eye(4)
        pose[:3, 3] = torch.tensor([.5, -.25, .75])
        pairs, confidence = matched_components(centers, centers + pose[:3, 3], pose, .1)
        torch.testing.assert_close(pairs, torch.arange(3)[:, None].expand(-1, 2))
        self.assertTrue((confidence > .99).all())
        cfg, model, batch = setup_model()
        cfg.pose_teacher = 'fpfh'
        other = copy.deepcopy(model)
        poisoned = dict(batch, rot=torch.full((3, 3), float('nan')),
                        trans=torch.full((3,), float('inf')), correspondences=torch.tensor([[-1, 999999]]))
        with patch('lib.fpfh.fpfh_pose', return_value=(np.eye(4, dtype=np.float32), True)):
            a, b = model(batch), other(poisoned)
        loss_a, loss_b = [UnsupervisedDistributionLoss(cfg)(output)['loss'] for output in (a, b)]
        torch.testing.assert_close(loss_a, loss_b)
        loss_a.backward(); loss_b.backward()
        for first, second in zip(model.parameters(), other.parameters()):
            if first.grad is not None:
                self.assertTrue(torch.isfinite(first.grad).all())
                torch.testing.assert_close(first.grad, second.grad)


if __name__ == '__main__':
    unittest.main()
