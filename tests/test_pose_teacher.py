import unittest

import torch

from lib.pose_teacher import consensus_pose
from lib.probabilistic import estimate_pose


class PoseTeacherTests(unittest.TestCase):
    def test_consensus_rejects_wrong_pairs_and_recovers_rigid_pose(self):
        torch.manual_seed(42)
        source = torch.rand(24, 3) * 4
        angle = torch.tensor(.7)
        rotation = torch.tensor([[angle.cos(), -angle.sin(), 0], [angle.sin(), angle.cos(), 0], [0, 0, 1.]])
        translation = torch.tensor([.4, -.2, .7])
        target = source @ rotation.T + translation
        pairs = torch.stack((torch.arange(24), torch.arange(24)), -1)
        pairs[14:, 1] = pairs[14:, 1].roll(3)
        confidence = torch.ones(24)
        old, _ = estimate_pose(source, target, pairs, confidence)
        pose, valid, kept, _ = consensus_pose(source, target, pairs, confidence, {})
        self.assertTrue(bool(valid))
        self.assertTrue((kept[:, 0] == kept[:, 1]).all())
        self.assertGreaterEqual(len(kept), 14)
        torch.testing.assert_close(pose[:3, :3], rotation, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pose[:3, 3], translation, atol=1e-5, rtol=1e-5)
        self.assertGreater(float((old[:3, :3]-rotation).norm()), .1)

    def test_unrelated_and_degenerate_matches_do_not_produce_teachers(self):
        torch.manual_seed(53)
        pairs = torch.stack((torch.arange(24), torch.arange(24)), -1)
        for source, target in [(torch.rand(24,3)*10, torch.rand(24,3)*10),
                               (torch.zeros(24,3), torch.zeros(24,3))]:
            _, valid, kept, _ = consensus_pose(source, target, pairs, torch.ones(24), {})
            self.assertFalse(bool(valid))
            self.assertEqual(len(kept), 0)

    def test_minimum_consensus_prevents_fitting_too_few_points(self):
        source = torch.rand(5,3)
        pairs = torch.stack((torch.arange(5), torch.arange(5)), -1)
        _, valid, kept, _ = consensus_pose(source, source+1, pairs, torch.ones(5), {})
        self.assertFalse(bool(valid))
        self.assertEqual(len(kept), 0)


if __name__ == '__main__':
    unittest.main()
