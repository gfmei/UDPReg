import importlib.util
import unittest

import numpy as np

from lib.ransac_validation import matched_validation_clouds, select_correspondence_pose


class RansacValidationTests(unittest.TestCase):
    def test_remapping_preserves_pairs_with_repeated_endpoints(self):
        source = np.arange(30).reshape(10, 3)
        target = np.arange(21).reshape(7, 3) + 100
        pairs = np.array([[8, 2], [1, 6], [8, 4]], dtype=np.int32)
        a, b, local = matched_validation_clouds(source, target, pairs)
        np.testing.assert_array_equal(a[local[:, 0]], source[pairs[:, 0]])
        np.testing.assert_array_equal(b[local[:, 1]], target[pairs[:, 1]])
        a, b, local = matched_validation_clouds(source, target, pairs[:0])
        self.assertEqual((a.shape, b.shape, local.shape), ((0, 3), (0, 3), (0, 2)))
        for invalid in (pairs.astype(float), np.array([[-1, 0]]), np.array([[0, 7]])):
            with self.assertRaises(ValueError):
                matched_validation_clouds(source, target, invalid)

    @unittest.skipUnless(importlib.util.find_spec('open3d'), 'Open3D is not installed')
    def test_feature_supported_pose_wins_over_unmatched_geometry_copy(self):
        import open3d as o3d
        source = np.random.default_rng(104).uniform(-1, 1, (100, 3))
        target = np.concatenate((source[:20] + [3, 0, 0], source + [-3, 0, 0]))
        pairs = np.concatenate((np.column_stack((np.arange(20), np.arange(20))),
                                np.column_stack((np.arange(20, 25), np.arange(40, 45))))).astype(np.int32)
        reg = o3d.pipelines.registration

        def estimate(a, b, matches):
            x, y = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
            x.points, y.points = o3d.utility.Vector3dVector(a), o3d.utility.Vector3dVector(b)
            o3d.utility.random.seed(0)
            return reg.registration_ransac_based_on_correspondence(
                x, y, o3d.utility.Vector2iVector(matches), .05,
                reg.TransformationEstimationPointToPoint(False), 3,
                [reg.CorrespondenceCheckerBasedOnEdgeLength(.9), reg.CorrespondenceCheckerBasedOnDistance(.05)],
                reg.RANSACConvergenceCriteria(5000, 1.)).transformation

        original = estimate(source, target, pairs)
        matched = estimate(*matched_validation_clouds(source, target, pairs))
        np.testing.assert_allclose(original[:3, 3], [-3, 0, 0], atol=1e-7)
        np.testing.assert_allclose(matched[:3, 3], [3, 0, 0], atol=1e-7)
        selected, choice, support = select_correspondence_pose(
            source, target, pairs, np.ones(len(pairs)), [original, matched], .05)
        np.testing.assert_allclose(selected, matched)
        self.assertEqual(choice, 1)
        np.testing.assert_array_equal(support, [5, 20])

    def test_confidence_selects_supported_pose_and_ties_keep_first(self):
        source = np.zeros((3, 3))
        target = np.array([[1, 0, 0], [-1, 0, 0], [-1, 0, 0]])
        pairs = np.column_stack((np.arange(3), np.arange(3)))
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[:, 0, 3] = [1, -1]
        _, choice, _ = select_correspondence_pose(source, target, pairs, [1, .1, .1], poses, .05)
        self.assertEqual(choice, 0)
        _, choice, _ = select_correspondence_pose(source, target, pairs, [0, 0, 0], poses, .05)
        self.assertEqual(choice, 0)
        _, choice, _ = select_correspondence_pose(source, target, pairs[:0], [], poses, .05)
        self.assertEqual(choice, 0)
        with self.assertRaises(ValueError):
            select_correspondence_pose(source, target, pairs, [1, float('nan'), 1], poses, .05)


if __name__ == '__main__':
    unittest.main()
