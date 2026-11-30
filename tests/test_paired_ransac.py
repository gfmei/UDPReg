import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from lib.paired_ransac import paired_ransac


class PairedRansacTests(unittest.TestCase):
    def test_recovers_noisy_pose_with_eighty_percent_outliers(self):
        rng = np.random.default_rng(106)
        source = rng.normal(size=(1000, 3))
        rotation = Rotation.from_euler('xyz', [30, 60, -20], degrees=True).as_matrix()
        translation = np.array([2., -1., .5])
        target = rng.normal(size=(1000, 3))
        target[:200] = source[:200] @ rotation.T + translation + rng.normal(scale=.005, size=(200, 3))
        matches = np.column_stack((np.arange(1000), np.arange(1000)))
        pose = paired_ransac(source, target, matches)
        self.assertLess(Rotation.from_matrix(pose[:3, :3].T @ rotation).magnitude(), np.deg2rad(1))
        self.assertLess(np.linalg.norm(pose[:3, 3] - translation), .01)
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)
        np.testing.assert_array_equal(pose, paired_ransac(source, target, matches))

    def test_unmatched_geometry_cannot_override_predicted_pair_identities(self):
        source = np.random.default_rng(104).uniform(-1, 1, (100, 3))
        target = np.concatenate((source[:20] + [3, 0, 0], source + [-3, 0, 0]))
        pairs = np.concatenate((np.column_stack((np.arange(20), np.arange(20))),
                                np.column_stack((np.arange(20, 25), np.arange(40, 45))))).astype(np.int32)
        pose = paired_ransac(source, target, pairs)
        np.testing.assert_allclose(pose[:3, 3], [3, 0, 0], atol=1e-10)

    def test_degenerate_inputs_do_not_create_an_arbitrary_pose(self):
        source = np.column_stack((np.arange(10), np.zeros((10, 2))))
        pairs = np.column_stack((np.arange(10), np.arange(10)))
        for matches in (pairs, pairs[:2], pairs[:0]):
            np.testing.assert_array_equal(paired_ransac(source, source + 3, matches), np.eye(4))
        with self.assertRaises(ValueError):
            paired_ransac(source, source, pairs, radius=0)
        with self.assertRaises(ValueError):
            paired_ransac(source, source, pairs.astype(float))


if __name__ == '__main__':
    unittest.main()
