import unittest

import numpy as np

from lib.correspondence_refit import refit_correspondence_pose


class CorrespondenceRefitTests(unittest.TestCase):
    def test_noisy_inliers_and_false_matches(self):
        rng = np.random.default_rng(214)
        source = rng.uniform(-1, 1, (240, 3))
        angle = .4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        translation = np.array([.2, -.1, .3])
        target = source @ rotation.T + translation + rng.normal(0, .003, source.shape)
        pairs = np.column_stack((np.arange(240), np.arange(240)))
        pairs[160:, 1] = rng.permutation(np.arange(160, 240))
        initial = np.eye(4)
        initial[:3, :3] = rotation
        initial[:3, 3] = translation + np.array([.015, -.01, .01])
        result = refit_correspondence_pose(source, target, pairs, initial)
        before = np.linalg.norm(source @ rotation.T + initial[:3, 3] - target, axis=1).mean()
        after = np.linalg.norm(source @ result[:3, :3].T + result[:3, 3] - target, axis=1).mean()
        self.assertLess(after, before / 2)
        np.testing.assert_allclose(result[:3, :3], rotation, atol=.002)
        np.testing.assert_allclose(result[:3, 3], translation, atol=.002)
        self.assertAlmostEqual(np.linalg.det(result[:3, :3]), 1., places=10)
        np.testing.assert_allclose(initial[:3, 3], translation + [.015, -.01, .01])

    def test_unsupported_and_degenerate_fits_preserve_pose(self):
        source = np.column_stack((np.arange(10), np.zeros((10, 2))))
        pairs = np.column_stack((np.arange(10), np.arange(10)))
        for points, target, matches in [(source, source + .01, pairs),
                                         (source, source + 10, pairs),
                                         (source, source, pairs[:5]),
                                         (source, source, pairs[:0])]:
            np.testing.assert_array_equal(
                refit_correspondence_pose(points, target, matches, np.eye(4)), np.eye(4))

    def test_bad_inputs_are_rejected(self):
        points = np.ones((10, 3))
        pairs = np.column_stack((np.arange(10), np.arange(10)))
        for matches in (pairs.astype(float), np.array([[-1, 0]]), np.array([[0, 10]])):
            with self.assertRaises(ValueError):
                refit_correspondence_pose(points, points, matches, np.eye(4))
        for options in (dict(distance=0), dict(distance=float('nan')), dict(steps=0)):
            with self.assertRaises(ValueError):
                refit_correspondence_pose(points, points, pairs, np.eye(4), **options)


if __name__ == '__main__':
    unittest.main()
