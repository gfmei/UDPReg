import unittest

import torch

from lib.descriptor_matching import descriptor_correspondences


class DescriptorDiagnosticTests(unittest.TestCase):
    def test_recovers_permuted_features_with_bounded_chunks(self):
        features = torch.eye(9)
        permutation = torch.tensor([5, 2, 8, 0, 1, 7, 3, 6, 4])
        source = dict(features=features, points=torch.randn(9, 3))
        target = dict(features=features[permutation], points=torch.randn(9, 3) + 100)
        pairs, confidence = descriptor_correspondences(source, target, chunk_size=2)
        self.assertEqual(len(pairs), 9)
        torch.testing.assert_close(pairs[:, 0], permutation[pairs[:, 1]])
        torch.testing.assert_close(confidence, torch.ones(9))
        full, full_confidence = descriptor_correspondences(source, target, chunk_size=9)
        torch.testing.assert_close(pairs, full)
        torch.testing.assert_close(confidence, full_confidence)

    def test_mutual_filter_rejects_duplicate_sources(self):
        source = dict(features=torch.tensor([[1., 0], [1., 0], [0., 1]]), points=torch.zeros(3, 3))
        target = dict(features=torch.eye(2), points=torch.zeros(2, 3))
        nearest, _ = descriptor_correspondences(source, target, mutual=False)
        mutual, _ = descriptor_correspondences(source, target, mutual=True)
        self.assertEqual(len(nearest), 3)
        self.assertEqual(len(mutual), 2)
        self.assertEqual(len(mutual[:, 1].unique()), 2)

    def test_sampling_is_reproducible_and_handles_empty_or_singleton_clouds(self):
        source = dict(features=torch.randn(30, 8), points=torch.randn(30, 3))
        first, _ = descriptor_correspondences(source, source, keypoints=5, seed=3)
        again, _ = descriptor_correspondences(source, source, keypoints=5, seed=3)
        torch.testing.assert_close(first, again)
        self.assertLessEqual(len(first), 5)
        singleton = dict(features=source['features'][:1], points=source['points'][:1])
        pairs, confidence = descriptor_correspondences(singleton, singleton)
        torch.testing.assert_close(pairs, torch.tensor([[0, 0]]))
        torch.testing.assert_close(confidence, torch.ones(1))
        empty = dict(features=source['features'][:0], points=source['points'][:0])
        pairs, confidence = descriptor_correspondences(empty, source)
        self.assertEqual(tuple(pairs.shape), (0, 2))
        self.assertEqual(len(confidence), 0)


if __name__ == '__main__':
    unittest.main()
