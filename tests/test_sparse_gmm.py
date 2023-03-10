import unittest

import torch

from lib.clulib import fogmm, gmm_params, sinkhorn
from lib.serialized_knn import SerializedKNN
from lib.sparse_gmm import sparse_sinkhorn


class SparseGMMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_curve_candidates_cover_exact_knn_when_window_covers_centers(self):
        points = torch.rand(2, 57, 3)
        centers = points[:, :11]
        indices, distances = SerializedKNN(points, chunk_size=13)(centers, k=4, window=11)
        expected, expected_ids = torch.cdist(points, centers).square().topk(4, largest=False)
        torch.testing.assert_close(distances, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(indices, expected_ids)

    def test_approximate_knn_returns_unique_valid_centers(self):
        points = torch.rand(1, 151, 3)
        centers = points[:, :80]
        indices, distances = SerializedKNN(points)(centers, k=8, window=3)
        self.assertTrue(torch.all(indices < 80))
        ordered = indices.sort(-1).values
        self.assertFalse(torch.any(ordered[..., 1:] == ordered[..., :-1]))
        self.assertTrue(torch.isfinite(distances).all())

    def test_sinkhorn_matches_dense_on_complete_support(self):
        cost = torch.rand(2, 7, 5)
        p, q = torch.full((2, 7), 1 / 7), torch.full((2, 5), 1 / 5)
        rows = torch.arange(14).reshape(2, 7, 1).expand_as(cost).reshape(-1)
        columns = (torch.arange(5)[None, None] + torch.arange(2)[:, None, None] * 5).expand_as(cost).reshape(-1)
        values = sparse_sinkhorn(cost.reshape(-1), rows, columns, p, q, epsilon=.1, iterations=50)
        expected = sinkhorn(cost, p, q, epsilon=.1, thresh=0, max_iter=50)[0]
        torch.testing.assert_close(values.reshape_as(cost), expected, atol=1e-6, rtol=1e-5)

    def test_sparse_assignments_statistics_and_feature_gradients(self):
        points = torch.rand(2, 31, 3)
        features = torch.randn(2, 31, 8, requires_grad=True)
        logits = torch.randn(2, 31, requires_grad=True)
        prior = logits.softmax(-1)
        centers, pooled, mass, assignment = fogmm(points, prior, [features], None, [1.], ['cos'],
            n_clus=9, iters=3, knn_k=4, candidate_window=4, return_assignments=True)
        self.assertTrue(assignment.is_sparse)
        self.assertLessEqual(assignment._nnz(), 2 * 31 * 4)
        torch.testing.assert_close(mass.sum(-1), torch.ones(2))
        dense = assignment.to_dense().reshape(2, 31, 2, 9)
        block = torch.stack([dense[i, :, i] for i in range(2)])
        expected_mass, expected_centers = gmm_params(block, points)
        torch.testing.assert_close(mass, expected_mass)
        active = mass > 1e-8
        torch.testing.assert_close(centers[active], expected_centers[active])
        covariance = gmm_params(assignment, points, return_sigma=True)[2]
        self.assertEqual(tuple(covariance.shape), (2, 9, 3, 3))
        pooled[0].square().sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_coincident_and_single_point_clouds(self):
        for n in (1, 8):
            points, features = torch.zeros(1, n, 3), torch.ones(1, n, 4)
            centers, pooled, mass, assignment = fogmm(points, None, [features], None, [1.], ['cos'],
                n_clus=4, iters=2, return_assignments=True)
            self.assertTrue(assignment.is_sparse)
            self.assertTrue(torch.isfinite(centers).all())
            self.assertTrue(torch.isfinite(pooled[0]).all())
            torch.testing.assert_close(mass.sum(-1), torch.ones(1))


if __name__ == '__main__':
    unittest.main()
