import unittest

import torch

from lib.clulib import farthest_point_sample, fogmm, gmm_params, normalized_spectral_clustering, pool_superpoints


class ClusteringTests(unittest.TestCase):
    def test_fps_anchor_order_is_preserved_across_batches_and_devices(self):
        points=torch.tensor([[0.,0,0],[1.,0,0],[0,2.,0],[0,0,3.],[2,2,2.]])
        batch=torch.stack((points,points+torch.tensor([3.,-4.,5.]))).requires_grad_()
        expected=torch.tensor([[3,4,2,0],[3,4,2,0]])
        devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            result=farthest_point_sample(batch.to(device),4,is_center=True)
            torch.testing.assert_close(result.cpu(),expected)
            self.assertFalse(result.requires_grad)

    def test_index_pooling_matches_dense_onehot_and_handles_zero_scores(self):
        points, features = torch.randn(7, 3), torch.randn(7, 5)
        labels = torch.tensor([0, 0, 1, 1, 1, 2, 2])
        scores = torch.rand(7) + 0.01
        membership = torch.nn.functional.one_hot(labels, 5).float()
        weights = membership * scores[:, None]
        weights = weights[:, :3] / weights[:, :3].sum(0, keepdim=True)
        centers, pooled = pool_superpoints(points, features, scores, labels)
        torch.testing.assert_close(centers, weights.T @ points)
        torch.testing.assert_close(pooled, weights.T @ features)
        dense_centers, dense_pooled = pool_superpoints(points, features, scores, membership)
        torch.testing.assert_close(centers, dense_centers)
        torch.testing.assert_close(pooled, dense_pooled)
        self.assertTrue(all(torch.isfinite(value).all() for value in
                            pool_superpoints(points, features, scores * 0, labels)))

    def test_single_cluster_statistics_keep_batch_dimensions(self):
        assignment = torch.ones(1, 2, 1)
        points = torch.tensor([[[0., 0, 0], [2., 0, 0]]])
        mass, means, covariance = gmm_params(assignment, points, return_sigma=True)
        torch.testing.assert_close(means, torch.tensor([[[1., 0, 0]]]))
        self.assertEqual(tuple(covariance.shape), (1, 1, 3, 3))
        torch.testing.assert_close(covariance[0, 0], torch.eye(3) / 3)

    def test_fogmm_batches_small_clouds_and_gradients(self):
        for b, n, k in ((1, 1, 4), (2, 8, 3)):
            positions = torch.randn(b, n, 3)
            features = torch.randn(b, n, 5, requires_grad=True)
            means, pooled, mass = fogmm(positions, torch.full((b, n), 1 / n), [features],
                                         None, [1.], ['cos'], n_clus=k, iters=2)
            self.assertEqual(tuple(means.shape), (b, min(n, k), 3))
            torch.testing.assert_close(mass.sum(-1), torch.ones(b))
            (means.square().sum() + pooled[0].square().sum()).backward()
            self.assertTrue(torch.isfinite(features.grad).all())

    def test_spectral_clustering_without_cupy_or_cuml(self):
        similarity = torch.block_diag(torch.ones(3, 3), torch.ones(4, 4))
        clusters = normalized_spectral_clustering(similarity, 2)
        self.assertEqual(sorted(len(cluster) for cluster in clusters), [3, 4])
        for cluster in clusters:
            self.assertTrue(torch.all(cluster < 3) or torch.all(cluster >= 3))


if __name__ == '__main__':
    unittest.main()
