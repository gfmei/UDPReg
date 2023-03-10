import unittest

import torch
from torch.nn import functional as F

from lib.probabilistic import local_teacher, posterior_distribution
from models.local_posterior import LocalPosterior
from models.model import UDPReg


class LocalPosteriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self, mode='local_rope', **kwargs):
        return dict(gmm_posterior=mode, gmm_radius=.15, gmm_spatial_sigma=.075,
                    gmm_rope_scale=.075, gmm_knn_k=4, n_clu=3,
                    posterior_chunk_size=7, **kwargs)

    def distribution(self, points, config):
        # Identical features are an adversarial case: appearance alone cannot
        # distinguish disconnected regions.
        features = F.normalize(torch.ones(len(points), 8), dim=-1).requires_grad_()
        embeddings = F.normalize(torch.ones(len(points), 12), dim=-1).requires_grad_()
        posterior = LocalPosterior(12, config)
        result = posterior_distribution(points, features, points.new_full((len(points),), .8),
            embeddings, points.new_tensor(.03), config, posterior)
        return result

    def test_disconnected_identical_regions_never_share_a_component(self):
        torch.manual_seed(12)
        left = torch.rand(20, 3) * .04
        points = torch.cat((left, left + torch.tensor([5., 0, 0])))
        for mode in ('local', 'local_rope'):
            with self.subTest(mode=mode):
                result = self.distribution(points, self.config(mode))
                assignment = result['assignment'].to_dense()
                shared = (assignment[:20].sum(0) > 0) & (assignment[20:].sum(0) > 0)
                self.assertFalse(shared.any())
                self.assertTrue(result['local_coverage'].all())
                row, column = result['assignment'].indices()
                self.assertTrue(((points[row] - result['anchors'][column]).norm(dim=-1) <= .15).all())
                teacher, _ = local_teacher(points, result['centers'], result['neighbors'],
                    result['mass'], valid=result['neighbor_mask'])
                self.assertTrue((teacher[~result['neighbor_mask']] == 0).all())
                torch.testing.assert_close(teacher.sum(-1), torch.ones(len(points)))

    def test_uncovered_points_become_outliers_and_cannot_enter_patches(self):
        config = self.config()
        config['n_clu'] = 2  # Deliberately insufficient anchors for both regions.
        points = torch.tensor([[0., 0, 0], [5., 0, 0], [5.01, 0, 0]])
        result = self.distribution(points, config)
        uncovered = ~result['local_coverage']
        self.assertTrue(uncovered.any())
        self.assertTrue((result['assignment'].to_dense()[uncovered] == 0).all())
        torch.testing.assert_close(result['mass'].sum() + result['outlier_mass'], torch.tensor(1.))
        self.assertGreaterEqual(float(result['outlier_mass']), float(uncovered.float().mean()))
        indices, mask, _ = UDPReg._patches(result, 4)
        self.assertFalse(uncovered[indices[mask]].any())

    def test_rope_changes_local_affinity_but_preserves_common_translation(self):
        points = torch.zeros(1, 3)
        anchors = torch.tensor([[.1, 0, 0], [0, .1, 0]])
        queries = torch.zeros(1, 12); queries[:, 0] = 1
        prototypes = queries.expand(2, -1)
        cfg = self.config()
        cfg['gmm_rope_scale'] = .1
        rope, local = LocalPosterior(12, cfg), LocalPosterior(12, self.config('local'))
        neighbors, distance, valid = rope.graph(points, anchors)
        args = (points, queries, anchors, prototypes, neighbors, distance, valid, torch.tensor(.2))
        _, probability = rope(*args)
        _, local_probability = local(*args)
        torch.testing.assert_close(local_probability, torch.full((1, 2), .5))
        self.assertFalse(torch.allclose(probability, local_probability))
        shift = torch.tensor([2., -3., 4.])
        shifted_neighbors, shifted_distance, shifted_valid = rope.graph(points + shift, anchors + shift)
        _, shifted = rope(points + shift, queries, anchors + shift, prototypes,
                          shifted_neighbors, shifted_distance, shifted_valid, torch.tensor(.2))
        # Neighbor ordering can change at a distance tie; compare by component.
        torch.testing.assert_close(torch.zeros_like(probability).scatter(1, neighbors, probability),
            torch.zeros_like(shifted).scatter(1, shifted_neighbors, shifted), atol=2e-6, rtol=2e-5)

    def test_empty_support_has_finite_zero_gradients_without_remote_fallback(self):
        posterior = LocalPosterior(12, self.config())
        points, anchors = torch.zeros(3, 3), torch.ones(2, 3) * 10
        query = torch.randn(3, 12, requires_grad=True)
        prototypes = torch.randn(2, 12, requires_grad=True)
        neighbors, distance, valid = posterior.graph(points, anchors)
        log_probability, probability = posterior(points, query, anchors, prototypes,
            neighbors, distance, valid, torch.tensor(.1))
        self.assertFalse(valid.any())
        self.assertTrue(torch.isfinite(log_probability).all())
        self.assertTrue((probability == 0).all())
        probability.sum().backward()
        self.assertTrue(torch.isfinite(query.grad).all() and (query.grad == 0).all())
        teacher, residual = local_teacher(points, anchors, neighbors, torch.ones(2), valid=valid)
        self.assertTrue((teacher == 0).all() and residual == 0)


if __name__ == '__main__':
    unittest.main()
