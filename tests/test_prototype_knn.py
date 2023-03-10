import unittest

import torch

from lib.prototype_knn import prototype_knn
from models.local_posterior import LocalPosterior


class PrototypeKNNTests(unittest.TestCase):
    def test_chunked_result_matches_dense_search_and_has_no_autograd_graph(self):
        torch.manual_seed(18)
        points = torch.randn(113, 3, dtype=torch.float64, requires_grad=True)
        centers = torch.randn(17, 3, dtype=torch.float64, requires_grad=True)
        expected, expected_ids = (points[:, None]-centers[None]).square().sum(-1).topk(5, largest=False)
        for chunk in (1, 23, 2048):
            ids, distances = prototype_knn(points, centers, k=5, chunk_size=chunk)
            torch.testing.assert_close(ids, expected_ids)
            torch.testing.assert_close(distances, expected)
            self.assertFalse(distances.requires_grad)

    def test_single_reference_clamps_k_and_preserves_every_query(self):
        points = torch.tensor([[0.,0,0], [1.,2,3], [-4.,5,6]])
        ids, distances = prototype_knn(points, torch.zeros(1,3), k=8, chunk_size=2)
        self.assertEqual(tuple(ids.shape), (3,1))
        self.assertTrue((ids == 0).all())
        torch.testing.assert_close(distances[:,0], points.square().sum(-1))

    def test_auto_and_multicurve_modes_respect_the_same_radius(self):
        torch.manual_seed(19)
        points, centers = torch.rand(63,3), torch.rand(9,3)
        outputs=[]
        for backend in ('auto','exact','multicurve'):
            posterior=LocalPosterior(12,dict(gmm_neighbor_backend=backend,gmm_radius=.25,gmm_knn_k=4))
            ids, distance, valid=posterior.graph(points, centers)
            actual=(points[:,None]-centers[ids]).square().sum(-1)
            torch.testing.assert_close(distance, actual)
            self.assertTrue((distance[valid] <= .25**2).all())
            outputs.append((ids,distance,valid))
        # The curve window covers all nine prototypes in this case.
        for result in outputs[1:]:
            for a,b in zip(outputs[0],result):
                torch.testing.assert_close(a,b)


if __name__=='__main__':
    unittest.main()
