import unittest

import numpy as np
import torch

from lib.pointcloud import (batch_grid_subsampling, batch_radius_neighbors,
                            estimate_normals, point_correspondences, radius_graph)
from segmentator import compute_vn, segment_mesh, segment_point


class VoxelTests(unittest.TestCase):
    def test_barycenters_and_features_stay_in_their_batch(self):
        points = np.array([[0.1, 0, 0], [0.3, 0, 0], [0.7, 0, 0], [0.1, 0, 0]], np.float32)
        features = np.array([[1, 2], [3, 4], [5, 6], [9, 10]], np.float32)
        reduced, lengths, feats = batch_grid_subsampling(points, [3, 1], features, sampleDl=0.5)
        np.testing.assert_allclose(reduced, [[0.2, 0, 0], [0.7, 0, 0], [0.1, 0, 0]])
        np.testing.assert_array_equal(lengths, [2, 1])
        np.testing.assert_allclose(feats, [[2, 3], [5, 6], [9, 10]])

    def test_negative_voxels_use_floor(self):
        points = [[-0.2, 0, 0], [0.2, 0, 0]]
        reduced, lengths = batch_grid_subsampling(points, [2], sampleDl=1)
        self.assertEqual(len(reduced), 2)

    def test_majority_labels_and_ties(self):
        points = np.zeros((4, 3), np.float32)
        _, _, labels = batch_grid_subsampling(points, [4], labels=np.array([[3, 8], [3, 7], [2, 8], [3, 7]]))
        np.testing.assert_array_equal(labels, [[3, 7]])

    def test_all_optional_outputs_and_scalar_labels(self):
        reduced = batch_grid_subsampling(np.zeros((2, 3)), [2], np.ones((2, 2)), np.array([4, 4]))
        self.assertEqual(len(reduced), 4)
        self.assertEqual(tuple(reduced[-1].shape), (1,))
        self.assertEqual(reduced[0].dtype, torch.float32)

    def test_max_points_is_per_cloud(self):
        points = np.array([[0, 0, 0], [2, 0, 0]] * 2, np.float32)
        reduced, lengths = batch_grid_subsampling(points, [2, 2], max_p=1)
        self.assertEqual(len(reduced), 2)
        np.testing.assert_array_equal(lengths, [1, 1])

    def test_empty_clouds(self):
        reduced, lengths, features, labels = batch_grid_subsampling(
            np.empty((0, 3)), [0, 0], np.empty((0, 2)), np.empty(0, dtype=np.int64))
        self.assertEqual(tuple(reduced.shape), (0, 3))
        self.assertEqual(tuple(features.shape), (0, 2))
        self.assertEqual(tuple(labels.shape), (0,))
        np.testing.assert_array_equal(lengths, [0, 0])

    def test_invalid_input_is_rejected(self):
        for kwargs in ({'sampleDl': 0}, {'sampleDl': float('nan')}, {'max_p': -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                batch_grid_subsampling(np.zeros((2, 3)), [2], **kwargs)
        with self.assertRaises(ValueError):
            batch_grid_subsampling(np.zeros((2, 3)), [1])


class NeighborTests(unittest.TestCase):
    def test_matches_brute_force_for_both_search_modes(self):
        rng = np.random.default_rng(4)
        queries = rng.normal(size=(12, 3)).astype(np.float32)
        supports = rng.normal(size=(15, 3)).astype(np.float32)
        for limit in (0, 1, 5, 20):
            neighbors = batch_radius_neighbors(queries, supports, [5, 7], [8, 7], 1.5, limit).numpy()
            for i, point in enumerate(queries):
                start, stop = (0, 8) if i < 5 else (8, 15)
                distances = np.linalg.norm(supports[start:stop].astype(np.float64) - point, axis=1)
                expected = np.argsort(distances)
                expected = expected[distances[expected] < 1.5] + start
                if limit:
                    expected = expected[:limit]
                actual = neighbors[i][neighbors[i] < len(supports)]
                np.testing.assert_array_equal(actual, expected)

    def test_nearest_is_first_and_padding_uses_global_support_count(self):
        result = batch_radius_neighbors([[0, 0, 0], [10, 0, 0]],
                                        [[0.5, 0, 0], [0.1, 0, 0]], [2], [2], 1, 2)
        np.testing.assert_array_equal(result, [[1, 0], [2, 2]])

    def test_batches_do_not_mix_identical_coordinates(self):
        points = np.zeros((2, 3))
        result = batch_radius_neighbors(points, points, [1, 1], [1, 1], 1, 5)
        np.testing.assert_array_equal(result, [[0], [1]])

    def test_empty_supports_and_queries(self):
        result = batch_radius_neighbors([[0, 0, 0]], np.empty((0, 3)), [1], [0], 1, 5)
        np.testing.assert_array_equal(result, [[0]])
        result = batch_radius_neighbors(np.empty((0, 3)), [[0, 0, 0]], [0], [1], 1, 5)
        self.assertEqual(tuple(result.shape), (0, 1))

    def test_radius_is_strict(self):
        for limit in (0, 3):
            result = batch_radius_neighbors([[0, 0, 0]], [[1, 0, 0]], [1], [1], 1, limit)
            np.testing.assert_array_equal(result, [[1]])

    def test_radius_graph_excludes_self_and_limits_degree(self):
        graph = radius_graph(np.zeros((6, 3)), 1, max_num_neighbors=2)
        self.assertFalse(torch.any(graph[0] == graph[1]))
        self.assertTrue(torch.all(torch.bincount(graph[1], minlength=6) == 2))
        self.assertEqual(tuple(radius_graph(np.empty((0, 3)), 1).shape), (2, 0))

    def test_invalid_batches(self):
        with self.assertRaises(ValueError):
            batch_radius_neighbors([[0, 0, 0]], [[0, 0, 0]], [1], [0, 1], 1)


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.points = torch.tensor([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]])
        self.normals = torch.tensor([[0., 0, 1], [0., 0, 1], [0., 1, 0], [0., 1, 0]])
        self.edges = torch.tensor([[0, 1], [1, 2], [2, 3]])

    def test_surface_boundary_is_preserved(self):
        result = segment_point(self.points, self.normals, self.edges, segMinVerts=1)
        self.assertEqual(result[0], result[1])
        self.assertEqual(result[2], result[3])
        self.assertNotEqual(result[0], result[2])
        self.assertEqual(result.dtype, torch.int64)

    def test_small_components_merge_across_edges(self):
        result = segment_point(self.points, self.normals, self.edges, segMinVerts=3)
        self.assertEqual(len(result.unique()), 1)

    def test_isolated_and_duplicate_points(self):
        points = torch.zeros(3, 3)
        normals = torch.tensor([[0., 0, 1]] * 3)
        result = segment_point(points, normals, torch.tensor([[0, 1]]), segMinVerts=5)
        self.assertEqual(result[0], result[1])
        self.assertNotEqual(result[0], result[2])
        result = segment_point(points[:0], normals[:0], torch.empty(0, 2, dtype=torch.long))
        self.assertEqual(tuple(result.shape), (0,))

    def test_invalid_edge_is_rejected(self):
        with self.assertRaises(ValueError):
            segment_point(self.points, self.normals, torch.tensor([[0, 4]]))

    def test_mesh_and_degenerate_faces(self):
        vertices = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [4, 4, 4]], np.float32)
        faces = np.array([[0, 1, 2], [0, 0, 0]])
        labels = segment_mesh(vertices, faces, segMinVerts=1)
        self.assertEqual(len(labels[:3].unique()), 1)
        self.assertNotEqual(labels[0], labels[3])
        class Mesh:
            pass
        mesh = Mesh()
        mesh.vertices, mesh.faces = vertices, faces
        normals = compute_vn(mesh)
        self.assertTrue(np.isfinite(normals).all())
        np.testing.assert_allclose(normals[:3], [[0, 0, 1]] * 3)


class GeometryTests(unittest.TestCase):
    def test_transformed_correspondences_and_no_mutation(self):
        source = np.array([[0., 0, 0], [1, 0, 0]], np.float32)
        target = source + [2, 0, 0]
        transform = np.eye(4)
        transform[0, 3] = 2
        before = source.copy()
        matches = point_correspondences(source, target, transform, 0.1)
        np.testing.assert_array_equal(matches, [[0, 0], [1, 1]])
        np.testing.assert_array_equal(source, before)

    def test_no_correspondences_have_shape_and_integer_type(self):
        matches = point_correspondences([[0, 0, 0]], [[4, 0, 0]], np.eye(4), 0.1)
        self.assertEqual(tuple(matches.shape), (0, 2))
        self.assertEqual(matches.dtype, torch.int64)

    def test_planar_normal_estimation(self):
        x, y = np.meshgrid(np.linspace(-0.1, 0.1, 5), np.linspace(-0.1, 0.1, 5))
        normals = estimate_normals(np.column_stack((x.ravel(), y.ravel(), x.ravel() * 0)), radius=1)
        np.testing.assert_allclose(np.abs(normals[:, 2]), 1)
        np.testing.assert_allclose(normals[:, :2], 0, atol=1e-6)

    def test_normal_estimation_on_tiny_cloud(self):
        self.assertTrue(np.isfinite(estimate_normals([[0, 0, 0]])).all())
        self.assertEqual(estimate_normals(np.empty((0, 3))).shape, (0, 3))


if __name__ == '__main__':
    unittest.main()
