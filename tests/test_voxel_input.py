import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from datasets.indoor import IndoorDataset
from lib.pointcloud import sparse_quantize, voxel_downsample
from scripts.prepare_voxel_cache import read_vertices
from tests.test_pipeline import config


class InputVoxelTests(unittest.TestCase):
    def test_quantization_matches_ocfnet_floor_unique_indices(self):
        coords = np.random.default_rng(23).normal(size=(2000, 3)) / .05
        expected = np.unique(np.floor(coords).astype(np.int32), axis=0, return_index=True, return_inverse=True)
        actual = sparse_quantize(coords, return_index=True, return_inverse=True)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(actual[0][actual[2]], np.floor(coords))

    def test_representatives_and_barycenters_use_identical_cells(self):
        points = np.array([[.01, 0, 0], [.03, 0, 0], [.08, 0, 0]], dtype=np.float32)
        barycenters, cells, first, inverse = voxel_downsample(points, .05, return_maps=True)
        representatives = voxel_downsample(points, .05, method='representative')
        np.testing.assert_allclose(barycenters, [[.02, 0, 0], [.08, 0, 0]])
        np.testing.assert_array_equal(representatives, points[first])
        np.testing.assert_array_equal(cells[inverse], np.floor(points.astype(np.float64) / .05))

    def test_full_cloud_is_not_limited_to_4096(self):
        cfg = config()
        cfg.update(input_voxel_size=.05, max_input_points=0)
        points = np.column_stack((np.arange(5000) * .1, np.zeros((5000, 2)))).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            torch.save(points, Path(directory) / 'cloud.pth')
            info = dict(rot=[np.eye(3)], trans=[np.zeros(3)], src=['cloud.pth'], tgt=['cloud.pth'])
            dataset = IndoorDataset(info, cfg, data_augmentation=False)
            sample = dataset[0]
            self.assertEqual(len(sample[0]), 5000)
            self.assertEqual(len(sample[1]), 5000)

    def test_cache_method_mismatch_is_rejected(self):
        cfg = config()
        cfg.update(input_voxel_size=.05, input_voxel_method='representative', prevoxelized_input=True)
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            (Path(directory) / 'preprocessing.json').write_text(json.dumps({'voxel_size': .05, 'voxel_method': 'barycenter'}))
            with self.assertRaises(ValueError):
                IndoorDataset({'rot': []}, cfg)

    def test_raw_ply_parser_ignores_camera_properties(self):
        points = np.array([[1., 2, 3], [4., 5, 6]], dtype='<f4')
        header = b'ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nelement camera 1\nproperty float focal\nend_header\n'
        payload = header + points.tobytes() + np.array([999], dtype='<f4').tobytes()
        np.testing.assert_array_equal(read_vertices(payload), points)


if __name__ == '__main__':
    unittest.main()
