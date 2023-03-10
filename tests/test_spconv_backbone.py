import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datasets.sparse_collate import collate_sparse_pair


SPCONV_AVAILABLE = importlib.util.find_spec('spconv') is not None


class SparseCollateTests(unittest.TestCase):
    def test_duplicates_map_back_and_clouds_remain_isolated(self):
        points = torch.tensor([[-.031, 0, 0], [-.035, 0, 0], [.021, 0, 0],
                               [-.031, 0, 0], [-.035, 0, 0]])
        features = torch.tensor([[1.], [3.], [8.], [10.], [12.]])
        result = collate_sparse_pair(points, features, torch.tensor([3, 2]), .02)
        inverse = result['voxel_inverse']
        self.assertEqual(inverse[0], inverse[1])
        self.assertNotEqual(inverse[0], inverse[3])
        torch.testing.assert_close(result['voxel_features'][inverse], torch.tensor([[2.], [2.], [8.], [11.], [11.]]))
        original_grid = torch.floor(points / .02).long()
        indices = result['voxel_coords'][inverse]
        restored = indices[:, 1:] + result['voxel_offsets'][indices[:, 0].long()]
        torch.testing.assert_close(restored.long(), original_grid)
        self.assertTrue((result['voxel_coords'][:, 1:] >= 0).all())
        self.assertTrue((result['voxel_offsets'] % 8 == 0).all())

    def test_sparse_data_loader_needs_no_kpconv_calibration(self):
        from datasets.dataloader import get_dataloader
        from tests.test_pipeline import config
        cfg = config()
        cfg.update(backbone='spconv', input_voxel_size=.02)
        points = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
        sample = (points, points, np.ones((50, 1)), np.ones((50, 1)), np.eye(3), np.zeros(3),
                  np.empty((0, 2), dtype=np.int64), points, points, torch.ones(1))
        class Dataset:
            config = cfg
            def __len__(self): return 1
            def __getitem__(self, index): return sample
        with patch('datasets.dataloader.calibrate_neighbors', side_effect=AssertionError('KPConv calibration called')):
            loader, limits = get_dataloader(Dataset(), num_workers=0)
            batch = next(iter(loader))
        self.assertEqual(limits, [])
        self.assertNotIn('neighbors', batch)
        self.assertEqual(len(batch['points'][0]), 100)
        self.assertEqual(len(batch['voxel_inverse']), 100)


@unittest.skipUnless(SPCONV_AVAILABLE, 'spconv is not installed')
class SparseNormalizationTests(unittest.TestCase):
    def test_single_cloud_fast_reduction_matches_upstream_scatter_values_and_gradients(self):
        from models.spconv_backbone import SparseInstanceNorm
        class Tensor(SimpleNamespace):
            def replace_feature(self, value):
                return Tensor(features=value, indices=self.indices, batch_size=self.batch_size)
        norm = SparseInstanceNorm(7)
        values = torch.randn(53, 7, requires_grad=True)
        indices = torch.zeros(53, 4, dtype=torch.int32)
        fast = norm(Tensor(features=values, indices=indices, batch_size=1)).features
        reference = norm(Tensor(features=values, indices=indices, batch_size=2)).features
        torch.testing.assert_close(fast, reference)
        weight = torch.randn_like(values)
        a = torch.autograd.grad((fast * weight).sum(), values)[0]
        b = torch.autograd.grad((reference * weight).sum(), values)[0]
        torch.testing.assert_close(a, b)

    def test_instance_norm_uses_each_cloud_and_fp32_statistics(self):
        from models.spconv_backbone import SparseInstanceNorm
        class Tensor(SimpleNamespace):
            def replace_feature(self, value):
                return Tensor(features=value, indices=self.indices, batch_size=self.batch_size)
        ids = torch.arange(70004) % 2
        values = torch.ones(70004, 2, dtype=torch.float16)
        values[ids == 1] *= 1000
        indices = torch.zeros(70004, 4, dtype=torch.int32)
        indices[:, 0] = ids
        result = SparseInstanceNorm(2)(Tensor(features=values, indices=indices, batch_size=2))
        self.assertTrue(torch.isfinite(result.features).all())
        torch.testing.assert_close(result.features, torch.zeros_like(values))


@unittest.skipUnless(SPCONV_AVAILABLE and torch.cuda.is_available(), 'spconv and CUDA are required')
class SparseModelTests(unittest.TestCase):
    def test_inverse_alignment_full_point_mapping_amp_and_backward(self):
        from datasets.dataloader import collate_fn_descriptor
        from models import build_model
        from tests.test_pipeline import config
        cfg = config()
        cfg.update(backbone='spconv', input_voxel_size=.02, sparse_channels=[8, 16, 24, 32],
                   sparse_decoder_channels=[8, 16, 24], sparse_stem_kernel_size=5)
        rng = np.random.default_rng(4)
        points = rng.uniform(-.25, .25, (63, 3)).astype(np.float32)
        points = np.concatenate((points, points[:1]))
        target = rng.uniform(-.25, .25, (50, 3)).astype(np.float32)
        sample = (points, target, np.ones((64, 1)), np.ones((50, 1)), np.eye(3), np.zeros(3),
                  np.empty((0, 2), dtype=np.int64), points, target, torch.ones(1))
        batch = collate_fn_descriptor([sample], cfg, [])
        batch = {key: [x.cuda() for x in value] if isinstance(value, list) else value.cuda()
                 for key, value in batch.items()}
        model = build_model(cfg).cuda()
        captured = []
        handle = model.final.register_forward_hook(lambda module, args, output: captured.append(output.indices.clone()))
        with torch.cuda.amp.autocast():
            outputs = model(batch)
        handle.remove()
        self.assertEqual(len(captured), 2)
        captured[1][:, 0] = 1
        torch.testing.assert_close(torch.cat(captured), batch['voxel_coords'])
        self.assertEqual(outputs[0].shape, (114, cfg.final_feats_dim))
        self.assertTrue(all(torch.isfinite(value).all() for value in outputs))
        torch.testing.assert_close(outputs[0][0], outputs[0][63])
        loss = sum(value.square().mean() for value in outputs)
        loss.backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                            if parameter.grad is not None))
        model.eval()
        with torch.no_grad():
            expected = model(batch)
            # A stride-aligned translation changes physical coordinates without
            # changing the sparse grid, feature-only cross attention or RoPE.
            target_rows = batch['voxel_coords'][:, 0] == 1
            batch['voxel_coords'][target_rows, 1:] += 8
            batch['spatial_shape'] += 8
            actual = model(batch)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=2e-4, atol=2e-5)
        with torch.inference_mode(), torch.cuda.amp.autocast():
            prediction = model(batch)
        for value, reference in zip(prediction, actual):
            self.assertEqual(value.dtype, torch.float32)
            torch.testing.assert_close(value, reference)


if __name__ == '__main__':
    unittest.main()
