import unittest

from easydict import EasyDict
import torch
from torch import nn
from torch.nn import functional as F

from lib.rotation_averaging import rotation_average_encoding


class RotationAveragingTests(unittest.TestCase):
    def test_sparse_remapping_keeps_original_point_identity_and_hides_labels(self):
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def encode(self, batch):
                self.calls += 1
                self.assertions(batch)
                descriptor = batch['voxel_features'][batch['voxel_inverse']]
                return descriptor, descriptor[:, 0], descriptor[:, 1]

        model = Encoder().eval()
        points = torch.tensor([[.13, -.21, .32], [-.44, .28, .12], [.51, .37, -.23],
                               [.13, -.21, .32], [-.44, .28, .12], [.51, .37, -.23]])
        features = torch.arange(1, 19).reshape(6, 3).float()
        batch = dict(points=[points], features=features, stack_lengths=[torch.tensor([3, 3])],
                     self_view_pairs=torch.tensor([[999, -1]]), pseudo_view=torch.tensor(True),
                     rot=torch.full((3, 3), float('nan')))
        model.assertions = lambda b: self.assertTrue(set(b).isdisjoint(batch.keys() - {
            'points', 'features', 'stack_lengths'}))
        cfg = EasyDict(backbone='spconv', input_voxel_size=.02)
        descriptor, overlap, saliency = rotation_average_encoding(model, batch, cfg, 4, 'cpu')
        torch.testing.assert_close(descriptor, F.normalize(features, dim=-1))
        torch.testing.assert_close(overlap, features[:, 0])
        torch.testing.assert_close(saliency, features[:, 1])
        self.assertEqual(model.calls, 4)
        torch.testing.assert_close(batch['points'][0], points)

    def test_invalid_mode_is_rejected(self):
        cfg = EasyDict(backbone='spconv', input_voxel_size=.02)
        for model, views, config in [(nn.Linear(1, 1), 4, cfg),
                                      (nn.Linear(1, 1).eval(), 3, cfg)]:
            with self.assertRaises(ValueError):
                rotation_average_encoding(model, {}, config, views, 'cpu')


if __name__ == '__main__':
    unittest.main()
