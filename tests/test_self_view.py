import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from datasets.dataloader import collate_fn_descriptor
from datasets.indoor import IndoorDataset
from lib.trainer import UnSupTrainer
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from tests.test_pipeline import config
from tests.test_unsupervised import setup_model


class SelfViewTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(29)
        np.random.seed(29)

    def test_generated_views_preserve_identity_with_shared_explicit_cap(self):
        cfg = config()
        cfg.update(training_regime='unsupervised', backbone='spconv', self_view_probability=1.,
                   max_input_points=32, augment_noise=0., prevoxelized_input=False,
                   input_voxel_size=.02, pointcloud_suffix='.pth')
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            torch.save(np.random.normal(size=(180, 3)).astype(np.float32), Path(directory) / 'a.pth')
            info = {'src': ['a.pth'], 'tgt': ['must_not_be_read.pth']}
            with patch('datasets.indoor.point_correspondences', side_effect=AssertionError('Annotation search called')):
                sample = IndoorDataset(info, cfg, data_augmentation=True)[0]
            self.assertTrue(sample[-1]['self_view'])
            self.assertEqual((len(sample[0]), len(sample[1])), (32, 32))
            # Double precision avoids float32 matmul cancellation on the zero
            # diagonal of cdist; it must not hide a point-order mismatch.
            torch.testing.assert_close(torch.cdist(sample[0].double(), sample[0].double()),
                                       torch.cdist(sample[1].double(), sample[1].double()), atol=2e-6, rtol=2e-5)
            batch = collate_fn_descriptor([sample], cfg, [])
            self.assertTrue(bool(batch['self_view']))
            self.assertTrue(set(batch).isdisjoint(('rot', 'trans', 'correspondences')))

    def test_validation_keeps_the_real_pair_and_marker_is_false(self):
        cfg = config()
        cfg.update(training_regime='unsupervised', backbone='spconv', self_view_probability=1.,
                   max_input_points=0, augment_noise=0., prevoxelized_input=False,
                   input_voxel_size=0., pointcloud_suffix='.pth')
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            a, b = np.random.randn(67, 3).astype(np.float32), np.random.randn(31, 3).astype(np.float32)
            torch.save(a, Path(directory)/'a.pth'); torch.save(b, Path(directory)/'b.pth')
            sample = IndoorDataset({'src':['a.pth'], 'tgt':['b.pth']}, cfg, data_augmentation=False)[0]
            self.assertFalse(sample[-1]['self_view'])
            torch.testing.assert_close(sample[0], torch.from_numpy(a))
            torch.testing.assert_close(sample[1], torch.from_numpy(b))

    def test_identity_pair_loss_prefers_correct_features_and_has_gradients(self):
        features = torch.eye(32)
        points = torch.arange(32).float()[:, None].expand(-1, 3) * .3
        target = features.roll(1, 0).clone().requires_grad_()
        output = dict(self_view=True, source=dict(features=features, points=points),
                      target=dict(features=target, points=points+3))
        loss_fn = UnsupervisedDistributionLoss({'self_view_samples':32})
        wrong, active, repeatability, _ = loss_fn.self_view_loss(output)
        self.assertEqual(float(active), 1)
        self.assertEqual(float(repeatability), 0)
        wrong.backward()
        self.assertTrue(torch.isfinite(target.grad).all())
        self.assertGreater(float(target.grad.abs().sum()), 0)
        output['target']['features'] = features
        correct, _, repeatability, cosine = loss_fn.self_view_loss(output)
        self.assertLess(float(correct), float(wrong))
        self.assertEqual(float(repeatability), 1)
        torch.testing.assert_close(cosine, torch.tensor(1.))

    def test_generated_view_mode_remains_independent_of_true_annotations(self):
        cfg, model, batch = setup_model()
        second = copy.deepcopy(model)
        poisoned = dict(batch, rot=torch.full((3, 3), float('nan')),
                        trans=torch.full((3,), float('inf')), correspondences=torch.tensor([[-999,999999]]))
        a, b = model(batch), second(poisoned)
        a['self_view'] = b['self_view'] = True
        first = UnsupervisedDistributionLoss(cfg)(a)['loss']
        other = UnsupervisedDistributionLoss(cfg)(b)['loss']
        torch.testing.assert_close(first, other)
        first.backward(); other.backward()
        for p, q in zip(model.parameters(), second.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad)

    def test_marker_is_loss_only_and_disabled_during_validation(self):
        class Spy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))
                self.seen = None
            def forward(self, inputs):
                self.seen = set(inputs)
                return {'weight': self.weight}
        def objective(output):
            return {'loss': output['weight'].square().sum(),
                    'active': torch.as_tensor(output['self_view']).float()}
        model = Spy()
        harness = SimpleNamespace(model=model, amp=False, desc_loss=objective,
            scaler=torch.cuda.amp.GradScaler(enabled=False), _accumulation_steps=1)
        inputs = {'points':torch.zeros(1,3), 'self_view':torch.tensor(True),
                  'self_view_pairs':torch.tensor([[0,0]]),
                  'rot':torch.full((3,3),float('nan')), 'trans':torch.ones(3), 'correspondences':torch.ones(1,2)}
        for phase, expected in [('train',1.),('val',0.)]:
            result = UnSupTrainer.inference_one_batch(harness, inputs, phase)
            self.assertEqual(result['active'], expected)
            self.assertEqual(model.seen, {'points'})

    def test_direct_model_call_also_hides_markers_and_annotations_from_encoder(self):
        _, model, batch = setup_model()
        seen=[]
        handle=model.encoder.register_forward_pre_hook(lambda _,args:seen.append(set(args[0])))
        model(dict(batch,self_view=torch.tensor(True),rot=torch.full((3,3),float('nan')),
                   trans=torch.zeros(3),correspondences=torch.zeros(1,2)))
        handle.remove()
        self.assertTrue(seen)
        self.assertTrue(seen[0].isdisjoint(('self_view','rot','trans','correspondences')))


if __name__ == '__main__':
    unittest.main()
