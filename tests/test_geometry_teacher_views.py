import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from datasets.dataloader import collate_fn_descriptor
from datasets.indoor import IndoorDataset
from lib.trainer import UnSupTrainer
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from tests.test_pipeline import config
from tests.test_unsupervised import setup_model


class GeometryTeacherViewsTests(unittest.TestCase):
    def test_frozen_pairs_use_real_clouds_and_generated_rows_still_crop(self):
        cfg = config()
        cfg.update(training_regime='unsupervised', backbone='spconv', self_view_probability=1.,
                   max_input_points=0, augment_noise=0., prevoxelized_input=False,
                   input_voxel_size=0., pointcloud_suffix='.pth')
        a, b = np.random.default_rng(16).normal(size=(80, 3)), np.ones((45, 3))
        pairs = np.column_stack((np.arange(30), np.arange(30)))
        row = dict(src='a.pth', tgt='b.pth', point_counts=(80, 45), pairs=pairs)
        with tempfile.TemporaryDirectory() as directory:
            cfg.root = directory
            torch.save(a.astype('float32'), Path(directory)/'a.pth')
            torch.save(b.astype('float32'), Path(directory)/'b.pth')
            cfg.pseudo_view_info = str(Path(directory)/'teacher.pkl')
            with open(cfg.pseudo_view_info, 'wb') as f:
                pickle.dump(dict(kind='geometry_teacher_pairs', annotation_inputs=False, rows=[row, None]), f)
            info = dict(src=['a.pth', 'a.pth'], tgt=['b.pth', 'must_not_be_read.pth'],
                        rot=[float('nan')]*2, trans=[float('inf')]*2)
            dataset = IndoorDataset(info, cfg, data_augmentation=True)
            real, generated = dataset[0], dataset[1]
            self.assertEqual((len(real[0]), len(real[1])), (80, 45))
            self.assertFalse(real[-1]['self_view'])
            self.assertTrue(real[-1]['pseudo_view'])
            np.testing.assert_array_equal(real[-1]['pseudo_view_pairs'], pairs)
            self.assertTrue(generated[-1]['self_view'])
            self.assertNotIn('pseudo_view_pairs', generated[-1])
            cfg.input_voxel_size = .02
            batch = collate_fn_descriptor([real], cfg)
            self.assertTrue(batch['pseudo_view'])
            self.assertTrue(set(batch).isdisjoint(('rot', 'trans', 'correspondences')))
            dataset.pseudo_views[0]['point_counts'] = (79, 45)
            with self.assertRaises(ValueError):
                dataset[0]
            cfg.pseudo_view_info = str(Path(directory)/'missing.pkl')
            # Test/evaluation has no dependency on training teacher files.
            sample = IndoorDataset(dict(src=['a.pth'], tgt=['b.pth']), cfg, data_augmentation=False)[0]
            self.assertFalse(sample[-1]['self_view'])
            self.assertNotIn('pseudo_view_pairs', sample[-1])

    def test_predicted_pair_loss_has_gradients_and_is_disabled_by_default(self):
        features = torch.eye(16)
        permutation = torch.arange(16).roll(3)
        target = features[permutation].clone().requires_grad_()
        pairs = torch.stack((torch.arange(16), torch.argsort(permutation)), -1)
        points = torch.arange(16).float()[:, None].repeat(1, 3)
        output = dict(pseudo_view=True, pseudo_view_pairs=pairs,
                      source=dict(features=features, points=points),
                      target=dict(features=target, points=points))
        loss_fn = UnsupervisedDistributionLoss(dict(w_pseudo_view=2.5, self_view_samples=16))
        correct, active = loss_fn.pseudo_view_loss(output)
        wrong, _ = loss_fn.pseudo_view_loss(dict(output, pseudo_view_pairs=torch.arange(16)[:, None].repeat(1, 2)))
        self.assertLess(correct, wrong)
        self.assertEqual(float(active), 1.)
        correct.backward()
        self.assertTrue(torch.isfinite(target.grad).all())
        self.assertGreater(float(target.grad.abs().sum()), 0.)
        zero, active = UnsupervisedDistributionLoss({}).pseudo_view_loss(output)
        self.assertEqual((float(zero), float(active)), (0., 0.))

    def test_trainer_and_direct_encoder_hide_teacher_targets(self):
        class Spy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))
            def forward(self, inputs):
                self.seen = set(inputs)
                return {'weight': self.weight}
        model = Spy()
        objective = lambda out: dict(loss=out['weight'].square().sum(), active=torch.as_tensor(out['pseudo_view']).float())
        harness = SimpleNamespace(model=model, amp=False, desc_loss=objective,
                                  scaler=torch.cuda.amp.GradScaler(enabled=False), _accumulation_steps=1)
        inputs = dict(points=torch.zeros(1, 3), pseudo_view=torch.tensor(True), pseudo_view_pairs=torch.tensor([[0, 0]]))
        for phase, expected in [('train', 1.), ('val', 0.)]:
            result = UnSupTrainer.inference_one_batch(harness, inputs, phase)
            self.assertEqual(result['active'], expected)
            self.assertEqual(model.seen, {'points'})
        _, actual, batch = setup_model()
        seen = []
        handle = actual.encoder.register_forward_pre_hook(lambda _, args: seen.append(set(args[0])))
        actual(dict(batch, pseudo_view=True, pseudo_view_pairs=torch.tensor([[-1, 999]])))
        handle.remove()
        self.assertTrue(seen[0].isdisjoint(('pseudo_view', 'pseudo_view_pairs')))


if __name__ == '__main__':
    unittest.main()
