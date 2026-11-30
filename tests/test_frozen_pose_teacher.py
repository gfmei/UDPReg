import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from datasets.dataloader import collate_fn_descriptor
from datasets.indoor import IndoorDataset
from lib.trainer import UnSupTrainer
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from tests.test_pipeline import config


def _residual(pose, src, tgt, pairs):
    pose = np.asarray(pose, dtype=np.float64)
    src, tgt = np.asarray(src, dtype=np.float64), np.asarray(tgt, dtype=np.float64)
    moved = src[pairs[:, 0]] @ pose[:3, :3].T + pose[:3, 3]
    return np.abs(moved - tgt[pairs[:, 1]]).max()


class FrozenPoseTeacherTests(unittest.TestCase):
    def _dataset(self, directory, frozen=True):
        cfg = config()
        cfg.update(training_regime='unsupervised', backbone='spconv', self_view_probability=1.,
                   max_input_points=0, augment_noise=0., self_view_noise=0., prevoxelized_input=False,
                   input_voxel_size=0., pointcloud_suffix='.pth', self_view_crop=True,
                   frozen_pose_teacher=frozen)
        rng = np.random.default_rng(3)
        a = rng.uniform(-1, 1, size=(400, 3))
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('zyx', [.7, -.4, 1.1]).as_matrix()
        T[:3, 3] = [.3, -1.2, .5]
        b = a @ T[:3, :3].T + T[:3, 3]
        pairs = np.column_stack((np.arange(400), np.arange(400)))
        cfg.root = directory
        torch.save(a.astype('float32'), Path(directory) / 'a.pth')
        torch.save(b.astype('float32'), Path(directory) / 'b.pth')
        cfg.pseudo_view_info = str(Path(directory) / 'teacher.pkl')
        row = dict(src='a.pth', tgt='b.pth', point_counts=(400, 400), pairs=pairs, pose=T)
        with open(cfg.pseudo_view_info, 'wb') as f:
            pickle.dump(dict(kind='geometry_teacher_pairs', annotation_inputs=False, rows=[row, None]), f)
        info = dict(src=['a.pth', 'a.pth'], tgt=['b.pth', 'must_not_be_read.pth'],
                    rot=[float('nan')] * 2, trans=[float('inf')] * 2)
        return cfg, IndoorDataset(info, cfg, data_augmentation=True), pairs

    def test_teacher_pose_follows_augmentation_for_real_and_generated_views(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg, dataset, pairs = self._dataset(directory)
            for seed in range(12):
                np.random.seed(seed)
                real, generated = dataset[0], dataset[1]
                self.assertLess(_residual(real[-1]['teacher_pose'], real[0], real[1], pairs), 1e-4)
                view = generated[-1]
                self.assertTrue(view['self_view'])
                self.assertLess(_residual(view['teacher_pose'], generated[0], generated[1],
                                          np.asarray(view['self_view_pairs'])), 1e-4)
            cfg.input_voxel_size = .02
            batch = collate_fn_descriptor([real], cfg)
            self.assertEqual(tuple(batch['teacher_pose'].shape), (4, 4))
            self.assertTrue(set(batch).isdisjoint(('rot', 'trans', 'correspondences')))
            # Disabled by default, and never present without augmentation (evaluation).
            _, off, _ = self._dataset(directory, frozen=False)
            self.assertNotIn('teacher_pose', off[0][-1])
            evaluation = IndoorDataset(dict(src=['a.pth'], tgt=['b.pth']), cfg, data_augmentation=False)[0]
            self.assertNotIn('teacher_pose', evaluation[-1])

    def test_trainer_and_encoder_never_see_teacher_pose(self):
        class Spy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))

            def forward(self, inputs):
                self.seen = set(inputs)
                return {'weight': self.weight}

        model = Spy()
        captured = {}

        def objective(out):
            captured['has_pose'] = 'teacher_pose' in out
            return dict(loss=out['weight'].square().sum())

        harness = SimpleNamespace(model=model, amp=False, desc_loss=objective,
                                  scaler=torch.cuda.amp.GradScaler(enabled=False), _accumulation_steps=1)
        inputs = dict(points=torch.zeros(1, 3), teacher_pose=torch.eye(4))
        for phase, expected in [('train', True), ('val', False)]:
            UnSupTrainer.inference_one_batch(harness, inputs, phase)
            self.assertEqual(model.seen, {'points'})
            self.assertEqual(captured['has_pose'], expected)

    def test_frozen_pose_replaces_self_estimate_and_pairs_components(self):
        centers = torch.tensor([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
        pose = torch.eye(4)
        pose[:3, 3] = torch.tensor([2., 0, 0])
        moved = centers + pose[:3, 3]
        features = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
        def side(c):
            return dict(centers=c, mass=torch.ones(5), feature_centers=features.clone().requires_grad_(),
                        features=features, points=c)
        output = dict(source=side(centers), target=side(moved), teacher_pose=pose,
                      pose=torch.eye(4), pose_valid=torch.tensor(True),
                      component_matches=torch.zeros((0, 2), dtype=torch.long))
        loss = UnsupervisedDistributionLoss(dict(frozen_pose_teacher=True, teacher_component_radius=.2))
        out = loss.frozen_pose(dict(output))
        self.assertTrue(torch.equal(out['pose'], pose))
        self.assertTrue(bool(out['pose_valid']))
        self.assertTrue(torch.equal(out['pose_component_matches'], torch.stack((torch.arange(5),) * 2, -1)))
        value, fraction, _ = loss.pseudo_loss(out)
        self.assertTrue(torch.isfinite(value))
        value.backward()
        # No teacher for this pair: never fall back to the network's own pose.
        missing = loss.frozen_pose({k: v for k, v in output.items() if k != 'teacher_pose'})
        self.assertFalse(bool(missing['pose_valid']))
        zero, _, _ = loss.pseudo_loss(missing)
        self.assertEqual(float(zero), 0.)
        # Feature disabled: output untouched.
        untouched = UnsupervisedDistributionLoss({}).frozen_pose(dict(output))
        self.assertTrue(torch.equal(untouched['pose'], torch.eye(4)))

    def test_teacher_overlap_targets_follow_frozen_pose_on_real_pairs_only(self):
        generator = torch.Generator().manual_seed(0)
        source_points = torch.rand(300, 3, generator=generator) * 2
        pose = torch.eye(4)
        pose[:3, :3] = torch.as_tensor(Rotation.from_euler('z', .5).as_matrix(), dtype=torch.float32)
        pose[:3, 3] = torch.tensor([1., -2, .5])
        # Only the first 100 source points are seen by the target; the rest of
        # the target lies far away.
        seen = source_points[:100] @ pose[:3, :3].T + pose[:3, 3]
        target_points = torch.cat((seen, seen[:50] + 10.))
        source_visible = (torch.arange(300) < 100).float()
        target_visible = (torch.arange(150) < 100).float()

        def output(source_overlap, target_overlap, **flags):
            return dict(source=dict(points=source_points, overlap=source_overlap),
                        target=dict(points=target_points, overlap=target_overlap),
                        teacher_pose=pose, **flags)

        loss = UnsupervisedDistributionLoss(dict(w_teacher_overlap=1., teacher_overlap_radius=.01))
        right = loss.teacher_overlap_loss(output(source_visible * .98 + .01, target_visible * .98 + .01,
                                                 pseudo_view=True))
        flat = [torch.full((n,), .5, requires_grad=True) for n in (300, 150)]
        uniform = loss.teacher_overlap_loss(output(*flat, pseudo_view=True))
        self.assertLess(float(right), float(uniform))
        uniform.backward()
        # Gradient raises the visible scores and lowers the hidden ones.
        for scores, visible in zip(flat, (source_visible, target_visible)):
            self.assertTrue(bool((scores.grad[visible > .5] < 0).all()))
            self.assertTrue(bool((scores.grad[visible < .5] > 0).all()))
        # Generated views keep their exact objective; disabled weight is inert.
        self.assertEqual(float(loss.teacher_overlap_loss(output(*flat, pseudo_view=True, self_view=True))), 0.)
        self.assertEqual(float(loss.teacher_overlap_loss(output(*flat, pseudo_view=False))), 0.)
        off = UnsupervisedDistributionLoss({}).teacher_overlap_loss(output(*flat, pseudo_view=True))
        self.assertEqual(float(off), 0.)


if __name__ == '__main__':
    unittest.main()
