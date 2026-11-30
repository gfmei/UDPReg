"""Multi-pair batches: collation, per-pair readout and batched sparse encoding."""
import importlib.util
from functools import partial
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from datasets.dataloader import collate_fn_descriptor, num_pairs, pair_metadata
from tests.test_pipeline import config, small_sparse_config
from tests.test_unsupervised import setup_model


SPCONV_AVAILABLE = importlib.util.find_spec('spconv') is not None


def sample(count, seed, metadata=None):
    rng = np.random.default_rng(seed)
    source = rng.uniform(-.4, .4, (count, 3)).astype(np.float32)
    target = rng.uniform(-.4, .4, (count + 7, 3)).astype(np.float32)
    fields = (source, target, np.ones((count, 1)), np.ones((count + 7, 1)), np.eye(3), np.zeros(3),
              np.empty((0, 2), dtype=np.int64), source, target,
              np.full(count, -1, dtype=np.int64), np.full(count + 7, -1, dtype=np.int64), torch.ones(1))
    return fields if metadata is None else (*fields, metadata)


def unsupervised_config():
    cfg = config()
    cfg.update(training_regime='unsupervised', input_voxel_size=.02)
    return cfg


class CollateTests(unittest.TestCase):
    def test_pairs_are_stacked_and_keep_their_own_fields(self):
        cfg = unsupervised_config()
        view = dict(self_view=False, pseudo_view=True, pseudo_view_pairs=np.array([[0, 1], [2, 3]]),
                    teacher_pose=np.eye(4))
        batch = collate_fn_descriptor([sample(40, 0, view), sample(30, 1)], cfg)
        self.assertEqual(batch['stack_lengths'][0].tolist(), [40, 47, 30, 37])
        self.assertEqual(num_pairs(batch), 2)
        self.assertEqual(len(batch['voxel_offsets']), 4)
        self.assertEqual(len(batch['voxel_inverse']), 40 + 47 + 30 + 37)
        self.assertEqual(sorted(torch.unique(batch['voxel_coords'][:, 0]).tolist()), [0, 1, 2, 3])
        first, second = pair_metadata(batch)
        self.assertTrue(bool(first['pseudo_view']))
        torch.testing.assert_close(first['teacher_pose'], torch.eye(4))
        self.assertNotIn('teacher_pose', second)
        self.assertTrue(all(key not in batch for key in ('self_view', 'pseudo_view', 'teacher_pose')))
        self.assertTrue(set(first).isdisjoint(('rot', 'trans', 'correspondences')))

    def test_single_pair_batches_keep_top_level_fields(self):
        cfg = unsupervised_config()
        batch = collate_fn_descriptor([sample(40, 0, dict(self_view=False, teacher_pose=np.eye(4)))], cfg)
        self.assertNotIn('pair_metadata', batch)
        self.assertIn('teacher_pose', batch)
        self.assertEqual(num_pairs(batch), 1)
        (meta,) = pair_metadata(batch)
        torch.testing.assert_close(meta['teacher_pose'], torch.eye(4))

    def test_multi_pair_batches_require_unsupervised_training(self):
        cfg = config()
        cfg.input_voxel_size = .02
        with self.assertRaisesRegex(ValueError, 'unsupervised'):
            collate_fn_descriptor([sample(40, 0), sample(30, 1)], cfg)

    def test_model_reads_out_every_pair_of_a_batch(self):
        cfg, model, _ = setup_model()
        model.eval()
        rng = torch.Generator().manual_seed(5)
        clouds = [torch.rand(n, 3, generator=rng) * 2 - 1 for n in (59, 53, 47, 61)]
        batch = dict(points=[torch.cat(clouds)], stack_lengths=[torch.tensor([59, 53, 47, 61])])
        outputs = model(batch)
        self.assertEqual(len(outputs), 2)
        for index, output in enumerate(outputs):
            pair = clouds[2 * index:2 * index + 2]
            single = model(dict(points=[torch.cat(pair)], stack_lengths=[torch.tensor([len(c) for c in pair])]))
            torch.testing.assert_close(output['features'], single['features'])
            torch.testing.assert_close(output['source']['probability'], single['source']['probability'])
            torch.testing.assert_close(output['target']['mass'], single['target']['mass'])
            torch.testing.assert_close(output['component_matches'], single['component_matches'])
            torch.testing.assert_close(output['pose'], single['pose'])


@unittest.skipUnless(SPCONV_AVAILABLE and torch.cuda.is_available(), 'spconv and CUDA are required')
class SparseBatchTests(unittest.TestCase):
    def test_sparse_wrapper_routes_every_point_to_its_own_pair_and_side(self):
        from lib.trainer import to_device
        from models import build_model
        cfg = small_sparse_config()
        cfg.training_regime = 'unsupervised'
        model = build_model(cfg).cuda().eval()
        seen = []

        class Passthrough(torch.nn.Module):
            """Returns each voxel's own input value, pair index and side."""
            def forward(self, source, target):
                seen.append((source.batch_size, target.batch_size))
                pair = torch.cat((source.indices[:, 0], target.indices[:, 0])).float()
                side = torch.cat((torch.zeros(len(source.features)), torch.ones(len(target.features)))).cuda()
                return source.features, target.features, pair, side

        model.backbone = Passthrough()
        pairs = [sample(120, 2), sample(90, 3), sample(150, 4)]
        batch = collate_fn_descriptor(pairs, cfg)
        lengths = batch['stack_lengths'][0].tolist()
        cloud = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).float()
        batch['voxel_features'] = torch.zeros_like(batch['voxel_features'])
        batch['voxel_features'][batch['voxel_inverse']] = cloud[:, None]
        features, pair, side = model(to_device(batch, torch.device('cuda')))
        self.assertEqual(seen, [(3, 3)])
        torch.testing.assert_close(features[:, 0].cpu(), cloud)
        torch.testing.assert_close(pair.cpu(), torch.div(cloud, 2, rounding_mode='floor'))
        torch.testing.assert_close(side.cpu(), cloud % 2)

    def test_batched_encoding_agrees_with_single_pairs_up_to_gpu_noise(self):
        # spconv inference is not bit-reproducible, so compare with a tolerance;
        # misrouted points would differ by O(1).
        from lib.trainer import to_device
        from models import build_model
        cfg = small_sparse_config()
        cfg.training_regime = 'unsupervised'
        torch.manual_seed(0)
        model = build_model(cfg).cuda().eval()
        pairs = [sample(3000, 2), sample(2500, 3)]
        device = torch.device('cuda')
        with torch.no_grad():
            batched = model(to_device(collate_fn_descriptor(pairs, cfg), device))
            singles = [model(to_device(collate_fn_descriptor([pair], cfg), device)) for pair in pairs]
        for batched_value, single_values in zip(batched[:2], zip(*singles)):
            difference = (batched_value.float() - torch.cat(single_values).float()).abs()
            self.assertLess(float(difference.mean()), 5e-3)
            self.assertLess(float(difference.flatten().quantile(.99)), 5e-2)

    def test_unsupervised_trainer_runs_multi_pair_batches(self):
        from datasets.indoor import IndoorDataset
        from lib.trainer import UnSupTrainer
        from lib.unsupervised_loss import UnsupervisedDistributionLoss
        from models.model import UDPReg
        cfg = small_sparse_config()
        cfg.update(training_regime='unsupervised', n_clu=5, cluster_hidden_dim=16, gmm_knn_k=4,
                   gmm_candidate_window=4, transport_iterations=5, prevoxelized_input=False,
                   pointcloud_suffix='.pth', self_view_probability=.5, batch_size=2, num_workers=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rng = np.random.default_rng(12)
            names = []
            for index in range(3):
                torch.save(rng.uniform(-.4, .4, (200 + 20 * index, 3)).astype(np.float32), path / f'{index}.pth')
                names.append(f'{index}.pth')
            info = dict(src=names, tgt=names[1:] + names[:1])
            cfg.update(root=directory, snapshot_dir=directory, save_dir=directory, tboard_dir=directory,
                       device=torch.device('cuda'), iter_size=1, max_epoch=1, verbose=False, pretrain='',
                       amp=False)
            dataset = IndoorDataset(info, cfg, data_augmentation=True)
            loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False,
                                                 collate_fn=partial(collate_fn_descriptor, config=cfg))
            cfg.model = UDPReg(cfg).cuda()
            cfg.optimizer = torch.optim.SGD(cfg.model.parameters(), lr=1e-3)
            cfg.scheduler = torch.optim.lr_scheduler.ExponentialLR(cfg.optimizer, gamma=.95)
            cfg.desc_loss = UnsupervisedDistributionLoss(cfg)
            cfg.train_loader = cfg.val_loader = cfg.test_loader = loader
            trainer = UnSupTrainer(cfg)
            before = {name: value.detach().clone() for name, value in cfg.model.state_dict().items()}
            try:
                meters = trainer.inference_one_epoch(1, 'train')
                trainer.inference_one_epoch(1, 'val')
            finally:
                trainer.writer.close()
                trainer.logger.close()
            self.assertTrue(np.isfinite(meters['loss'].avg))
            self.assertTrue(any(not torch.equal(before[name], value)
                                for name, value in cfg.model.state_dict().items()))
            rows = [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([row['pairs'] for row in rows], [3, 3])
            self.assertEqual(rows[0]['optimizer_steps'], 2)
            self.assertEqual(rows[0]['input_points']['real_pairs']['pairs']
                             + rows[0]['input_points']['generated_views']['pairs'], 3)


if __name__ == '__main__':
    unittest.main()
