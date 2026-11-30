import importlib.util
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml


SMALL_SPARSE = dict(sparse_channels=[8, 16, 24, 32], sparse_decoder_channels=[8, 16, 24])


@unittest.skipUnless(importlib.util.find_spec('spconv') is not None and torch.cuda.is_available(),
                     'spconv and CUDA are required')
class CLITests(unittest.TestCase):
    def test_unsupervised_entrypoint_needs_only_pair_filenames(self):
        project = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((project / 'configs/train/indoor.yaml').read_text())
        cfg['model'].pop('training_regime')  # Missing regime must safely default to unsupervised.
        cfg['model'].update(final_feats_dim=8, n_clu=5, cluster_hidden_dim=16, gmm_knn_k=4,
                            gmm_candidate_window=4, **SMALL_SPARSE)
        cfg['overlap_attention_module']['gnn_feats_dim'] = 32
        cfg['loss']['transport_iterations'] = 5
        cfg['optimiser']['max_epoch'] = 1
        cfg['dataset'].update(num_workers=0, prevoxelized_input=False, pointcloud_suffix='.pth')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            points = np.random.default_rng(12).uniform(-.4, .4, (256, 3)).astype(np.float32)
            torch.save(points, path / 'cloud.pth')
            with (path / 'pairs.pkl').open('wb') as handle:
                pickle.dump({'src': ['cloud.pth'], 'tgt': ['cloud.pth']}, handle)
            cfg['dataset'].update(train_info=str(path / 'pairs.pkl'), val_info=str(path / 'pairs.pkl'))
            (path / 'config.yaml').write_text(yaml.safe_dump(cfg))
            result = subprocess.run([sys.executable, 'main.py', str(path / 'config.yaml'), '--device', 'cuda',
                '--root', directory, '--snapshot-dir', str(path / 'output')], cwd=project,
                capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            state = torch.load(path / 'output/checkpoints/model_latest.pth', map_location='cpu', weights_only=False)
            self.assertEqual(state['training_regime'], 'unsupervised')
            self.assertIn('cluster.0.weight', state['state_dict'])
            rows = [__import__('json').loads(line) for line in (path / 'output/metrics.jsonl').read_text().splitlines()]
            self.assertTrue(all('circle_loss' not in row['metrics'] and 'self_consistency' in row['metrics'] for row in rows))

    def test_supervised_training_command_creates_checkpoint(self):
        project = Path(__file__).resolve().parents[1]
        config = yaml.safe_load((project / 'configs/train/indoor.yaml').read_text())
        config['model'].update(training_regime='supervised_legacy', final_feats_dim=8, **SMALL_SPARSE)
        config['overlap_attention_module']['gnn_feats_dim'] = 32
        config['loss'].update(pos_margin=.1, neg_margin=1.4, pos_radius=.0375, safe_radius=.1,
                              matchability_radius=.05, w_circle_loss=1., w_overlap_loss=1., w_saliency_loss=0.)
        config['optimiser']['max_epoch'] = 1
        config['dataset'].update(num_workers=0, prevoxelized_input=False, pointcloud_suffix='.pth')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            points = np.random.default_rng(9).uniform(-0.4, 0.4, (256, 3)).astype(np.float32)
            torch.save(points, path / 'cloud.pth')
            infos = dict(rot=[np.eye(3)], trans=[np.zeros(3)], src=['cloud.pth'], tgt=['cloud.pth'])
            with (path / 'info.pkl').open('wb') as handle:
                pickle.dump(infos, handle)
            config['dataset'].update(train_info=str(path / 'info.pkl'), val_info=str(path / 'info.pkl'))
            (path / 'config.yaml').write_text(yaml.safe_dump(config))
            result = subprocess.run([sys.executable, 'main.py', str(path / 'config.yaml'),
                                     '--device', 'cuda', '--root', directory, '--snapshot-dir', str(path / 'output')],
                                    cwd=project, capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            checkpoint = path / 'output/checkpoints/model_1.pth'
            self.assertTrue(checkpoint.exists(), result.stdout + result.stderr)
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.assertEqual(state['epoch'], 1)
            self.assertIn('scaler', state)


if __name__ == '__main__':
    unittest.main()
