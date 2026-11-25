"""
Author: Shengyu Huang
Last modified: 30.11.2020
"""

import os
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from segmentator import segment_point
from torch.utils.data import Dataset

from lib.pointcloud import as_numpy, estimate_normals, point_correspondences, radius_graph, voxel_downsample
from lib.utils import normal_redirect


class IndoorDataset(Dataset):
    """
    Load subsampled coordinates, relative rotation and translation
    Output(torch.Tensor):
        src_pcd:        [N,3]
        tgt_pcd:        [M,3]
        rot:            [3,3]
        trans:          [3,1]
    """

    def __init__(self, infos, config, data_augmentation=True):
        super(IndoorDataset, self).__init__()
        self.infos = infos
        self.base_dir = config.root
        self.overlap_radius = config.overlap_radius
        self.data_augmentation = data_augmentation
        self.config = config
        self.unsupervised = config.get('training_regime', 'unsupervised') == 'unsupervised'
        self.self_view_probability = config.get('self_view_probability', 0.)
        if not 0 <= self.self_view_probability <= 1:
            raise ValueError('self_view_probability must be between zero and one')
        if self.self_view_probability and not self.unsupervised:
            raise ValueError('Self-generated views are available only in the unsupervised path')
        overlap_range = config.get('self_view_overlap_range')
        if overlap_range is not None:
            if (len(overlap_range) != 2 or not 0 < overlap_range[0] <= overlap_range[1] <= 1 or
                    not config.get('self_view_crop', False)):
                raise ValueError('self_view_overlap_range needs crop mode and 0 < min <= max <= 1')

        self.rot_factor = 1.
        self.augment_noise = config.augment_noise
        self.max_points = config.get('max_input_points', 0) or 0
        if self.max_points < 0:
            raise ValueError('max_input_points must be nonnegative; 0 keeps the full cloud')
        self.input_voxel_size = config.get('input_voxel_size', 0)
        self.input_voxel_method = config.get('input_voxel_method', 'barycenter')
        self.pointcloud_suffix = config.get('pointcloud_suffix', '.pth')
        self.prevoxelized = config.get('prevoxelized_input', False)
        if self.prevoxelized:
            manifest_path = Path(self.base_dir) / 'preprocessing.json'
            with manifest_path.open() as handle:
                manifest = json.load(handle)
            if not np.isclose(manifest['voxel_size'], self.input_voxel_size, rtol=0, atol=1e-12):
                raise ValueError('cached point-cloud voxel size does not match input_voxel_size')
            if manifest.get('voxel_method', 'barycenter') != self.input_voxel_method:
                raise ValueError('cached point-cloud aggregation does not match input_voxel_method')
        # view point
        self.view_point = np.array([0., 0., 0.])
        self.voxel_size = config.voxel_size
        self.compute_superpoints = config.get('compute_superpoints',
            config.get('mode', 'train') == 'test' and config.get('registration_method', 'gmm') == 'superpoints')

    def __len__(self):
        return len(self.infos['src'])

    def _load_cloud(self, relative):
        path = (Path(self.base_dir) / relative).with_suffix(self.pointcloud_suffix)
        if self.pointcloud_suffix == '.npy':
            points = np.array(np.load(path, mmap_mode='r'), dtype=np.float32, copy=True)
        else:
            points = np.array(as_numpy(torch.load(path, map_location='cpu', weights_only=False)), dtype=np.float32, copy=True)
        if self.input_voxel_size and not self.prevoxelized:
            points = voxel_downsample(points, self.input_voxel_size, method=self.input_voxel_method)
        return points

    def __getitem__(self, item):
        seed = self.config.get('augmentation_seed')
        if seed is None or not self.data_augmentation:
            return self._get_item(item)
        # Optional one-epoch ablation control: every arm sees identical real
        # pair augmentations and the same synthetic/real selection by sample.
        state = np.random.get_state()
        np.random.seed(int(np.random.SeedSequence([int(seed), item]).generate_state(1)[0]))
        try:
            return self._get_item(item)
        finally:
            np.random.set_state(state)

    def _get_item(self, item):
        # get transformation
        # Pair filenames are sufficient for unsupervised training. Never read
        # annotation transforms or construct truth correspondences in this path.
        rot = np.eye(3, dtype=np.float32) if self.unsupervised else np.array(self.infos['rot'][item], dtype=np.float32, copy=True)
        trans = np.zeros((3, 1), dtype=np.float32) if self.unsupervised else np.array(self.infos['trans'][item], dtype=np.float32, copy=True).reshape(3, 1)

        # get pointcloud
        src_path = os.path.join(self.base_dir, self.infos['src'][item])
        tgt_path = os.path.join(self.base_dir, self.infos['tgt'][item])
        # The trusted dataset .pth files can contain either NumPy arrays or tensors.
        self_view = bool(self.data_augmentation and self.self_view_probability and
                         np.random.random() < self.self_view_probability)
        src_pcd = self._load_cloud(self.infos['src'][item])
        # Preserve point identity/order under independently perturbed views.
        # Neither annotation transforms nor annotation correspondences are read.
        tgt_pcd = src_pcd.copy() if self_view else self._load_cloud(self.infos['tgt'][item])
        if not len(src_pcd) or not len(tgt_pcd):
            raise ValueError(f'empty point cloud in pair {item}: {src_path}, {tgt_path}')

        # if we get too many points, we do some downsampling
        if self.max_points and src_pcd.shape[0] > self.max_points:
            idx = np.random.permutation(src_pcd.shape[0])[:self.max_points]
            src_pcd = src_pcd[idx]
            if self_view:
                tgt_pcd = tgt_pcd[idx]
        if not self_view and self.max_points and tgt_pcd.shape[0] > self.max_points:
            idx = np.random.permutation(tgt_pcd.shape[0])[:self.max_points]
            tgt_pcd = tgt_pcd[idx]

        generated_pairs = None
        if self_view and self.config.get('self_view_crop', False):
            from datasets.generated_views import partial_views
            src_pcd, tgt_pcd, generated_pairs = partial_views(src_pcd,
                self.config.get('self_view_crop_min', .45), self.config.get('self_view_crop_max', .8),
                overlap_range=self.config.get('self_view_overlap_range'))

        # add gaussian noise
        if self.data_augmentation:
            # rotate the point cloud
            euler_ab = np.random.rand(3) * np.pi * 2 / self.rot_factor  # anglez, angley, anglex
            rot_ab = Rotation.from_euler('zyx', euler_ab).as_matrix()
            if np.random.rand(1)[0] > 0.5:
                src_pcd = np.matmul(rot_ab, src_pcd.T).T
                rot = np.matmul(rot, rot_ab.T)
            else:
                tgt_pcd = np.matmul(rot_ab, tgt_pcd.T).T
                rot = np.matmul(rot_ab, rot)
                trans = np.matmul(rot_ab, trans)

            src_pcd += (np.random.rand(src_pcd.shape[0], 3) - 0.5) * self.augment_noise
            tgt_pcd += (np.random.rand(tgt_pcd.shape[0], 3) - 0.5) * self.augment_noise
            if self_view:
                distance = self.config.get('self_view_translation', .5)
                tgt_pcd += np.random.uniform(-distance, distance, size=(1, 3))

        if trans.ndim == 1:
            trans = trans[:, None]

        # get correspondence at fine level
        tsfm = np.eye(4)
        tsfm[:3, :3], tsfm[:3, 3] = rot, trans[:, 0]
        correspondences = (torch.empty((0, 2), dtype=torch.long) if self.unsupervised else
                           point_correspondences(src_pcd, tgt_pcd, tsfm, self.overlap_radius))

        src_feats = np.ones_like(src_pcd[:, :1]).astype(np.float32)
        tgt_feats = np.ones_like(tgt_pcd[:, :1]).astype(np.float32)
        rot = rot.astype(np.float32)
        trans = trans.astype(np.float32)
        if self.compute_superpoints:
            src_normals = torch.from_numpy(normal_redirect(src_pcd, estimate_normals(src_pcd),
                                                           view_point=src_pcd.mean(0))).float()
            tgt_normals = torch.from_numpy(normal_redirect(tgt_pcd, estimate_normals(tgt_pcd),
                                                           view_point=tgt_pcd.mean(0))).float()
        src_pcd = torch.from_numpy(src_pcd).float()
        tgt_pcd = torch.from_numpy(tgt_pcd).float()
        if self.compute_superpoints:
            src_spt_ids = segment_point(src_pcd, src_normals, radius_graph(src_pcd, self.voxel_size).T,
                                         kThresh=0.005, segMinVerts=64)
            tgt_spt_ids = segment_point(tgt_pcd, tgt_normals, radius_graph(tgt_pcd, self.voxel_size).T,
                                         kThresh=0.005, segMinVerts=64)
        else:
            # Training/validation losses do not use superpoints.
            src_spt_ids = torch.zeros(len(src_pcd), dtype=torch.long)
            tgt_spt_ids = torch.zeros(len(tgt_pcd), dtype=torch.long)

        result = (src_pcd, tgt_pcd, src_feats, tgt_feats, rot, trans, correspondences, src_pcd, tgt_pcd,
                  src_spt_ids, tgt_spt_ids, torch.ones(1))
        if self.self_view_probability:
            metadata = {'self_view': self_view}
            if generated_pairs is not None:
                metadata['self_view_pairs'] = torch.from_numpy(generated_pairs)
            return (*result, metadata)
        return result
