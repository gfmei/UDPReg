"""
Author: Shengyu Huang
Last modified: 30.11.2020
"""

import os
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from torch.utils.data import Dataset

from lib.pointcloud import as_numpy, point_correspondences, voxel_downsample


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
        self.self_view_noise = config.get('self_view_noise', self.augment_noise)
        if not np.isfinite(self.self_view_noise) or self.self_view_noise < 0:
            raise ValueError('self_view_noise must be finite and nonnegative')
        self.self_view_keep_probability = config.get('self_view_keep_probability', 1.)
        if not 0 < self.self_view_keep_probability <= 1:
            raise ValueError('self_view_keep_probability must be in (0, 1]')
        self.max_points = config.get('max_input_points', 0) or 0
        if self.max_points < 0:
            raise ValueError('max_input_points must be nonnegative; 0 keeps the full cloud')
        self.pseudo_views = None
        self.frozen_pose_teacher = bool(config.get('frozen_pose_teacher', False))
        pseudo_path = config.get('pseudo_view_info')
        if pseudo_path and data_augmentation:
            if not self.unsupervised or self.max_points:
                raise ValueError('Frozen geometry-teacher pairs need unsupervised full-point training')
            with open(pseudo_path, 'rb') as handle:
                teacher = pickle.load(handle)
            if teacher.get('kind') != 'geometry_teacher_pairs' or teacher.get('annotation_inputs') is not False:
                raise ValueError('Expected provenance-marked geometry-only teacher pairs')
            self.pseudo_views = teacher['rows']
            if len(self.pseudo_views) != len(infos['src']):
                raise ValueError('Geometry-teacher rows must align with the training pair list')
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
        self.compute_superpoints = bool(config.get('compute_superpoints', False) or
            config.get('superpoint_matching', False) or config.get('w_superpoint_consistency', 0) > 0)
        if self.compute_superpoints:
            from datasets.superpoints import SuperpointCache
            self.superpoint_cache = SuperpointCache(config)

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

    def _superpoints(self, relative, points):
        if not self.compute_superpoints:
            return np.full(len(points), -1, dtype=np.int64)
        path = (Path(self.base_dir) / relative).with_suffix(self.pointcloud_suffix)
        stat = path.stat()
        return self.superpoint_cache.labels((str(path), stat.st_mtime_ns, stat.st_size), points)

    def __getitem__(self, item):
        seed = self.config.get('augmentation_seed')
        if seed is None or not self.data_augmentation:
            return self._get_item(item)
        state = np.random.get_state()
        np.random.seed(int(np.random.SeedSequence([int(seed), item]).generate_state(1)[0]))
        try:
            return self._get_item(item)
        finally:
            np.random.set_state(state)

    def _get_item(self, item):
        # get transformation
        rot = np.eye(3, dtype=np.float32) if self.unsupervised else np.array(self.infos['rot'][item], dtype=np.float32, copy=True)
        trans = np.zeros((3, 1), dtype=np.float32) if self.unsupervised else np.array(self.infos['trans'][item], dtype=np.float32, copy=True).reshape(3, 1)

        # get pointcloud
        src_path = os.path.join(self.base_dir, self.infos['src'][item])
        tgt_path = os.path.join(self.base_dir, self.infos['tgt'][item])
        self_view = bool(self.data_augmentation and self.self_view_probability and
                         np.random.random() < self.self_view_probability)
        pseudo_view = self.pseudo_views[item] if self.pseudo_views is not None else None
        if pseudo_view is not None:
            if (pseudo_view['src'], pseudo_view['tgt']) != (self.infos['src'][item], self.infos['tgt'][item]):
                raise ValueError('Geometry-teacher filenames do not match the training pair')
            self_view = False
        src_pcd = self._load_cloud(self.infos['src'][item])
        tgt_pcd = src_pcd.copy() if self_view else self._load_cloud(self.infos['tgt'][item])
        if not len(src_pcd) or not len(tgt_pcd):
            raise ValueError(f'empty point cloud in pair {item}: {src_path}, {tgt_path}')
        if pseudo_view is not None:
            pairs = np.asarray(pseudo_view['pairs'])
            counts = (len(src_pcd), len(tgt_pcd))
            if (tuple(pseudo_view['point_counts']) != counts or pairs.ndim != 2 or pairs.shape[1] != 2
                    or not np.issubdtype(pairs.dtype, np.integer) or len(pairs) < 2
                    or (pairs < 0).any() or (pairs[:, 0] >= counts[0]).any()
                    or (pairs[:, 1] >= counts[1]).any()):
                raise ValueError('Geometry-teacher point order/counts or pair indices are incompatible')
        src_spt_ids = self._superpoints(self.infos['src'][item], src_pcd)
        tgt_spt_ids = src_spt_ids.copy() if self_view else self._superpoints(self.infos['tgt'][item], tgt_pcd)
        teacher_pose = None
        if self.frozen_pose_teacher and self.data_augmentation:
            if pseudo_view is not None and pseudo_view.get('pose') is not None:
                teacher_pose = np.asarray(pseudo_view['pose'], dtype=np.float64).copy()
                if teacher_pose.shape != (4, 4) or not np.isfinite(teacher_pose).all():
                    raise ValueError('Geometry-teacher pose must be a finite 4x4 transform')
            elif self_view:
                teacher_pose = np.eye(4)

        # if we get too many points, we do some downsampling
        if self.max_points and src_pcd.shape[0] > self.max_points:
            idx = np.random.permutation(src_pcd.shape[0])[:self.max_points]
            src_pcd = src_pcd[idx]
            src_spt_ids = src_spt_ids[idx]
            if self_view:
                tgt_pcd = tgt_pcd[idx]
                tgt_spt_ids = tgt_spt_ids[idx]
        if not self_view and self.max_points and tgt_pcd.shape[0] > self.max_points:
            idx = np.random.permutation(tgt_pcd.shape[0])[:self.max_points]
            tgt_pcd = tgt_pcd[idx]
            tgt_spt_ids = tgt_spt_ids[idx]

        generated_pairs = None
        generated_visibility = None
        if self_view and self.config.get('self_view_crop', False):
            from datasets.generated_views import partial_views
            src_pcd, tgt_pcd, generated_pairs, src_ids, tgt_ids = partial_views(src_pcd,
                self.config.get('self_view_crop_min', .45), self.config.get('self_view_crop_max', .8),
                overlap_range=self.config.get('self_view_overlap_range'), return_indices=True)
            src_spt_ids, tgt_spt_ids = src_spt_ids[src_ids], tgt_spt_ids[tgt_ids]

        if self_view and self.self_view_keep_probability < 1:
            from datasets.generated_views import thin_views
            from scipy.spatial import cKDTree
            src_pcd, tgt_pcd, generated_pairs, src_ids, tgt_ids = thin_views(
                src_pcd, tgt_pcd, generated_pairs, self.self_view_keep_probability)
            src_spt_ids, tgt_spt_ids = src_spt_ids[src_ids], tgt_spt_ids[tgt_ids]
            src_visible = cKDTree(tgt_pcd).query(src_pcd)[0] <= self.overlap_radius
            tgt_visible = cKDTree(src_pcd).query(tgt_pcd)[0] <= self.overlap_radius
            generated_visibility = np.concatenate((src_visible, tgt_visible)).astype(np.float32)

        # add gaussian noise
        if self.data_augmentation:
            # rotate the point cloud
            euler_ab = np.random.rand(3) * np.pi * 2 / self.rot_factor  # anglez, angley, anglex
            rot_ab = Rotation.from_euler('zyx', euler_ab).as_matrix()
            if np.random.rand(1)[0] > 0.5:
                src_pcd = np.matmul(rot_ab, src_pcd.T).T
                rot = np.matmul(rot, rot_ab.T)
                if teacher_pose is not None:  # T' = T @ inv([R_ab | 0])
                    teacher_pose[:3, :3] = teacher_pose[:3, :3] @ rot_ab.T
            else:
                tgt_pcd = np.matmul(rot_ab, tgt_pcd.T).T
                rot = np.matmul(rot_ab, rot)
                trans = np.matmul(rot_ab, trans)
                if teacher_pose is not None:  # T' = [R_ab | 0] @ T
                    teacher_pose[:3] = rot_ab @ teacher_pose[:3]

            noise = self.self_view_noise if self_view else self.augment_noise
            src_pcd += (np.random.rand(src_pcd.shape[0], 3) - 0.5) * noise
            tgt_pcd += (np.random.rand(tgt_pcd.shape[0], 3) - 0.5) * noise
            if self_view:
                distance = self.config.get('self_view_translation', .5)
                offset = np.random.uniform(-distance, distance, size=(1, 3))
                tgt_pcd += offset
                if teacher_pose is not None:
                    teacher_pose[:3, 3] += offset[0]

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
        src_pcd = torch.from_numpy(src_pcd).float()
        tgt_pcd = torch.from_numpy(tgt_pcd).float()
        src_spt_ids, tgt_spt_ids = torch.from_numpy(src_spt_ids), torch.from_numpy(tgt_spt_ids)

        result = (src_pcd, tgt_pcd, src_feats, tgt_feats, rot, trans, correspondences, src_pcd, tgt_pcd,
                  src_spt_ids, tgt_spt_ids, torch.ones(1))
        if self.self_view_probability or self.pseudo_views is not None:
            metadata = {'self_view': self_view}
            if generated_pairs is not None:
                metadata['self_view_pairs'] = torch.from_numpy(generated_pairs)
            if generated_visibility is not None:
                metadata['self_view_visibility'] = torch.from_numpy(generated_visibility)
            if pseudo_view is not None:
                metadata['pseudo_view'] = True
                metadata['pseudo_view_pairs'] = torch.as_tensor(pseudo_view['pairs']).long()
            if teacher_pose is not None:
                metadata['teacher_pose'] = torch.as_tensor(teacher_pose, dtype=torch.float32)
            return (*result, metadata)
        return result
