from functools import partial

import numpy as np
import torch

from lib.utils import load_obj


PAIR_KEYS = ('rot', 'trans', 'correspondences', 'src_pcd_raw', 'tgt_pcd_raw', 'sample',
             'self_view', 'self_view_pairs', 'self_view_visibility',
             'pseudo_view', 'pseudo_view_pairs', 'teacher_pose')


def _pair_sample(data, config):
    """Split one dataset sample into its two clouds and its per-pair fields."""
    view_metadata = data[12] if len(data) == 13 else None
    if view_metadata is not None:
        if config.get('training_regime', 'unsupervised') != 'unsupervised':
            raise ValueError('Synthetic view metadata requires unsupervised training')
        data = data[:12]
    if len(data) == 12:
        (src_pcd, tgt_pcd, src_feats, tgt_feats, rot, trans, matching_inds,
         src_pcd_raw, tgt_pcd_raw, src_spt_ids, tgt_spt_ids, sample) = data
    elif len(data) == 10:
        (src_pcd, tgt_pcd, src_feats, tgt_feats, rot, trans, matching_inds,
         src_pcd_raw, tgt_pcd_raw, sample) = data
        src_spt_ids = np.empty((len(src_pcd), 0), dtype=np.float32)
        tgt_spt_ids = np.empty((len(tgt_pcd), 0), dtype=np.float32)
    else:
        raise ValueError('expected a 10-field dataset sample or a 12-field sample with superpoints')
    if not len(src_pcd) or not len(tgt_pcd):
        raise ValueError('both point clouds in a registration pair must be nonempty')
    if (view_metadata and view_metadata.get('self_view') and
            'self_view_pairs' not in view_metadata and len(src_pcd) != len(tgt_pcd)):
        raise ValueError('Self-generated views must preserve point identity and length')
    fields = dict(rot=torch.as_tensor(rot, dtype=torch.float32),
                  trans=torch.as_tensor(trans, dtype=torch.float32).reshape(3, 1),
                  correspondences=torch.as_tensor(matching_inds, dtype=torch.long).reshape(-1, 2),
                  src_pcd_raw=torch.as_tensor(src_pcd_raw, dtype=torch.float32),
                  tgt_pcd_raw=torch.as_tensor(tgt_pcd_raw, dtype=torch.float32),
                  sample=torch.as_tensor(sample))
    if view_metadata is not None:
        fields['self_view'] = torch.tensor(bool(view_metadata['self_view']))
        if 'self_view_pairs' in view_metadata:
            fields['self_view_pairs'] = torch.as_tensor(view_metadata['self_view_pairs']).long()
        if 'self_view_visibility' in view_metadata:
            fields['self_view_visibility'] = torch.as_tensor(view_metadata['self_view_visibility']).float()
        if 'pseudo_view_pairs' in view_metadata:
            fields['pseudo_view'] = torch.tensor(bool(view_metadata['pseudo_view']))
            fields['pseudo_view_pairs'] = torch.as_tensor(view_metadata['pseudo_view_pairs']).long()
        if 'teacher_pose' in view_metadata:
            fields['teacher_pose'] = torch.as_tensor(view_metadata['teacher_pose']).float()
    if config.get('training_regime', 'unsupervised') == 'unsupervised':
        for key in ('rot', 'trans', 'correspondences'):
            fields.pop(key)
    return (src_pcd, tgt_pcd), (src_feats, tgt_feats), (src_spt_ids, tgt_spt_ids), fields


def collate_fn_descriptor(list_data, config):
    """Collate registration pairs for the sparse encoder.

    Clouds are stacked as source_0, target_0, source_1, target_1, ...; the
    encoder processes all pairs of a batch together. A single-pair batch keeps
    its per-pair fields at the top level. A multi-pair batch stores them, in
    pair order, under 'pair_metadata' (see pair_metadata()).
    """
    if not list_data:
        raise ValueError('cannot collate an empty batch')
    if len(list_data) > 1 and config.get('training_regime', 'unsupervised') != 'unsupervised':
        raise ValueError('multi-pair batches require unsupervised training')
    points, features, lengths, spts, pairs = [], [], [], [], []
    for data in list_data:
        clouds, feats, labels, fields = _pair_sample(data, config)
        points.extend(clouds)
        features.extend(feats)
        lengths.extend(len(cloud) for cloud in clouds)
        spts.extend(labels)
        pairs.append(fields)
    from datasets.sparse_collate import collate_sparse_pair
    inputs = collate_sparse_pair(torch.from_numpy(np.concatenate(points, axis=0)),
                                 torch.from_numpy(np.concatenate(features, axis=0)),
                                 torch.from_numpy(np.array(lengths)).int(), config.input_voxel_size)
    inputs['spts'] = [torch.from_numpy(np.concatenate(spts, axis=0))]
    if len(pairs) == 1:
        inputs.update(pairs[0])
    else:
        inputs['pair_metadata'] = pairs
    return inputs


def num_pairs(inputs):
    lengths = inputs['stack_lengths'][0]
    if len(lengths) < 2 or len(lengths) % 2:
        raise ValueError('a batch must stack source/target clouds in pairs')
    return len(lengths) // 2


def pair_metadata(inputs):
    """Per-pair fields of a collated batch, in pair order."""
    if 'pair_metadata' in inputs:
        return inputs['pair_metadata']
    return [{key: value for key, value in inputs.items() if key in PAIR_KEYS}]


def get_datasets(config):
    if (config.dataset == 'indoor'):
        from datasets.indoor import IndoorDataset
        info_train = load_obj(config.train_info)
        info_val = load_obj(config.val_info)
        info_benchmark = load_obj(f'configs/indoor/{config.benchmark}.pkl')

        train_set = IndoorDataset(info_train, config, data_augmentation=True)
        val_set = IndoorDataset(info_val, config, data_augmentation=False)
        benchmark_set = IndoorDataset(info_benchmark, config, data_augmentation=False)
    else:
        raise ValueError('Supported dataset: indoor (3DMatch/3DLoMatch)')

    return train_set, val_set, benchmark_set


def get_dataloader(dataset, batch_size=1, num_workers=4, shuffle=True):
    if batch_size < 1:
        raise ValueError('batch_size must be a positive number of registration pairs')
    if not len(dataset):
        raise ValueError('cannot build a registration data loader from an empty dataset')
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(dataset.config.get('gpu_mode', False) and torch.cuda.is_available()),
        persistent_workers=num_workers > 0,
        collate_fn=partial(collate_fn_descriptor, config=dataset.config),
        drop_last=False
    )
