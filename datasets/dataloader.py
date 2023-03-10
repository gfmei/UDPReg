from functools import partial

import numpy as np
import torch

from lib.pointcloud import batch_grid_subsampling, batch_radius_neighbors
from lib.timer import Timer
from lib.utils import load_obj


def batch_grid_subsampling_kpconv(points, batches_len, features=None, labels=None, sampleDl=0.1, max_p=0, verbose=0,
                                  random_grid_orient=True):
    """Voxel barycenters, averaged features and majority labels without C++ builds."""
    return batch_grid_subsampling(points, batches_len, features, labels, sampleDl,
                                  max_p, verbose, random_grid_orient)


def batch_neighbors_kpconv(queries, supports, q_batches, s_batches, radius, max_neighbors):
    """
    Computes neighbors for a batch of queries and supports, apply radius search
    :param queries: (N1, 3) the query points
    :param supports: (N2, 3) the support points
    :param q_batches: (B) the list of lengths of batch elements in queries
    :param s_batches: (B)the list of lengths of batch elements in supports
    :param radius: float32
    :return: neighbors indices
    """

    return batch_radius_neighbors(queries, supports, q_batches, s_batches, radius, max_neighbors)


def collate_fn_descriptor(list_data, config, neighborhood_limits):
    batched_points_list = []
    batched_features_list = []
    batched_lengths_list = []
    batched_spt_list = []
    batched_sptlen_list = []
    if len(list_data) != 1:
        raise ValueError('UDPReg processes one registration pair per batch; use batch_size=1')

    for data in list_data:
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
        batched_points_list.append(src_pcd)
        batched_points_list.append(tgt_pcd)
        batched_features_list.append(src_feats)
        batched_features_list.append(tgt_feats)
        batched_lengths_list.append(len(src_pcd))
        batched_lengths_list.append(len(tgt_pcd))
        batched_spt_list.append(src_spt_ids)
        batched_spt_list.append(tgt_spt_ids)
        # batched_sptlen_list.append(len(src_spt_ids))
        # batched_sptlen_list.append(len(tgt_spt_ids))

    batched_features = torch.from_numpy(np.concatenate(batched_features_list, axis=0))
    batched_points = torch.from_numpy(np.concatenate(batched_points_list, axis=0))
    batched_lengths = torch.from_numpy(np.array(batched_lengths_list)).int()
    batched_spts = torch.from_numpy(np.concatenate(batched_spt_list, axis=0))
    if config.get('backbone', 'kpconv') == 'spconv':
        from datasets.sparse_collate import collate_sparse_pair
        inputs = collate_sparse_pair(batched_points, batched_features, batched_lengths, config.input_voxel_size)
        inputs.update(rot=torch.as_tensor(rot, dtype=torch.float32),
                      trans=torch.as_tensor(trans, dtype=torch.float32).reshape(3, 1),
                      correspondences=torch.as_tensor(matching_inds, dtype=torch.long).reshape(-1, 2),
                      src_pcd_raw=torch.as_tensor(src_pcd_raw, dtype=torch.float32),
                      tgt_pcd_raw=torch.as_tensor(tgt_pcd_raw, dtype=torch.float32),
                      spts=[batched_spts], sample=torch.as_tensor(sample))
        if view_metadata is not None:
            inputs['self_view'] = torch.tensor(bool(view_metadata['self_view']))
            if 'self_view_pairs' in view_metadata:
                inputs['self_view_pairs'] = torch.as_tensor(view_metadata['self_view_pairs']).long()
        if config.get('training_regime', 'unsupervised') == 'unsupervised':
            for key in ('rot', 'trans', 'correspondences'):
                inputs.pop(key, None)
        return inputs
    # batched_spt_lengths = torch.from_numpy(np.array(batched_sptlen_list)).int()

    # Starting radius of convolutions
    r_normal = config.first_subsampling_dl * config.conv_radius

    # Starting layer
    layer_blocks = []
    layer = 0

    # Lists of inputs
    input_points = []
    input_neighbors = []
    input_pools = []
    input_upsamples = []
    input_batches_len = []

    for block_i, block in enumerate(config.architecture):

        # Stop when meeting a global pooling or upsampling
        if 'global' in block or 'upsample' in block:
            break

        # Get all blocks of the layer
        if not ('pool' in block or 'strided' in block):
            layer_blocks += [block]
            if block_i < len(config.architecture) - 1 and not ('upsample' in config.architecture[block_i + 1]):
                continue

        # Convolution neighbors indices
        # *****************************

        if layer_blocks:
            # Convolutions are done in this layer, compute the neighbors with the good radius
            if np.any(['deformable' in blck for blck in layer_blocks[:-1]]):
                r = r_normal * config.deform_radius / config.conv_radius
            else:
                r = r_normal
            conv_i = batch_neighbors_kpconv(batched_points, batched_points, batched_lengths, batched_lengths, r,
                                            neighborhood_limits[layer])

        else:
            # This layer only perform pooling, no neighbors required
            conv_i = torch.zeros((0, 1), dtype=torch.int64)

        # Pooling neighbors indices
        # *************************

        # If end of layer is a pooling operation
        if 'pool' in block or 'strided' in block:

            # New subsampling length
            dl = 2 * r_normal / config.conv_radius

            # Subsampled points
            pool_p, pool_b = batch_grid_subsampling_kpconv(batched_points, batched_lengths, sampleDl=dl)

            # Radius of pooled neighbors
            if 'deformable' in block:
                r = r_normal * config.deform_radius / config.conv_radius
            else:
                r = r_normal

            # Subsample indices
            pool_i = batch_neighbors_kpconv(pool_p, batched_points, pool_b, batched_lengths, r,
                                            neighborhood_limits[layer])

            # Upsample indices (with the radius of the next layer to keep wanted density)
            up_i = batch_neighbors_kpconv(batched_points, pool_p, batched_lengths, pool_b, 2 * r,
                                          neighborhood_limits[layer])

        else:
            # No pooling in the end of this layer, no pooling indices required
            pool_i = torch.zeros((0, 1), dtype=torch.int64)
            pool_p = torch.zeros((0, 3), dtype=torch.float32)
            pool_b = torch.zeros((0,), dtype=torch.int64)
            up_i = torch.zeros((0, 1), dtype=torch.int64)

        # Updating input lists
        input_points += [batched_points.float()]
        input_neighbors += [conv_i.long()]
        input_pools += [pool_i.long()]
        input_upsamples += [up_i.long()]
        input_batches_len += [batched_lengths]

        # New points for next layer
        batched_points = pool_p
        batched_lengths = pool_b

        # Update radius and reset blocks
        r_normal *= 2
        layer += 1
        layer_blocks = []

    ###############
    # Return inputs
    ###############
    dict_inputs = {
        'points': input_points,
        'neighbors': input_neighbors,
        'pools': input_pools,
        'upsamples': input_upsamples,
        'features': batched_features.float(),
        'stack_lengths': input_batches_len,
        'rot': torch.as_tensor(rot, dtype=torch.float32),
        'trans': torch.as_tensor(trans, dtype=torch.float32).reshape(3, 1),
        'correspondences': torch.as_tensor(matching_inds, dtype=torch.long).reshape(-1, 2),
        'src_pcd_raw': torch.as_tensor(src_pcd_raw, dtype=torch.float32),
        'tgt_pcd_raw': torch.as_tensor(tgt_pcd_raw, dtype=torch.float32),
        'spts': [batched_spts],
        'sample': torch.as_tensor(sample)
    }

    if config.get('attention_backend', 'serialized') == 'serialized':
        from models.serialization import serialize_points
        split = int(input_batches_len[-1][0])
        coarse = input_points[-1]
        grid_size = config.get('serialization_grid_size', config.first_subsampling_dl * 2 ** (config.num_layers - 1))
        orders = config.get('serialization_orders', ('z', 'z-trans', 'hilbert', 'hilbert-trans'))
        dict_inputs['serialization_order'] = [
            serialize_points(cloud.unsqueeze(0), grid_size, config.get('serialization_depth', 16), orders)[0][0]
            for cloud in (coarse[:split], coarse[split:])]

    if config.get('training_regime', 'unsupervised') == 'unsupervised':
        for key in ('rot', 'trans', 'correspondences'):
            dict_inputs.pop(key, None)
    if view_metadata is not None:
        dict_inputs['self_view'] = torch.tensor(bool(view_metadata['self_view']))
        if 'self_view_pairs' in view_metadata:
            dict_inputs['self_view_pairs'] = torch.as_tensor(view_metadata['self_view_pairs']).long()
    return dict_inputs


def calibrate_neighbors(dataset, config, collate_fn, keep_ratio=0.8, samples_threshold=2000):
    timer = Timer()
    last_display = timer.total_time

    # From config parameter, compute higher bound of neighbors number in a neighborhood
    hist_n = int(np.ceil(4 / 3 * np.pi * (config.deform_radius + 1) ** 3))
    neighb_hists = np.zeros((config.num_layers, hist_n), dtype=np.int32)

    # Get histogram of neighborhood sizes i in 1 epoch max.
    for i in range(len(dataset)):
        timer.tic()
        batched_input = collate_fn([dataset[i]], config, neighborhood_limits=[hist_n] * config.num_layers)

        # update histogram
        counts = [torch.sum(neighb_mat < neighb_mat.shape[0], dim=1).numpy() for neighb_mat in
                  batched_input['neighbors']]
        hists = [np.bincount(c, minlength=hist_n)[:hist_n] for c in counts]
        neighb_hists += np.vstack(hists)
        timer.toc()

        if timer.total_time - last_display > 0.1:
            last_display = timer.total_time
            print(f"Calib Neighbors {i:08d}: timings {timer.total_time:4.2f}s")

        if np.min(np.sum(neighb_hists, axis=1)) > samples_threshold:
            break

    cumsum = np.cumsum(neighb_hists.T, axis=0)
    percentiles = np.sum(cumsum < (keep_ratio * cumsum[hist_n - 1, :]), axis=0)

    neighborhood_limits = np.maximum(percentiles, 1)
    print('\n')

    return neighborhood_limits


def get_datasets(config):
    if (config.dataset == 'indoor'):
        from datasets.indoor import IndoorDataset
        info_train = load_obj(config.train_info)
        info_val = load_obj(config.val_info)
        info_benchmark = load_obj(f'configs/indoor/{config.benchmark}.pkl')

        train_set = IndoorDataset(info_train, config, data_augmentation=True)
        val_set = IndoorDataset(info_val, config, data_augmentation=False)
        benchmark_set = IndoorDataset(info_benchmark, config, data_augmentation=False)
    elif (config.dataset == 'kitti'):
        from datasets.kitti import KITTIDataset
        train_set = KITTIDataset(config, 'train', data_augmentation=True)
        val_set = KITTIDataset(config, 'val', data_augmentation=False)
        benchmark_set = KITTIDataset(config, 'test', data_augmentation=False)
    elif (config.dataset == 'modelnet'):
        from datasets.modelnet import get_train_datasets, get_test_datasets
        train_set, val_set = get_train_datasets(config)
        benchmark_set = get_test_datasets(config)
    else:
        raise NotImplementedError

    return train_set, val_set, benchmark_set


def get_dataloader(dataset, batch_size=1, num_workers=4, shuffle=True, neighborhood_limits=None):
    if batch_size != 1:
        raise ValueError('UDPReg requires batch_size=1 (one registration pair)')
    if not len(dataset):
        raise ValueError('cannot build a registration data loader from an empty dataset')
    if dataset.config.get('backbone', 'kpconv') == 'spconv':
        neighborhood_limits = []
    elif neighborhood_limits is None:
        neighborhood_limits = calibrate_neighbors(dataset, dataset.config, collate_fn=collate_fn_descriptor)
    print("neighborhood:", neighborhood_limits)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(dataset.config.get('gpu_mode', False) and torch.cuda.is_available()),
        persistent_workers=num_workers > 0,
        # https://discuss.pytorch.org/t/supplying-arguments-to-collate-fn/25754/4
        collate_fn=partial(collate_fn_descriptor, config=dataset.config, neighborhood_limits=neighborhood_limits),
        drop_last=False
    )
    return dataloader, neighborhood_limits


if __name__ == '__main__':
    import argparse
    from easydict import EasyDict as edict
    from lib.utils import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../configs/train/indoor.yaml', help='Path to the config file.')
    args = parser.parse_args()
    config = load_config(args.config)
    config['snapshot_dir'] = 'snapshot/%s' % config['exp_dir']
    config['tboard_dir'] = 'snapshot/%s/tensorboard' % config['exp_dir']
    config['save_dir'] = 'snapshot/%s/checkpoints' % config['exp_dir']
    config = edict(config)
    # info_train = load_obj(config.train_info)
    info_val = load_obj(config.val_info)
    val_set = IndoorDataset(info_val, config, data_augmentation=False)
    dataloader = torch.utils.data.DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4, drop_last=False)
    for data in dataloader:
        break
