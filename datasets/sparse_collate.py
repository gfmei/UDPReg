"""OCFNet-style integer voxel inputs, with a map back to every input point."""

import numpy as np
import torch

from lib.pointcloud import sparse_quantize


def collate_sparse_pair(points, features, lengths, voxel_size):
    if voxel_size <= 0:
        raise ValueError('spconv requires a positive input_voxel_size')
    coords, pooled, inverse, offsets = [], [], [], []
    start = total = 0
    for batch_id, length in enumerate(lengths.tolist()):
        cloud = points[start:start + length].numpy()
        values = features[start:start + length].numpy()
        grid, _, mapping = sparse_quantize(cloud / voxel_size, return_index=True, return_inverse=True)
        # Shifting by a multiple of the total encoder stride preserves the grid
        # phase at every level, including when the clouds have negative coords.
        offset = (grid.min(0) // 8) * 8
        positive = grid - offset
        if positive.max() >= np.iinfo(np.int32).max - 16:
            raise ValueError('point-cloud extent exceeds spconv int32 coordinates')
        counts = np.bincount(mapping, minlength=len(grid))
        mean = np.stack([np.bincount(mapping, weights=values[:, i], minlength=len(grid)) / counts
                         for i in range(values.shape[1])], axis=-1).astype(np.float32)
        coords.append(np.column_stack((np.full(len(grid), batch_id), positive)).astype(np.int32))
        pooled.append(mean)
        inverse.append(mapping + total)
        offsets.append(offset)
        start += length
        total += len(grid)
    indices = np.concatenate(coords)
    spatial_shape = ((indices[:, 1:].max(0) // 8 + 1) * 8 + 1).astype(np.int64)
    return dict(points=[points.float()], stack_lengths=[lengths], features=features.float(),
                voxel_coords=torch.from_numpy(indices), voxel_features=torch.from_numpy(np.concatenate(pooled)),
                voxel_inverse=torch.from_numpy(np.concatenate(inverse)).long(),
                voxel_offsets=torch.from_numpy(np.stack(offsets)).float(),
                spatial_shape=torch.from_numpy(spatial_shape))
