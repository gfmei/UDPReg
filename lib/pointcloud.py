"""Point-cloud preprocessing without project-specific compiled extensions.

Voxel coordinates follow OCFNet's floor/unique convention. KPConv needs voxel
barycenters and nearest-first batch-local neighbors padded with the total
support count, which is its shadow-point index.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree


def as_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _points(value, name='points'):
    value = np.asarray(as_numpy(value), dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a finite array of shape (N, 3)')
    return value


def _lengths(value, count):
    value = as_numpy(value)
    if (value.ndim != 1 or not np.issubdtype(value.dtype, np.integer)
            or np.any(value < 0) or value.sum() != count):
        raise ValueError('batch lengths must be nonnegative integers summing to the point count')
    return value.astype(np.int64)


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')


def _voxel_maps(coords):
    coords = as_numpy(coords)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError('voxel coordinates must be a finite (N, 3) array')
    cells = np.floor(coords).astype(np.int64)
    if not len(cells):
        empty = np.empty(0, dtype=np.int64)
        return cells, empty, empty, empty
    grid = cells - cells.min(axis=0)
    shape = [int(value) + 1 for value in grid.max(axis=0)]
    if shape[0] * shape[1] * shape[2] <= np.iinfo(np.int64).max:
        keys = (grid[:, 0] * shape[1] + grid[:, 1]) * shape[2] + grid[:, 2]
        _, first, inverse, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    else:
        _, first, inverse, counts = np.unique(grid, axis=0, return_index=True, return_inverse=True, return_counts=True)
    return cells[first], first, inverse, counts


def sparse_quantize(coords, return_index=False, return_inverse=False):
    """OCFNet-style floor/unique voxel mapping, with representative and inverse indices.

    Coordinates are already divided by voxel size, as in OCFNet's
    lib/spconv_utils.py. Integer sort keys accelerate the equivalent NumPy
    unique(axis=0) operation while preserving its lexicographic voxel order.
    """
    cells, first, inverse, _ = _voxel_maps(coords)
    result = [cells]
    if return_index:
        result.append(first)
    if return_inverse:
        result.append(inverse)
    return tuple(result) if len(result) > 1 else cells


def voxel_downsample(points, voxel_size, method='barycenter', return_maps=False):
    """Aggregate all occupied voxels, optionally keeping OCFNet representative points."""
    points = _points(points)
    _positive(voxel_size, 'voxel_size')
    if method not in ('barycenter', 'representative'):
        raise ValueError('voxel method must be barycenter or representative')
    cells, first, inverse, counts = _voxel_maps(points.astype(np.float64) / voxel_size)
    if method == 'representative' or not len(points):
        reduced = points[first].copy()
    else:
        reduced = np.column_stack([np.bincount(inverse, weights=points[:, axis], minlength=len(counts)) / counts
                                    for axis in range(3)]).astype(np.float32)
    return (reduced, cells, first, inverse) if return_maps else reduced


def batch_grid_subsampling(points, batches_len, features=None, labels=None,
                           sampleDl=0.1, max_p=0, verbose=0, random_grid_orient=True):
    """Average points/features and majority-vote labels independently per voxel.

    Returns CPU tensors in the former KPConv wrapper's order. Voxels are sorted
    lexicographically; label ties choose the smallest label. ``max_p`` caps each
    cloud after aggregation. The legacy verbosity/orientation arguments are kept
    for callers; the original wrapper did not rotate the grid either.
    """
    points = _points(points)
    lengths = _lengths(batches_len, len(points))
    _positive(sampleDl, 'sampleDl')
    if not isinstance(max_p, (int, np.integer)) or max_p < 0:
        raise ValueError('max_p must be a nonnegative integer')
    if features is not None:
        features = np.asarray(as_numpy(features), dtype=np.float32)
        if features.ndim != 2 or len(features) != len(points):
            raise ValueError('features must have shape (N, C)')
    labels_1d = False
    if labels is not None:
        labels = as_numpy(labels)
        if labels.ndim not in (1, 2) or len(labels) != len(points):
            raise ValueError('labels must have shape (N,) or (N, C)')
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('labels must be integers')
        labels_1d = labels.ndim == 1
        if labels_1d:
            labels = labels[:, None]

    out_points, out_lengths, out_features, out_labels = [], [], [], []
    start = 0
    for size in lengths:
        stop = start + size
        cloud = points[start:stop]
        if features is None and labels is None:
            reduced = voxel_downsample(cloud, sampleDl)
            if max_p:
                reduced = reduced[:max_p]
            out_points.append(reduced)
            out_lengths.append(len(reduced))
            start = stop
            continue
        voxels = np.floor(cloud.astype(np.float64) / sampleDl).astype(np.int64)
        _, inverse, counts = np.unique(voxels, axis=0, return_inverse=True, return_counts=True)
        n_voxels = len(counts)
        keep = min(max_p, n_voxels) if max_p else n_voxels

        def average(values):
            sums = np.zeros((n_voxels, values.shape[1]), dtype=np.float64)
            np.add.at(sums, inverse, values)
            return (sums / counts[:, None]).astype(np.float32)[:keep]

        out_points.append(average(cloud))
        out_lengths.append(keep)
        if features is not None:
            out_features.append(average(features[start:stop]))
        if labels is not None:
            majority = np.empty((n_voxels, labels.shape[1]), dtype=labels.dtype)
            for col in range(labels.shape[1]):
                pairs, votes = np.unique(np.column_stack((inverse, labels[start:stop, col])),
                                         axis=0, return_counts=True)
                order = np.lexsort((pairs[:, 1], -votes, pairs[:, 0]))
                groups, first = np.unique(pairs[order, 0], return_index=True)
                majority[groups, col] = pairs[order[first], 1]
            out_labels.append(majority[:keep])
        start = stop

    def concatenate(arrays, columns, dtype):
        return np.concatenate(arrays) if arrays else np.empty((0, columns), dtype=dtype)

    result = [torch.from_numpy(concatenate(out_points, 3, np.float32)),
              torch.tensor(out_lengths, dtype=torch.int32)]
    if features is not None:
        result.append(torch.from_numpy(concatenate(out_features, features.shape[1], np.float32)))
    if labels is not None:
        reduced = concatenate(out_labels, labels.shape[1], labels.dtype)
        result.append(torch.from_numpy(reduced[:, 0] if labels_1d else reduced))
    return tuple(result)


def batch_radius_neighbors(queries, supports, q_batches, s_batches, radius, max_neighbors=0):
    """Nearest-first global support indices, without crossing cloud boundaries.

    A positive limit uses bounded KD-tree queries, avoiding a dense distance
    matrix or materialising every neighbor before truncation. Even an entirely
    empty neighborhood has one shadow column for KPConv's pooling operations.
    """
    queries, supports = _points(queries, 'queries'), _points(supports, 'supports')
    q_lengths, s_lengths = _lengths(q_batches, len(queries)), _lengths(s_batches, len(supports))
    if len(q_lengths) != len(s_lengths):
        raise ValueError('queries and supports must have the same number of batches')
    _positive(radius, 'radius')
    if not isinstance(max_neighbors, (int, np.integer)) or max_neighbors < 0:
        raise ValueError('max_neighbors must be a nonnegative integer')
    rows = []
    q_start = s_start = 0
    shadow = len(supports)
    for nq, ns in zip(q_lengths, s_lengths):
        query, support = queries[q_start:q_start + nq], supports[s_start:s_start + ns]
        if not ns:
            rows.extend([np.empty(0, dtype=np.int64)] * nq)
        elif max_neighbors:
            k = min(max_neighbors, int(ns))
            distances, indices = cKDTree(support).query(query, k=k, distance_upper_bound=radius)
            distances, indices = distances.reshape(nq, k), indices.reshape(nq, k)
            rows.extend(idx[dist < radius].astype(np.int64) + s_start
                        for idx, dist in zip(indices, distances))
        else:
            neighbors = cKDTree(support).query_ball_point(query, radius)
            for point, indices in zip(query, neighbors):
                indices = np.asarray(indices, dtype=np.int64)
                distances = np.sum((support[indices].astype(np.float64) - point) ** 2, axis=1)
                order = np.lexsort((indices, distances))
                rows.append(indices[order[distances[order] < radius ** 2]] + s_start)
        q_start += nq
        s_start += ns
    width = max(1, max((len(row) for row in rows), default=0))
    output = np.full((len(queries), width), shadow, dtype=np.int64)
    for i, row in enumerate(rows):
        output[i, :len(row)] = row
    return torch.from_numpy(output)


def radius_graph(points, radius, max_num_neighbors=32):
    """Directed source/target edges for each point, excluding self loops."""
    points = _points(points)
    if max_num_neighbors < 1:
        raise ValueError('max_num_neighbors must be positive')
    neighbors = batch_radius_neighbors(points, points, [len(points)], [len(points)], radius,
                                       max_neighbors=max_num_neighbors + 1).numpy()
    edges = []
    for target, sources in enumerate(neighbors):
        sources = sources[(sources < len(points)) & (sources != target)][:max_num_neighbors]
        edges.extend((int(source), target) for source in sources)
    return torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()


def point_correspondences(source, target, transform, radius, max_neighbors=None):
    """Find radius correspondences after transforming source; leave inputs intact."""
    source, target = _points(source), _points(target)
    transform = as_numpy(transform)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('transform must be a finite (4, 4) matrix')
    source = source.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
    _positive(radius, 'radius')
    if max_neighbors is not None and (not isinstance(max_neighbors, (int, np.integer)) or max_neighbors < 0):
        raise ValueError('max_neighbors must be a nonnegative integer or None')
    neighbors = cKDTree(target).query_ball_point(source, radius)
    pairs = []
    for i, indices in enumerate(neighbors):
        indices = np.asarray(indices, dtype=np.int64)
        distances = np.sum((target[indices] - source[i]) ** 2, axis=1)
        indices = indices[np.lexsort((indices, distances))]
        if max_neighbors is not None:
            indices = indices[:max_neighbors]
        pairs.extend((i, int(j)) for j in indices)
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def estimate_normals(points, radius=0.05, k=33):
    """Estimate normals from local covariance eigenvectors using a CPU KD-tree."""
    points = _points(points)
    _positive(radius, 'radius')
    if k < 3:
        raise ValueError('k must be at least 3')
    normals = np.zeros_like(points)
    normals[:, 2] = 1
    if not len(points):
        return normals
    tree = cKDTree(points)
    k = min(k, len(points))
    for start in range(0, len(points), 4096):
        cloud = points[start:start + 4096]
        distances, indices = tree.query(cloud, k=k, distance_upper_bound=radius)
        distances, indices = distances.reshape(len(cloud), k), indices.reshape(len(cloud), k)
        valid = np.isfinite(distances)
        neighbors = points[np.minimum(indices, len(points) - 1)].astype(np.float64)
        count = valid.sum(axis=1)
        mean = (neighbors * valid[..., None]).sum(axis=1) / count.clip(min=1)[:, None]
        centered = (neighbors - mean[:, None]) * valid[..., None]
        covariance = np.einsum('nki,nkj->nij', centered, centered)
        values, vectors = np.linalg.eigh(covariance)
        good = (count >= 3) & (values[:, 1] > 1e-12)
        normals[start:start + len(cloud)][good] = vectors[good, :, 0]
    return normals
