"""Normal-based graph segmentation using Python and NumPy.

Implements the Felzenszwalb/ScanNet graph algorithm, including
convexity weighting and the second pass that merges small connected segments.
"""

import numpy as np
import torch

from lib.pointcloud import _points, as_numpy
from .utils import compute_vn_kernel


def _indices(value, columns, n_vertices, name):
    value = as_numpy(value)
    if value.ndim != 2 or value.shape[1] != columns or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f'{name} must be an integer array of shape (N, {columns})')
    if np.any(value < 0) or np.any(value >= n_vertices):
        raise ValueError(f'{name} contains an out-of-bounds vertex index')
    return value.astype(np.int64)


def segment_point(vertices, normals, edges, kThresh=0.01, segMinVerts=20):
    """Return compact CPU int64 segment labels for a point/normal graph.

    Small components merge only across supplied edges; disconnected or isolated
    components may remain smaller than segMinVerts.
    """
    vertices, normals = _points(vertices, 'vertices'), _points(normals, 'normals')
    if vertices.shape != normals.shape:
        raise ValueError('normals must have the same shape as vertices')
    edges = _indices(edges, 2, len(vertices), 'edges')
    if not np.isfinite(kThresh) or kThresh < 0:
        raise ValueError('kThresh must be nonnegative and finite')
    if not isinstance(segMinVerts, (int, np.integer)) or segMinVerts < 0:
        raise ValueError('segMinVerts must be a nonnegative integer')
    n = len(vertices)
    parents, ranks, sizes = list(range(n)), [0] * n, [1] * n
    threshold = [float(kThresh)] * n

    def find(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def join(a, b):
        if ranks[a] > ranks[b]:
            a, b = b, a
        parents[a] = b
        sizes[b] += sizes[a]
        if ranks[a] == ranks[b]:
            ranks[b] += 1
        return b

    source, target = edges.T
    delta = vertices[target] - vertices[source]
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    direction = np.divide(delta, length, out=np.zeros_like(delta), where=length > 0)
    weights = 1 - np.einsum('ij,ij->i', normals[source], normals[target])
    convex = np.einsum('ij,ij->i', normals[target], direction) > 0
    weights[convex] **= 2
    order = np.argsort(weights, kind='stable')
    sorted_edges, sorted_weights = edges[order].tolist(), weights[order].tolist()
    for (source, target), weight in zip(sorted_edges, sorted_weights):
        a, b = find(source), find(target)
        if a != b and weight <= threshold[a] and weight <= threshold[b]:
            root = join(a, b)
            threshold[root] = weight + kThresh / sizes[root]
    for source, target in sorted_edges:
        a, b = find(source), find(target)
        if a != b and (sizes[a] < segMinVerts or sizes[b] < segMinVerts):
            join(a, b)
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    return torch.from_numpy(np.unique(roots, return_inverse=True)[1]).long()


def segment_mesh(vertices, faces, kThresh=0.01, segMinVerts=20):
    """Segment a triangle mesh with the same graph weights as segment_point."""
    vertices = _points(vertices, 'vertices')
    faces = _indices(faces, 3, len(vertices), 'faces')
    normals = compute_vn_kernel(vertices, faces)
    edges = np.stack((faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [2, 1]]), axis=1).reshape(-1, 2)
    return segment_point(vertices, normals, edges, kThresh, segMinVerts)
