"""Neighborhood-restricted GMM with multi-curve kNN and sparse COO responsibilities."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lib.serialized_knn import SerializedKNN


def scatter_logsumexp(values, index, size):
    maxima = values.new_full((size,), -float('inf'))
    maxima.scatter_reduce_(0, index, values, reduce='amax', include_self=True)
    sums = values.new_zeros(size).index_add_(0, index, (values - maxima[index]).exp())
    return maxima + sums.clamp(min=1e-30).log()


def sparse_sinkhorn(cost, rows, columns, p, q, epsilon=0.05, iterations=10):
    """Log-domain transport over supplied edges; no dense transport/kernel matrix."""
    if epsilon <= 0 or iterations < 1:
        raise ValueError('epsilon and iteration count must be positive')
    log_kernel = -cost.float() / epsilon
    p, q = p.reshape(-1).float(), q.reshape(-1).float()
    log_p, log_q = p.clamp(min=1e-30).log(), q.clamp(min=1e-30).log()
    u, v = torch.zeros_like(p), torch.zeros_like(q)
    for _ in range(iterations):
        u = log_p - scatter_logsumexp(log_kernel + v[columns], rows, p.numel())
        col_lse = scatter_logsumexp(log_kernel + u[rows], columns, q.numel())
        v = torch.where(torch.isfinite(col_lse), log_q - col_lse, torch.zeros_like(col_lse))
    return (log_kernel + u[rows] + v[columns]).exp()


def sparse_gmm_params(assignment, points):
    """Statistics of a block-diagonal (B*N, B*K) COO assignment tensor."""
    if not assignment.is_sparse:
        raise ValueError('expected a sparse COO assignment tensor')
    b, n, d = points.shape
    assignment = assignment.coalesce()
    if assignment.shape[0] != b * n or assignment.shape[1] % b:
        raise ValueError('assignment shape does not match the point batch')
    k = assignment.shape[1] // b
    row, column = assignment.indices()
    accumulation_dtype = torch.float64 if points.dtype == torch.float64 else torch.float32
    weights = assignment.values().to(accumulation_dtype)
    mass = weights.new_zeros(b * k).index_add_(0, column, weights)
    def contribution(values, cloud, query_rows, center_columns):
        return cloud.new_zeros(b * k, d).index_add_(0, center_columns, cloud[query_rows] * values[:, None])

    flat_points = points.to(accumulation_dtype).reshape(b * n, d)
    sums = flat_points.new_zeros(b * k, d)
    for start in range(0, weights.numel(), 65536):
        args = (weights[start:start + 65536], flat_points, row[start:start + 65536], column[start:start + 65536])
        if torch.is_grad_enabled() and (points.requires_grad or weights.requires_grad):
            sums = sums + checkpoint(contribution, *args, use_reentrant=False)
        else:
            sums = sums + contribution(*args)
    centers = sums / mass[:, None].clamp(min=1e-8)
    return mass.reshape(b, k) / n, centers.reshape(b, k, d)


def sparse_fogmm(xyz, pi, feat_list, w_xyz, w_list, dtype_list, n_clus=20, iters=30,
                 is_prob=False, knn_k=8, candidate_window=32, grid_size=0.05,
                 epsilon=0.05, sinkhorn_iters=10, return_assignments=False):
    """Fit using only k candidate centers per point, weighted by point priors.

    EM assignments and discrete neighbor selection run without autograd. The
    final weighted pooling remains differentiable in input features/point priors.
    Set k >= K and a large enough curve window for the unrestricted support.
    """
    from lib.clulib import farthest_point_sample, index_points

    b, n, _ = xyz.shape
    if not n or n_clus < 1 or iters < 1 or knn_k < 1:
        raise ValueError('clouds, cluster count, iterations and k must be positive')
    if not (len(feat_list) == len(w_list) == len(dtype_list)):
        raise ValueError('features, weights and distance types must have matching lengths')
    k = min(n_clus, n)
    ids = farthest_point_sample(xyz.detach(), k, is_center=True)
    centers = index_points(xyz, ids)
    feature_centers = [index_points(features, ids) for features in feat_list]
    prior = xyz.new_ones(b, n) if pi is None else torch.nan_to_num(pi.float(), nan=0., posinf=0., neginf=0.)
    prior = prior.clamp(min=1e-8)
    prior = prior / prior.sum(dim=-1, keepdim=True)
    lookup = SerializedKNN(xyz.detach(), grid_size=grid_size)
    batch = torch.arange(b, device=xyz.device)[:, None, None]
    if k > 1:
        center_lookup = SerializedKNN(centers.detach(), grid_size=grid_size)
        _, nearest = center_lookup(centers.detach(), k=1, window=candidate_window, exclude_self=True)
        radius = (3 ** 0.5 * nearest.sqrt().mean(dim=1, keepdim=True)).clamp(min=1e-4)
    else:
        radius = xyz.new_ones(b, 1, 1)
    spatial_weight = (1 / radius) if w_xyz is None else w_xyz
    cluster_prior = xyz.new_full((b, k), 1 / k)
    assignment = None
    for _ in range(iters):
        with torch.no_grad():
            neighbors, squared_distance = lookup(centers.detach(), k=min(knn_k, k), window=candidate_window)
            valid = neighbors < k
            safe = neighbors.clamp(max=k - 1)
            costs = []
            for start in range(0, n, 4096):
                stop = min(start + 4096, n)
                local_neighbors = safe[:, start:stop]
                if torch.is_tensor(spatial_weight) and spatial_weight.ndim == 3 and spatial_weight.shape[-1] == k:
                    weight = spatial_weight[:, start:stop].gather(-1, local_neighbors)
                else:
                    weight = spatial_weight
                local_cost = weight * squared_distance[:, start:stop].sqrt()
                for features, pooled, scale, distance_type in zip(feat_list, feature_centers, w_list, dtype_list):
                    neighbor_features = pooled.detach()[batch, local_neighbors]
                    point_features = features.detach()[:, start:stop, None]
                    if distance_type in ('cos', 'ang'):
                        point_features = F.normalize(point_features, dim=-1)
                        neighbor_features = F.normalize(neighbor_features, dim=-1)
                    if distance_type == 'ang':
                        difference = (point_features * neighbor_features).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7).acos()
                    else:
                        difference = (point_features - neighbor_features).norm(dim=-1)
                    local_cost = local_cost + scale * difference
                costs.append(local_cost)
            cost = torch.cat(costs, dim=1)
            row_grid = torch.arange(b * n, device=xyz.device).reshape(b, n, 1).expand_as(neighbors)
            column_grid = safe + torch.arange(b, device=xyz.device)[:, None, None] * k
            rows, columns, edge_cost = row_grid[valid], column_grid[valid], cost[valid]
            active = torch.bincount(columns, minlength=b * k).reshape(b, k) > 0
            target_prior = cluster_prior.detach() if is_prob else xyz.new_ones(b, k)
            target_prior = target_prior * active
            target_prior = target_prior / target_prior.sum(-1, keepdim=True).clamp(min=1e-8)
            transport = sparse_sinkhorn(edge_cost, rows, columns, prior.detach(), target_prior,
                                        epsilon, sinkhorn_iters)
            # Enforce row normalization even for disconnected sparse components.
            row_sum = transport.new_zeros(b * n).index_add_(0, rows, transport)
            responsibility = transport / row_sum[rows].clamp(min=1e-30)
            empty = row_sum[rows] <= 1e-30
            if empty.any():
                fallback = torch.exp(-edge_cost / epsilon - scatter_logsumexp(-edge_cost / epsilon, rows, b * n)[rows])
                responsibility = torch.where(empty, fallback, responsibility)
        weights = responsibility * prior.reshape(-1)[rows] * n
        assignment = torch.sparse_coo_tensor(torch.stack((rows, columns)), weights, (b * n, b * k)).coalesce()
        mass, updated = sparse_gmm_params(assignment, xyz)
        centers = torch.where((mass > 1e-8)[..., None], updated, centers)
        feature_centers = [torch.where((mass > 1e-8)[..., None], sparse_gmm_params(assignment, features)[1], old)
                           for features, old in zip(feat_list, feature_centers)]
        cluster_prior = mass
    result = (centers, feature_centers, cluster_prior)
    return (*result, assignment) if return_assignments else result
