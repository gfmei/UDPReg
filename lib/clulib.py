import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def index_points(points, idx):
    """Array indexing, i.e. retrieves relevant points based on indices

    Args:
        points: input points data_loader, [B, N, C]
        idx: sample index data_loader, [B, S]. S can be 2 dimensional
    Returns:
        new_points:, indexed points data_loader, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


@torch.no_grad()
def farthest_point_sample(xyz, n_point, is_center=False):
    """
    Input:
        pts: point cloud data, [B, N, 3]
        n_point: number of samples
    Return:
        sub_xyz: sampled point cloud index, [B, n_point]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.empty(B, n_point, dtype=torch.long, device=device)
    distance = torch.ones(B, N, dtype=xyz.dtype, device=device) * 1e10
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    if is_center:
        centroid = xyz.mean(1).view(B, 1, C)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, -1)[1]
    else:
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    for i in range(n_point):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, C)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        # Boolean indexing creates variable-length tensors and synchronizes
        # CUDA every iteration. Elementwise minimum preserves anchor selection.
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, -1)[1]

    return centroids


def gmm_params(gamma, pts, return_sigma=False):
    """
    gamma: B feats N feats J
    pts: B feats N feats D
    """
    # pi: B feats J
    if gamma.is_sparse:
        from lib.sparse_gmm import sparse_gmm_params
        pi, mu = sparse_gmm_params(gamma, pts)
        if return_sigma:
            assignment = gamma.coalesce()
            rows, columns = assignment.indices()
            values = assignment.values().to(mu.dtype)
            b, n, d = pts.shape
            k = mu.shape[1]
            difference = pts.to(mu.dtype).reshape(b * n, d)[rows] - mu.reshape(b * k, d)[columns]
            sums = values.new_zeros(b * k).index_add_(0, columns, values * difference.square().sum(-1))
            mass = values.new_zeros(b * k).index_add_(0, columns, values)
            variance = (sums / (mass.clamp(min=1e-8) * d)).reshape(b, k)
            return pi, mu, variance[..., None, None] * torch.eye(d, device=pts.device, dtype=pts.dtype)
        return pi, mu
    D = pts.size(-1)
    mass = gamma.sum(dim=1).clamp(min=1e-8)
    pi = gamma.mean(dim=1)
    # p: B feats J feats D
    mu = gamma.transpose(1, 2) @ pts / mass.unsqueeze(2)
    if return_sigma:
        # diff: B feats N feats J feats D
        diff = pts.unsqueeze(2) - mu.unsqueeze(1)
        # sigma: B feats J feats 3 feats 3
        eye = torch.eye(D, device=pts.device, dtype=pts.dtype)
        variance = (diff.square().sum(dim=-1) * gamma).sum(dim=1) / (mass * D)
        sigma = variance[..., None, None] * eye
        return pi, mu, sigma
    return pi, mu


def query_ball_point(radius, nsample, xyz, new_xyz, itself_indices=None):
    """ Grouping layer in PointNet++.

    Inputs:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, (B, N, C)
        new_xyz: query points, (B, S, C)
        itself_indices (Optional): Indices of new_xyz into xyz (B, S).
          Used to try and prevent grouping the point itself into the neighborhood.
          If there is insufficient points in the neighborhood, or if left is none, the resulting cluster will
          still contain the center point.
    Returns:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])  # (B, S, N)
    sqrdists = torch.cdist(new_xyz, xyz)

    if itself_indices is not None:
        # Remove indices of the center points so that it will not be chosen
        batch_indices = torch.arange(B, dtype=torch.long).to(device)[:, None].repeat(1, S)  # (B, S)
        row_indices = torch.arange(S, dtype=torch.long).to(device)[None, :].repeat(B, 1)  # (B, S)
        group_idx[batch_indices, row_indices, itself_indices] = N

    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    if itself_indices is not None:
        group_first = itself_indices[:, :, None].repeat([1, 1, nsample])
    else:
        group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx.clip(min=0, max=N)


def angle_difference(src_feats, dst_feats):
    """Calculate angle between each pair of vectors.
    Assumes points are l2-normalized to unit length.

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src_feats.shape
    _, M, _ = dst_feats.shape
    dist = torch.matmul(src_feats, dst_feats.permute(0, 2, 1))
    dist = torch.acos(dist)

    return dist


def clu_dis(pts, mu, d_type='eu'):
    if d_type == 'ang':
        dis = angle_difference(pts, mu)
    elif d_type == 'cos':
        pts = F.normalize(pts, dim=-1)
        mu = F.normalize(mu, dim=-1)
        dis = torch.cdist(pts, mu)
    else:
        dis = torch.cdist(pts, mu)
    return dis


def log_boltzmann_kernel(cost, u, v, epsilon):
    kernel = (-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / epsilon
    return kernel


def sinkhorn(cost, p=None, q=None, epsilon=1e-4, thresh=1e-2, max_iter=100):
    if p is None or q is None:
        batch_size, num_x, num_y = cost.shape
        device = cost.device
        if p is None:
            p = torch.empty(batch_size, num_x, dtype=torch.float,
                            requires_grad=False, device=device).fill_(1.0 / num_x)
        if q is None:
            q = torch.empty(batch_size, num_y, dtype=torch.float,
                            requires_grad=False, device=device).fill_(1.0 / num_y)
    # Initialise approximation vectors in log domain
    u = torch.zeros_like(p).to(p)
    v = torch.zeros_like(q).to(q)
    # Stopping criterion, sinkhorn iterations
    for i in range(max_iter):
        u0, v0 = u, v
        # u^{l+1} = a / (K v^l)
        K = log_boltzmann_kernel(cost, u, v, epsilon)
        u_ = torch.log(p + 1e-8) - torch.logsumexp(K, dim=-1)
        u = epsilon * u_ + u
        # v^{l+1} = b / (K^T u^(l+1))
        Kt = log_boltzmann_kernel(cost, u, v, epsilon).transpose(-2, -1)
        v_ = torch.log(q + 1e-8) - torch.logsumexp(Kt, dim=-1)
        v = epsilon * v_ + v
        # Size of the change we have performed on u
        diff = torch.sum(torch.abs(u - u0), dim=-1) + torch.sum(torch.abs(v - v0), dim=-1)
        mean_diff = torch.mean(diff)
        if mean_diff < thresh:
            break
    # Transport plan pi = diag(a)*K*diag(b)
    K = log_boltzmann_kernel(cost, u, v, epsilon)
    gamma = torch.exp(K)
    # Sinkhorn distance
    return gamma, K


def fogmm(xyz, pi, feat_list, w_xyz, w_list, dtype_list, n_clus=20, iters=30, is_prob=False,
          backend='sparse', **kwargs):
    """Use sparse multi-curve neighborhood assignments by default."""
    if backend == 'sparse':
        from lib.sparse_gmm import sparse_fogmm
        return sparse_fogmm(xyz, pi, feat_list, w_xyz, w_list, dtype_list,
                            n_clus=n_clus, iters=iters, is_prob=is_prob, **kwargs)
    if backend != 'dense' or kwargs:
        raise ValueError('expected sparse GMM options or backend="dense" without sparse options')
    return dense_fogmm(xyz, pi, feat_list, w_xyz, w_list, dtype_list, n_clus, iters, is_prob)


def dense_fogmm(xyz, pi, feat_list, w_xyz, w_list, dtype_list, n_clus=20, iters=30, is_prob=False):
    bs, num, _ = xyz.shape
    if not num or n_clus < 1 or iters < 1:
        raise ValueError('fogmm requires nonempty clouds and positive cluster/iteration counts')
    if not (len(feat_list) == len(w_list) == len(dtype_list)):
        raise ValueError('features, weights and distance types must have matching lengths')
    n_clus = min(n_clus, num)
    ids = farthest_point_sample(xyz, n_clus)
    cts_list = [index_points(feat, ids) for feat in feat_list]
    cts_xyz = index_points(xyz, ids)
    qi = None
    if n_clus > 1:
        mask_th = np.sqrt(3) * torch.topk(
            torch.cdist(cts_xyz, cts_xyz), k=2, largest=False, dim=-1)[0][:, :, 1].mean(dim=-1)
        mask_th = mask_th.clamp(min=1e-4).reshape(bs, 1, 1)
    else:
        mask_th = xyz.new_full((bs, 1, 1), float('inf'))
    if w_xyz is None:
        w_xyz = 1.0 / mask_th if n_clus > 1 else 1.0

    for _ in range(iters):
        mask_dist = torch.cdist(xyz, cts_xyz)
        cost_list = [w_xyz * mask_dist]
        for i in range(len(feat_list)):
            dist_i = w_list[i] * clu_dis(feat_list[i], cts_list[i], dtype_list[i])
            cost_list.append(dist_i)
        cost = torch.stack(cost_list, dim=0)
        cost = cost.sum(dim=0)
        if is_prob:
            gamma = sinkhorn(cost, pi, q=qi, max_iter=10)[0]
        else:
            gamma = sinkhorn(cost, pi, q=None, max_iter=10)[0]
        mask = (mask_dist < mask_th).to(gamma)
        # Every point needs at least one admissible cluster, even on sparse or
        # coincident clouds where the neighborhood threshold can be tiny.
        mask.scatter_(-1, mask_dist.argmin(dim=-1, keepdim=True), 1)
        gamma = mask * gamma
        fallback = torch.zeros_like(gamma).scatter_(-1, mask_dist.argmin(dim=-1, keepdim=True), 1)
        gamma = torch.where(gamma.sum(dim=-1, keepdim=True) > 1e-8, gamma, fallback)
        gamma = gamma / gamma.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        qi, cts_xyz = gmm_params(gamma, xyz)
        cts_list = [gmm_params(gamma, feat)[1] for feat in feat_list]
    return cts_xyz, cts_list, qi


def sinkhorn_rpm(log_alpha, n_iters: int = 5, slack: bool = True, eps: float = -1) -> torch.Tensor:
    """ Run sinkhorn iterations to generate a near doubly stochastic matrix, where each row or column sum to <=1

    Args:
        log_alpha: log of positive matrix to apply sinkhorn normalization (B, J, K)
        n_iters (int): Number of normalization iterations
        slack (bool): Whether to include slack row and column
        eps: eps for early termination (Used only for handcrafted RPM). Set to negative to disable.

    Returns:
        log(perm_matrix): Doubly stochastic matrix (B, J, K)

    Modified from original source taken from:
        Learning Latent Permutations with Gumbel-Sinkhorn Networks
        https://github.com/HeddaCohenIndelman/Learning-Gumbel-Sinkhorn-Permutations-w-Pytorch
    """

    # Sinkhorn iterations
    prev_alpha = None
    if slack:
        zero_pad = nn.ZeroPad2d((0, 1, 0, 1))
        log_alpha_padded = zero_pad(log_alpha[:, None, :, :])

        log_alpha_padded = torch.squeeze(log_alpha_padded, dim=1)

        for i in range(n_iters):
            # Row normalization
            log_alpha_padded = torch.cat((
                log_alpha_padded[:, :-1, :] - (torch.logsumexp(log_alpha_padded[:, :-1, :], dim=2, keepdim=True)),
                log_alpha_padded[:, -1, None, :]),  # Don't normalize last row
                dim=1)
            log_alpha_padded = torch.nan_to_num(log_alpha_padded, nan=0.0)
            # Column normalization
            log_alpha_padded = torch.cat((
                log_alpha_padded[:, :, :-1] - (torch.logsumexp(log_alpha_padded[:, :, :-1], dim=1, keepdim=True)),
                log_alpha_padded[:, :, -1, None]),  # Don't normalize last column
                dim=2)
            log_alpha_padded = torch.nan_to_num(log_alpha_padded, nan=0.0)
            if eps > 0:
                if prev_alpha is not None:
                    abs_dev = torch.abs(torch.exp(log_alpha_padded[:, :-1, :-1]) - prev_alpha)
                    if torch.max(torch.sum(abs_dev, dim=[1, 2])) < eps:
                        break
                prev_alpha = torch.exp(log_alpha_padded[:, :-1, :-1]).clone()

        log_alpha = log_alpha_padded[:, :-1, :-1]
    else:
        for i in range(n_iters):
            # Row normalization (i.e. each row sum to 1)
            log_alpha = log_alpha - (torch.logsumexp(log_alpha, dim=2, keepdim=True))
            log_alpha = torch.nan_to_num(log_alpha, nan=0.0)
            # Column normalization (i.e. each column sum to 1)
            log_alpha = log_alpha - (torch.logsumexp(log_alpha, dim=1, keepdim=True))
            log_alpha = torch.nan_to_num(log_alpha, nan=0.0)

            if eps > 0:
                if prev_alpha is not None:
                    abs_dev = torch.abs(torch.exp(log_alpha) - prev_alpha)
                    if torch.max(torch.sum(abs_dev, dim=[1, 2])) < eps:
                        break
                prev_alpha = torch.exp(log_alpha).clone()

    return log_alpha



def normalized_spectral_clustering(similarity_matrix, n_clusters):
    """Normalized spectral clustering with device-local PyTorch Lloyd iterations."""
    similarity = torch.as_tensor(similarity_matrix)
    if not similarity.is_floating_point():
        similarity = similarity.float()
    if (similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]
            or not 1 <= n_clusters <= similarity.shape[0]):
        raise ValueError('expected a square similarity matrix and 1..N clusters')
    if not torch.isfinite(similarity).all() or torch.any(similarity < 0):
        raise ValueError('similarities must be finite and nonnegative')
    with torch.no_grad():
        similarity = (similarity + similarity.T) / 2
        degree = similarity.sum(-1).clamp(min=1e-8).rsqrt()
        laplacian = torch.eye(len(similarity), device=similarity.device, dtype=similarity.dtype)
        laplacian -= degree[:, None] * similarity * degree[None, :]
        _, vectors = torch.linalg.eigh(laplacian)
        embedding = F.normalize(vectors[:, :n_clusters], dim=-1)
        ids = farthest_point_sample(embedding[None], n_clusters, is_center=True)[0]
        centers = embedding[ids]
        labels = torch.zeros(len(similarity), dtype=torch.long, device=similarity.device)
        for _ in range(100):
            updated = torch.cdist(embedding, centers).argmin(-1)
            converged = torch.equal(updated, labels)
            labels = updated
            sums = torch.zeros_like(centers).index_add_(0, labels, embedding)
            counts = torch.bincount(labels, minlength=n_clusters)
            centers = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp(min=1), centers)
            if converged:
                break
    return [torch.nonzero(labels == i, as_tuple=False).cpu() for i in range(n_clusters)]


def pool_superpoints(points, features, scores, labels):
    """Score-weighted pooling with O(N + K*C) storage instead of N*K one-hot rows."""
    if labels.ndim == 2:
        if not labels.shape[1]:
            raise ValueError('superpoint assignments must have at least one column')
        labels = labels.argmax(dim=-1)
    _, inverse = torch.unique(labels.long(), return_inverse=True)
    count = int(inverse.max()) + 1
    scores = scores.clamp(min=1e-8)
    sums = scores.new_zeros(count).index_add_(0, inverse, scores)
    weights = scores / sums[inverse]
    centers = points.new_zeros(count, points.shape[1]).index_add_(0, inverse, points * weights[:, None])
    pooled = features.new_zeros(count, features.shape[1]).index_add_(0, inverse, features * weights[:, None])
    return centers, pooled


def lbids2onehot(src_spt_ids, tgt_spt_ids):
    # Convert label indices to one-hot vectors
    num_classes = max(src_spt_ids.max().item() + 1, tgt_spt_ids.max().item() + 1) # Determine the number of classes
    src_spt_labels = torch.nn.functional.one_hot(src_spt_ids, num_classes).float()
    tgt_spt_labels = torch.nn.functional.one_hot(tgt_spt_ids, num_classes).float()

    return src_spt_labels, tgt_spt_labels
