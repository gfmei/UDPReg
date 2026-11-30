"""Label-free distribution matching and pose estimation for UDPReg."""

import torch
from torch.nn import functional as F

from lib.clulib import farthest_point_sample
from lib.sparse_gmm import sparse_gmm_params, sparse_sinkhorn


def partial_transport(cost, source_mass, target_mass, bin_cost=.5, epsilon=.05, iterations=30):
    """Component/patch OT with unmatched mass absorbed by a dustbin."""
    if epsilon <= 0 or iterations < 1:
        raise ValueError('transport epsilon and iterations must be positive')
    source_mass, target_mass = source_mass.float(), target_mass.float()
    left = torch.cat((source_mass, target_mass.sum(-1, keepdim=True)), dim=-1)
    right = torch.cat((target_mass, source_mass.sum(-1, keepdim=True)), dim=-1)
    total = left.sum(-1, keepdim=True).clamp(min=1e-8)
    left, right = left / total, right / total
    padded = F.pad(cost.float(), (0, 1, 0, 1), value=float(bin_cost))
    padded[..., -1, -1] = 0
    kernel = -padded / epsilon
    u, v = torch.zeros_like(left), torch.zeros_like(right)
    for _ in range(iterations):
        u = left.clamp(min=1e-12).log() - torch.logsumexp(kernel + v.unsqueeze(-2), dim=-1)
        v = right.clamp(min=1e-12).log() - torch.logsumexp(kernel + u.unsqueeze(-1), dim=-2)
    return (kernel + u.unsqueeze(-1) + v.unsqueeze(-2)).exp()


def gaussian_transport(source, target, config, normalize_inliers=False):
    """Partial transport between GMM components with a diagonal-Gaussian W2 cost."""
    cost = torch.cdist(source['feature_centers'], target['feature_centers']).square()
    cost = cost + torch.cdist(source['feature_variance'].sqrt(), target['feature_variance'].sqrt()).square()
    source_mass,target_mass=source['mass'],target['mass']
    if normalize_inliers:
        source_mass=source_mass/source_mass.sum().clamp(min=1e-12)
        target_mass=target_mass/target_mass.sum().clamp(min=1e-12)
    return partial_transport(cost * .5, source_mass, target_mass,
        config.get('transport_bin_cost', .5), config.get('transport_epsilon', .05),
        config.get('transport_iterations', 30))


@torch.no_grad()
def component_matches(transport, threshold=.1, limit=128):
    real = transport[:-1, :-1]
    probability = real / transport[:-1].sum(-1, keepdim=True).clamp(min=1e-12)
    score, target = probability.max(dim=-1)
    source = torch.arange(len(real), device=real.device)
    mutual = real.argmax(dim=0)[target] == source
    valid = mutual & (score >= threshold)
    pairs = torch.stack((source[valid], target[valid]), dim=-1)
    score = score[valid]
    if len(score) > limit:
        take = score.topk(limit).indices
        pairs, score = pairs[take], score[take]
    return pairs, score


@torch.no_grad()
def symmetric_component_matches(transport,threshold=.1,limit=128,mutual=True):
    """Bounded component pairs using geometric-mean conditional confidence.

    Threshold matching permits overlapping mixture components to correspond
    to multiple components.
    """
    if not 0 < threshold <= 1 or limit < 1:
        raise ValueError('Component threshold must be in (0, 1] and limit positive')
    real=transport[:-1,:-1]
    row_mass=transport[:-1].sum(-1,keepdim=True)
    col_mass=transport[:,:-1].sum(0,keepdim=True)
    confidence=real/(row_mass*col_mass).sqrt().clamp(min=1e-12)
    if mutual:
        score,target=confidence.max(-1)
        source=torch.arange(len(real),device=real.device)
        keep=(confidence.argmax(0)[target]==source)&(score>=threshold)
        pairs=torch.stack((source[keep],target[keep]),-1)
        score=score[keep]
    else:
        source,target=(confidence>=threshold).nonzero(as_tuple=True)
        pairs=torch.stack((source,target),-1)
        score=confidence[source,target]
    if len(score)>limit:
        take=score.topk(limit).indices
        pairs,score=pairs[take],score[take]
    return pairs,score


@torch.no_grad()
def estimate_pose(source, target, pairs, confidence, acceptance_radius=.3):
    pose = torch.eye(4, device=source.device, dtype=torch.float32)
    if len(pairs) < 3:
        return pose, pose.new_tensor(False, dtype=torch.bool)
    a, b = source[pairs[:, 0]].float(), target[pairs[:, 1]].float()
    weights = confidence.float() / confidence.sum().clamp(min=1e-8)
    ca, cb = (a * weights[:, None]).sum(0), (b * weights[:, None]).sum(0)
    covariance = (a - ca).T @ ((b - cb) * weights[:, None])
    u, singular, vh = torch.linalg.svd(covariance)
    correction = torch.eye(3, device=a.device)
    correction[-1, -1] = torch.det(vh.T @ u.T)
    rotation = vh.T @ correction @ u.T
    translation = cb - rotation @ ca
    pose[:3, :3], pose[:3, 3] = rotation, translation
    residual = (a @ rotation.T + translation - b).norm(dim=-1)
    # Reject degenerate/poor self-estimates before they can become CC targets.
    valid = (singular[1] > 1e-7) & ((residual * weights).sum() < acceptance_radius)
    return pose, valid


def posterior_distribution(points, features, overlap, embedding, temperature, config, posterior):
    """Predict a sparse local posterior and differentiate its GMM statistics."""
    count = min(max(1, config.get('n_clu', 128) - 1), len(points))
    with torch.no_grad():
        seeds = farthest_point_sample(points[None].detach(), count, is_center=True)[0]
        anchors = points[seeds].detach()
        neighbors, distance, valid = posterior.graph(points, anchors)
    prototypes = embedding[seeds]
    log_probability, probability = posterior(points, embedding, anchors, prototypes,
                                            neighbors, distance, valid, temperature)
    rows = torch.arange(len(points), device=points.device)[:, None].expand_as(neighbors)
    weights = probability * overlap[:, None].float()
    assignment = torch.sparse_coo_tensor(torch.stack((rows[valid], neighbors[valid])),
        weights[valid], (len(points), count)).coalesce()
    _, feature_centers = sparse_gmm_params(assignment, features[None])
    with torch.no_grad():
        mass, centers = sparse_gmm_params(assignment.detach(), points[None])
        _, square_features = sparse_gmm_params(assignment.detach(), features[None].square())
        _, square_points = sparse_gmm_params(assignment.detach(), points[None].square())
        centers = torch.where((mass[0] > 1e-8)[:, None], centers[0], points[seeds])
    feature_centers = torch.where((mass[0] > 1e-8)[:, None], feature_centers[0], features[seeds])
    feature_variance = (square_features[0] - feature_centers.detach().square()).clamp(min=config.get('covariance_floor', 1e-4))
    spatial_variance = (square_points[0] - centers.square()).clamp(min=1e-5).mean(-1)
    return dict(points=points, features=features, overlap=overlap, embedding=embedding,
        centers=centers, feature_centers=feature_centers, feature_variance=feature_variance,
        spatial_variance=spatial_variance, mass=mass[0], outlier_mass=1 - mass[0].sum(),
        anchors=anchors, neighbor_mask=valid, local_coverage=valid.any(-1),
        neighbors=neighbors, log_probability=log_probability, probability=probability, assignment=assignment)


def local_teacher(points, centers, neighbors, marginal, epsilon=.05, iterations=30, feature_cost=None, valid=None,
                  point_mass=None):
    """Empirical posterior from entropic transport on the supplied local graph."""
    with torch.no_grad():
        distance = (points[:, None].detach() - centers[neighbors].detach()).square().sum(-1)
        valid = torch.ones_like(neighbors, dtype=torch.bool) if valid is None else valid
        if not valid.any():
            return torch.zeros_like(distance), distance.new_tensor(0.)
        cost = distance / distance[valid].mean().clamp(min=1e-4)
        if feature_cost is not None:
            cost = cost + feature_cost.detach()
        rows = torch.arange(len(points), device=points.device)[:, None].expand_as(neighbors)[valid]
        columns = neighbors[valid]
        supported = valid.any(-1)
        if point_mass is None:
            p = supported.float() / supported.sum()
        else:
            if point_mass.shape != supported.shape:
                raise ValueError('Point masses must have one value per point')
            p = point_mass.detach().float().clamp(min=0) * supported
            if p.sum() <= 0:
                return torch.zeros_like(distance), distance.new_tensor(0.)
            p = p / p.sum()
        q = marginal.detach().float().clamp(min=0)
        q = q * (torch.bincount(columns, minlength=len(centers)) > 0)
        q = q / q.sum().clamp(min=1e-8)
        transport = sparse_sinkhorn(cost[valid], rows, columns, p, q, epsilon, iterations)
        row_sum = transport.new_zeros(len(points)).index_add_(0, rows, transport)
        # Rows without transport mass fall back to a local softmax; the marginal
        # residual is reported.
        fallback = (-cost / epsilon).masked_fill(~valid, torch.finfo(cost.dtype).min).softmax(-1)[valid]
        values = torch.where(row_sum[rows] > 1e-30,
            transport / row_sum[rows].clamp(min=1e-30), fallback)
        conditional = torch.zeros_like(cost).masked_scatter(valid, values)
        if point_mass is None:
            column_mass = values.new_zeros(len(centers)).index_add_(0, columns, values) / supported.sum()
        else:
            column_mass = values.new_zeros(len(centers)).index_add_(0, columns, values * p[rows])
        return conditional, (column_mass - q).abs().sum()
