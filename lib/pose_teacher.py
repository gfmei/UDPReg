"""Bounded, deterministic geometric consensus for a stopped-gradient teacher."""

import torch


def weighted_rigid_fit(source, target, weights):
    weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-12)
    source_mean = (source * weights[..., None]).sum(-2)
    target_mean = (target * weights[..., None]).sum(-2)
    covariance = (source - source_mean[..., None, :]).transpose(-1, -2) @ (
        (target - target_mean[..., None, :]) * weights[..., None])
    u, singular, vh = torch.linalg.svd(covariance)
    correction = torch.eye(3, device=source.device).expand(*weights.shape[:-1], 3, 3).clone()
    correction[..., -1, -1] = torch.det(vh.transpose(-1, -2) @ u.transpose(-1, -2))
    rotation = vh.transpose(-1, -2) @ correction @ u.transpose(-1, -2)
    translation = target_mean - (rotation @ source_mean[..., None]).squeeze(-1)
    return rotation, translation, singular


@torch.no_grad()
def consensus_pose(source, target, pairs, confidence, config):
    pose = torch.eye(4, device=source.device)
    rejected = (pose, torch.tensor(False, device=source.device), pairs[:0], confidence[:0])
    minimum = config.get('pose_min_inliers', 6)
    if len(pairs) < minimum:
        return rejected
    a, b = source[pairs[:, 0]].float(), target[pairs[:, 1]].float()
    confidence = confidence.detach().float().clamp(min=0)
    ds, dt = torch.cdist(a, a), torch.cdist(b, b)
    tolerance = config.get('pose_geometry_absolute', .1) + config.get('pose_geometry_relative', .1) * torch.maximum(ds, dt)
    compatible = torch.exp(-.5 * ((ds - dt) / tolerance.clamp(min=1e-6)).square())
    compatible *= (ds > .1) & (dt > .1)
    compatible.fill_diagonal_(1)
    degree = compatible @ confidence
    seeds = degree.topk(min(config.get('pose_hypotheses', 8), len(pairs))).indices
    weights = compatible[seeds].square() * confidence[None]
    radius = config.get('estimated_pose_radius', .3)
    for _ in range(config.get('pose_refinement_steps', 3)):
        rotation, translation, _ = weighted_rigid_fit(a, b, weights)
        residual = ((a[None] @ rotation.transpose(-1, -2)) + translation[:, None] - b[None]).norm(dim=-1)
        # Each seed retains its compatible neighborhood during refinement.
        weights = compatible[seeds].square() * confidence[None] / (1 + (residual / radius).square()).square()
    rotation, translation, singular = weighted_rigid_fit(a, b, weights)
    residual = ((a[None] @ rotation.transpose(-1, -2)) + translation[:, None] - b[None]).norm(dim=-1)
    inlier = residual <= radius
    scores = (inlier * confidence[None] * (1 - (residual / radius).clamp(max=1).square())).sum(-1)
    eligible = (singular[:, 1] > 1e-7) & (inlier.sum(-1) >= minimum)
    eligible &= inlier.float().mean(-1) >= config.get('pose_min_inlier_fraction', .3)
    if not eligible.any():
        return rejected
    best = scores.masked_fill(~eligible, -1).argmax()
    keep = inlier[best]
    # Refit only accepted matches before publishing this pose to the loss.
    r, t, singular = weighted_rigid_fit(a[keep], b[keep], confidence[keep])
    residual = (a @ r.T + t - b).norm(dim=-1)
    keep &= residual <= radius
    valid = (singular[1] > 1e-7) & (keep.sum() >= minimum)
    valid &= keep.float().mean() >= config.get('pose_min_inlier_fraction', .3)
    if not valid:
        return rejected
    pose[:3, :3], pose[:3, 3] = r, t
    return pose, valid, pairs[keep], confidence[keep]
