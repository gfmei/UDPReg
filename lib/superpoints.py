"""Local superpoint regularization and bounded correspondence distributions."""

import torch
from torch.nn import functional as F

from lib.clulib import farthest_point_sample


def local_groups(points, labels, cell_size, minimum):
    if (labels.ndim != 1 or len(labels) != len(points) or
            labels.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Superpoints need one integer label per input point')
    if cell_size <= 0 or minimum < 2:
        raise ValueError('Superpoint cell size must be positive and minimum size at least two')
    groups = torch.full_like(labels, -1, dtype=torch.long)
    valid = labels >= 0
    if not valid.any():
        return groups, groups.new_empty(0)
    # Limit smoothing and patch extent within large planar segments.
    grid = torch.floor((points[valid].detach() - points.detach().amin(0)) / cell_size).long()
    keys = torch.cat((labels[valid, None], grid), -1)
    _, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    active = counts >= minimum
    remap = torch.full_like(counts, -1)
    remap[active] = torch.arange(int(active.sum()), device=labels.device)
    groups[valid] = remap[inverse]
    return groups, counts[active]


def consistency(distribution, config):
    """Pull descriptors toward detached means of small same-superpoint cells."""
    features, points = distribution['features'].float(), distribution['points']
    if 'superpoint_labels' not in distribution:
        raise ValueError('Enable geometry-derived superpoints before using their training loss')
    groups, counts = local_groups(points, distribution['superpoint_labels'],
        config.get('superpoint_training_cell_size', .1), config.get('superpoint_min_points', 4))
    valid = groups >= 0
    if not len(counts):
        zero = features.sum() * 0
        return zero, zero.detach(), zero.detach()
    mean = features.new_zeros((len(counts), features.shape[-1]))
    mean.index_add_(0, groups[valid], features[valid].detach())
    target = F.normalize(mean / counts[:, None], dim=-1)
    distance = (1 - (F.normalize(features[valid], dim=-1) * target[groups[valid]]).sum(-1)).clamp(min=0)
    per_group = distance.new_zeros(len(counts)).index_add_(0, groups[valid], distance)
    return (per_group / counts).mean(), valid.float().mean(), features.new_tensor(len(counts))


@torch.no_grad()
def distribution_from_superpoints(distribution, config):
    labels = distribution.get('superpoint_labels')
    if labels is None:
        raise ValueError('Superpoint matching requires geometry-derived labels')
    points, features, overlap = (distribution[key] for key in ('points', 'features', 'overlap'))
    groups, counts = local_groups(points, labels, config.get('superpoint_matching_cell_size', .2),
                                  config.get('superpoint_min_points', 4))
    if not len(counts):
        return None
    valid = groups >= 0
    weights = overlap[valid].float()
    mass = weights.new_zeros(len(counts)).index_add_(0, groups[valid], weights)
    def pool(values):
        pooled = values.new_zeros((len(counts), values.shape[-1]))
        pooled.index_add_(0, groups[valid], values[valid] * weights[:, None])
        return pooled / mass[:, None].clamp(min=1e-12)
    centers, descriptors = pool(points.float()), pool(features.float())
    variance = (pool(features.float().square()) - descriptors.square()).clamp(min=config.get('covariance_floor', 1e-4))
    selected = (mass > 1e-8).nonzero(as_tuple=True)[0]
    maximum = config.get('superpoint_max_components', 128)
    if maximum < 1:
        raise ValueError('superpoint_max_components must be positive')
    if len(selected) > maximum:
        take = farthest_point_sample(centers[selected][None], maximum, is_center=True)[0]
        selected = selected[take]
    if not len(selected):
        return None
    remap = torch.full_like(counts, -1)
    remap[selected] = torch.arange(len(selected), device=points.device)
    assigned = remap[groups.clamp(min=0)]
    covered = valid & (assigned >= 0)
    return dict(points=points, features=features, overlap=overlap,
        centers=centers[selected], feature_centers=descriptors[selected], feature_variance=variance[selected],
        mass=mass[selected] / max(1, len(points)), neighbors=assigned.clamp(min=0)[:, None],
        neighbor_mask=covered[:, None], probability=covered[:, None].float(), local_coverage=covered)


@torch.no_grad()
def merge_correspondences(first, second, target_count):
    if not len(second[0]):
        return first
    pairs, scores = torch.cat((first[0], second[0])), torch.cat((first[1], second[1]))
    keys = pairs[:, 0] * target_count + pairs[:, 1]
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    confidence = scores.new_zeros(len(unique)).scatter_reduce_(0, inverse, scores, reduce='amax', include_self=True)
    return torch.stack((unique // target_count, unique % target_count), -1), confidence


@torch.no_grad()
def rigid_patch_mask(source, target, keep, config):
    """Require agreement of within-cloud lengths; frames need not be aligned."""
    tolerance = config.get('superpoint_geometry_tolerance', .05)
    minimum = config.get('superpoint_min_correspondences', 4)
    fraction = config.get('superpoint_min_agreement', .6)
    if tolerance <= 0 or minimum < 3 or not 0 < fraction <= 1:
        raise ValueError('Invalid superpoint correspondence consistency settings')
    ds, dt = torch.cdist(source.float(), source.float()), torch.cdist(target.float(), target.float())
    baseline = (ds > tolerance) & (dt > tolerance)
    agreement = (ds - dt).abs() <= tolerance
    for _ in range(2):
        eligible = keep[:, :, None] & keep[:, None, :] & baseline
        votes = (agreement & eligible).sum(-1)
        keep = keep & (votes >= minimum - 1) & (votes / eligible.sum(-1).clamp(min=1) >= fraction)
    return keep
