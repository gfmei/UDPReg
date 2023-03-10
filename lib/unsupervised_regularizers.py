"""Label-free reliability checks and bounded descriptor regularization."""

import math

import torch
from torch.nn import functional as F


def confidence_weighted_kl(log_probability, teacher, valid, support=None, confidence_floor=.1):
    """Ignore unsupported rows and reduce the influence of ambiguous teachers.

    Subtracting teacher entropy alone changes the reported value, not its
    gradient. Confidence weighting is the actual change to the optimization.
    """
    count = valid.sum(-1)
    entropy = -(teacher * teacher.clamp(min=1e-12).log()).sum(-1)
    confidence = (1 - entropy / count.clamp(min=2).float().log()).clamp(confidence_floor, 1)
    weight = confidence.detach() * (count > 0)
    if support is not None:
        weight = weight * support.detach()
    divergence = (teacher * (teacher.clamp(min=1e-12).log() - log_probability)).sum(-1)
    return (divergence * weight).sum() / weight.sum().clamp(min=1)


def spatial_infonce(scores, positive, reference_positions, exclusion_radius):
    """Keep positives; exclude nearby/duplicate reference points as negatives."""
    with torch.no_grad():
        distance = torch.cdist(reference_positions[positive].float(), reference_positions.float())
        allowed = distance > exclusion_radius
        allowed.scatter_(1, positive[:, None], True)
    return F.cross_entropy(scores.masked_fill(~allowed, torch.finfo(scores.dtype).min), positive, reduction='none')


@torch.no_grad()
def reliable_component_pairs(output, config):
    """Select pseudo positives using transport cycles and rigid length invariance.

    Source/target frames are unaligned. Compare within-cloud pair distances,
    never their absolute cross-cloud coordinates or true inter-cloud pose.
    """
    pairs = output['component_matches']
    empty = (pairs[:0], output['component_confidence'][:0])
    minimum = config.get('pseudo_min_pairs', 3)
    if len(pairs) < minimum:
        return empty
    plan = output['component_transport'].detach()
    real = plan[:-1, :-1]
    forward = real / plan[:-1].sum(-1, keepdim=True).clamp(min=1e-12)
    backward = real / plan[:, :-1].sum(0, keepdim=True).clamp(min=1e-12)
    row_distribution = plan[:-1] / plan[:-1].sum(-1, keepdim=True).clamp(min=1e-12)
    col_distribution = plan[:, :-1] / plan[:, :-1].sum(0, keepdim=True).clamp(min=1e-12)
    row_certainty = (1 + (row_distribution * row_distribution.clamp(min=1e-12).log()).sum(-1) / math.log(plan.shape[1])).clamp(0, 1)
    col_certainty = (1 + (col_distribution * col_distribution.clamp(min=1e-12).log()).sum(0) / math.log(plan.shape[0])).clamp(0, 1)
    a, b = pairs.unbind(-1)
    pf, pb = forward[a, b], backward[a, b]
    valid = (pf >= config.get('pseudo_min_confidence', .2)) & (pb >= config.get('pseudo_min_confidence', .2))
    valid &= (row_certainty[a] >= config.get('pseudo_min_certainty', .1)) & (col_certainty[b] >= config.get('pseudo_min_certainty', .1))
    valid &= (real.argmax(-1)[a] == b) & (real.argmax(0)[b] == a)
    pairs, confidence = pairs[valid], ((pf * pb * row_certainty[a] * col_certainty[b]).sqrt())[valid]
    if len(pairs) < minimum:
        return empty
    a, b = pairs.unbind(-1)
    source = output['source']['centers'][a].detach().float()
    target = output['target']['centers'][b].detach().float()
    ds, dt = torch.cdist(source, source), torch.cdist(target, target)
    baseline = config.get('pseudo_min_baseline', .1)
    eligible = (ds > baseline) & (dt > baseline)
    tolerance = config.get('pseudo_geometry_absolute', .1) + config.get('pseudo_geometry_relative', .1) * torch.maximum(ds, dt)
    compatibility = torch.exp(-.5 * ((ds - dt) / tolerance.clamp(min=1e-6)).square())
    vote = eligible * confidence[None]
    quality = (compatibility * vote).sum(-1) / vote.sum(-1).clamp(min=1e-8)
    accepted = (eligible.sum(-1) >= minimum - 1) & (quality >= config.get('pseudo_geometry_threshold', .5))
    if int(accepted.sum()) < minimum:
        return empty
    return pairs[accepted], (confidence * quality)[accepted]


def feature_moments(features, max_points=2048, std_floor=.5):
    """VICReg-inspired variance/covariance terms on bounded unit descriptors.

    sqrt(D) scaling puts isotropic unit descriptors near unit per-channel
    variance. This is an adaptation, not the full two-view VICReg objective.
    """
    if len(features) < 2:
        zero = features.sum() * 0
        return zero, zero
    if len(features) > max_points:
        index = torch.linspace(0, len(features) - 1, max_points, device=features.device).long()
        features = features[index]
    features = features.float() * math.sqrt(features.shape[-1])
    centered = features - features.mean(0)
    variance = centered.square().mean(0)
    variance_loss = F.relu(std_floor - (variance + 1e-4).sqrt()).mean()
    covariance = centered.T @ centered / len(features)
    off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
    covariance_loss = off_diagonal.square().sum() / features.shape[-1]
    return variance_loss, covariance_loss
