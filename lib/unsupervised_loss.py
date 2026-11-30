"""Unsupervised local distribution, reliable matching and descriptor objectives.

Method source: Unsupervised Deep Probabilistic Approach for Partial Point Cloud Registration (CVPR 2023).
Optional frozen geometry-only teacher pairs can supply fine descriptor targets, and an
optional frozen geometry-only teacher pose can drive the GMM cross-consistency.
"""

import torch
from torch import nn
from torch.nn import functional as F

from lib.probabilistic import local_teacher
from lib.unsupervised_regularizers import (confidence_weighted_kl, feature_moments,
                                          reliable_component_pairs, spatial_infonce)


def _within(queries, points, radius, chunk=2048):
    """Whether each query has a point within `radius` (chunked exact search)."""
    found = []
    for start in range(0, len(queries), chunk):
        distance = torch.cdist(queries[start:start + chunk], points)
        found.append((distance.amin(-1) <= radius).float())
    return torch.cat(found) if found else queries.new_zeros(0)


class UnsupervisedDistributionLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.temperature = config.get('contrastive_temperature', .1)
        if not 0 <= config.get('w_superpoint_consistency', 0.) < float('inf'):
            raise ValueError('Superpoint consistency weight must be finite and nonnegative')
        if not 0 <= config.get('w_pseudo_view', 0.) < float('inf'):
            raise ValueError('Geometry-teacher descriptor weight must be finite and nonnegative')
        if not 0 <= config.get('w_teacher_overlap', 0.) < float('inf') or config.get('teacher_overlap_radius', 1.) <= 0:
            raise ValueError('Geometry-teacher overlap weight must be finite/nonnegative with a positive radius')
        if config.get('self_transport_prior','uniform') not in ('uniform','overlap'):
            raise ValueError('self_transport_prior must be uniform or overlap')
        negatives = config.get('self_view_unmatched_samples', 0)
        if not isinstance(negatives, int) or negatives < 0:
            raise ValueError('self_view_unmatched_samples must be a nonnegative integer')
        if (not 0 < self.temperature < float('inf') or
                not 0 < config.get('self_view_temperature', self.temperature) < float('inf') or
                config.get('feature_regularization_points', 2048) < 2 or
                config.get('pseudo_min_pairs', 3) < 3 or config.get('self_view_samples', 512) < 2):
            raise ValueError('Positive temperature, at least 2 regularization points and 3 pseudo matches are required')

    def self_loss(self, distribution):
        # Optionally weight the point measure by predicted overlap, like the
        # overlap-weighted component masses.
        point_mass = distribution['overlap'] if self.config.get('self_transport_prior','uniform')=='overlap' else None
        target, residual = local_teacher(distribution['points'], distribution['centers'],
            distribution['neighbors'], distribution['mass'], self.config.get('self_transport_epsilon', .05),
            self.config.get('transport_iterations', 30), valid=distribution['neighbor_mask'],point_mass=point_mass)
        return confidence_weighted_kl(distribution['log_probability'], target, distribution['neighbor_mask'],
            support=point_mass,
            confidence_floor=self.config.get('teacher_confidence_floor', .1)), residual

    def local_loss(self, distribution):
        points, centers, neighbors = distribution['points'], distribution['centers'], distribution['neighbors']
        with torch.no_grad():
            distance = (points[:, None] - centers[neighbors]).square().sum(-1)
            distance = distance.masked_fill(~distribution['neighbor_mask'], float('inf'))
            columns = neighbors.reshape(-1)
            minimum = distance.new_full((len(centers),), float('inf'))
            minimum.scatter_reduce_(0, columns, distance.reshape(-1), reduce='amin', include_self=True)
            ids = torch.arange(distance.numel(), device=points.device)
            chosen = ids.masked_fill((distance.reshape(-1) != minimum[columns]) |
                                    ~distribution['neighbor_mask'].reshape(-1), distance.numel())
            first = torch.full((len(centers),), distance.numel(), device=points.device, dtype=torch.long)
            first.scatter_reduce_(0, columns, chosen, reduce='amin', include_self=True)
            active = (first < distance.numel()) & (distribution['mass'] > 1e-8)
            first = first[active] // neighbors.shape[1]
        prototypes = F.normalize(distribution['feature_centers'][active], dim=-1)
        representatives = F.normalize(distribution['features'][first], dim=-1)
        if not len(prototypes):
            return distribution['features'].sum() * 0
        scores = prototypes @ representatives.T / self.temperature
        # Each prototype's own geometry-derived representative is its positive.
        positive_indices = torch.arange(len(scores), device=scores.device)
        radius = self.config.get('contrastive_exclusion_radius', .2)
        return (spatial_infonce(scores, positive_indices, points[first], radius).mean() +
                spatial_infonce(scores.T, positive_indices, centers[active], radius).mean()) / 2

    def frozen_pose(self, output):
        """Replace the network's own pose estimate with a frozen geometry-only teacher pose.

        The pose comes from coordinates only (FPFH/SC2/ICP/pose-graph for real pairs,
        the known transform for generated views). It associates GMM components for the
        cross-consistency and component contrast.
        """
        if not self.config.get('frozen_pose_teacher', False):
            return output
        pose = output.get('teacher_pose')
        source, target = output['source'], output['target']
        if pose is None:
            # No teacher for this pair: do not fall back to the self-estimated pose.
            if self.config.get('frozen_pose_fallback', 'none') == 'none':
                output['pose_valid'] = output['pose_valid'].new_tensor(False)
                output['teacher_component_matches'] = None
            return output
        from lib.fpfh import matched_components
        pose = pose.to(source['centers'].device).float().detach()
        radius = self.config.get('teacher_component_radius', self.config.get('estimated_pose_radius', .3))
        pairs, confidence = matched_components(source['centers'].detach(), target['centers'].detach(), pose, radius)
        active = (source['mass'][pairs[:, 0]] > 1e-8) & (target['mass'][pairs[:, 1]] > 1e-8)
        pairs, confidence = pairs[active], confidence[active]
        output.update(pose=pose, pose_valid=pose.new_tensor(len(pairs) >= 3, dtype=torch.bool),
                      pose_component_matches=pairs, pose_component_confidence=confidence,
                      teacher_component_matches=pairs, teacher_component_confidence=confidence)
        return output

    def pseudo_loss(self, output):
        source, target = output['source'], output['target']
        zero = (source['features'].sum() + target['features'].sum()) * 0
        if 'teacher_component_matches' in output:
            # Components associated under the frozen pose: geometric positives.
            pairs, confidence = output['teacher_component_matches'], output.get('teacher_component_confidence')
            if pairs is None or len(pairs) < self.config.get('pseudo_min_pairs', 3):
                return zero, zero.detach(), zero.detach()
            denominator = len(pairs)
        else:
            pairs, confidence = reliable_component_pairs(output, self.config)
            denominator = len(output['component_matches'])
        if not len(pairs):
            return zero, zero.detach(), zero.detach()
        source_features = F.normalize(source['feature_centers'], dim=-1)
        target_features = F.normalize(target['feature_centers'], dim=-1)
        a, b = pairs.unbind(-1)
        scores = source_features @ target_features.T / self.temperature
        radius = self.config.get('contrastive_exclusion_radius', .2)
        forward = spatial_infonce(scores[a], b, target['centers'], radius)
        backward = spatial_infonce(scores.T[b], a, source['centers'], radius)
        # Normalize by the candidate count, so low-confidence pseudo positives keep a small weight.
        loss = ((forward + backward) * confidence).sum() / (2 * max(1, denominator))
        fraction = scores.new_tensor(len(pairs) / max(1, len(output['component_matches'])))
        return loss, fraction, confidence.mean()

    def self_view_loss(self, output):
        source, target = output['source'], output['target']
        zero = (source['features'].sum() + target['features'].sum()) * 0
        if not bool(output.get('self_view', False)):
            return zero, zero.detach(), zero.detach(), zero.detach()
        pairs = output.get('self_view_pairs')
        if pairs is None:
            if len(source['features']) != len(target['features']):
                raise ValueError('Self-view contrast requires identities for unequal view lengths')
            ids = torch.arange(len(source['features']), device=source['features'].device)
            pairs = torch.stack((ids, ids), -1)
        if len(pairs) < 2:
            return zero, zero.detach(), zero.detach(), zero.detach()
        count = min(self.config.get('self_view_samples', 512), len(pairs))
        ids = torch.linspace(0, len(pairs) - 1, count, device=pairs.device).long()
        source_ids, target_ids = pairs[ids].unbind(-1)
        a, b = source['features'][source_ids].float(), target['features'][target_ids].float()
        temperature = self.config.get('self_view_temperature', self.temperature)
        scores = a @ b.T / temperature
        positive = torch.arange(count, device=scores.device)
        radius = self.config.get('self_view_exclusion_radius', .1)
        forward_scores, backward_scores = scores, scores.T
        source_candidates, target_candidates = source_ids, target_ids
        negative_budget = self.config.get('self_view_unmatched_samples', 0)
        if negative_budget and output.get('self_view_pairs') is not None:
            candidates = []
            for column, side in enumerate(('source', 'target')):
                unmatched = torch.ones(len(output[side]['features']), dtype=torch.bool, device=pairs.device)
                # Negatives exclude every shared identity.
                unmatched[pairs[:, column]] = False
                available = unmatched.nonzero(as_tuple=True)[0]
                chosen = torch.linspace(0, max(0, len(available) - 1), min(negative_budget, len(available)),
                                        device=pairs.device).long()
                candidates.append(available[chosen])
            source_negative, target_negative = candidates
            source_candidates = torch.cat((source_ids, source_negative))
            target_candidates = torch.cat((target_ids, target_negative))
            forward_scores = torch.cat((scores, a @ target['features'][target_negative].float().T / temperature), -1)
            backward_scores = torch.cat((scores.T, b @ source['features'][source_negative].float().T / temperature), -1)
        forward = spatial_infonce(forward_scores, positive, target['points'][target_candidates], radius)
        backward = spatial_infonce(backward_scores, positive, source['points'][source_candidates], radius)
        with torch.no_grad():
            nearest = forward_scores.argmax(-1)
            displacement = target['points'][target_candidates[nearest]] - target['points'][target_ids]
            repeatability = (displacement.square().sum(-1) <= radius ** 2).float().mean()
            positive_cosine = scores.diagonal().mean() * temperature
        return (forward.mean() + backward.mean()) / 2, scores.new_tensor(1.), repeatability, positive_cosine

    def self_view_overlap_loss(self, output):
        """Visibility objective for generated views."""
        zero = sum(output[side]['overlap'].sum() for side in ('source', 'target')) * 0
        pairs = output.get('self_view_pairs')
        if not bool(output.get('self_view', False)) or pairs is None:
            return zero
        visibility = output.get('self_view_visibility')
        if visibility is not None:
            lengths = [len(output[side]['overlap']) for side in ('source', 'target')]
            if visibility.ndim != 1 or len(visibility) != sum(lengths):
                raise ValueError('generated visibility needs one target per generated point')
            if not torch.isfinite(visibility).all() or not ((visibility >= 0) & (visibility <= 1)).all():
                raise ValueError('generated visibility targets must be finite probabilities')
            visible_targets = visibility.split(lengths)
        losses = []
        for column, side in enumerate(('source', 'target')):
            overlap = output[side]['overlap']
            if visibility is None:
                visible = torch.zeros_like(overlap)
                visible[pairs[:, column]] = 1
            else:
                visible = visible_targets[column].to(overlap)
            losses.append(F.binary_cross_entropy(overlap.clamp(1e-6, 1 - 1e-6), visible))
        return sum(losses) / 2

    def teacher_overlap_loss(self, output):
        """Overlap targets for real pairs from the frozen geometry-only teacher pose.

        A point is visible when, under the teacher transform, the other cloud has a
        point within `teacher_overlap_radius`. Generated views keep their exact
        visibility objective.
        """
        source, target = output['source'], output['target']
        zero = (source['overlap'].sum() + target['overlap'].sum()) * 0
        pose = output.get('teacher_pose')
        if (not self.config.get('w_teacher_overlap', 0.) or pose is None
                or not bool(output.get('pseudo_view', False)) or bool(output.get('self_view', False))):
            return zero
        radius = self.config.get('teacher_overlap_radius', self.config.get('overlap_radius', .0375))
        with torch.no_grad():
            pose = pose.to(source['points'].device).float()
            moved = source['points'].float() @ pose[:3, :3].T + pose[:3, 3]
            fixed = target['points'].float()
            visible = (_within(moved, fixed, radius), _within(fixed, moved, radius))
        losses = []
        for distribution, label in zip((source, target), visible):
            overlap = distribution['overlap'].clamp(1e-6, 1 - 1e-6)
            # Class-balanced, as low-overlap pairs have few visible points.
            positive = label.mean()
            weight = torch.where(label > .5, 1 - positive, positive)
            losses.append((weight * F.binary_cross_entropy(overlap, label, reduction='none')).mean())
        return sum(losses) / 2

    def pseudo_view_loss(self, output):
        """Frozen coordinate-only teacher pairs, kept distinct from generated IDs."""
        zero = sum(output[side]['features'].sum() for side in ('source', 'target')) * 0
        if not self.config.get('w_pseudo_view', 0.) or not bool(output.get('pseudo_view', False)):
            return zero, zero.detach()
        pairs = output.get('pseudo_view_pairs')
        if pairs is None or len(pairs) < 2:
            raise ValueError('An active geometry teacher needs at least two predicted point pairs')
        view = dict(output, self_view=True, self_view_pairs=pairs)
        loss, active, _, _ = self.self_view_loss(view)
        return loss, active

    def cross_loss(self, output):
        source, target = output['source'], output['target']
        zero = (source['features'].sum() + target['features'].sum()) * 0
        if not bool(output['pose_valid']):
            return zero
        pairs = output.get('pose_component_matches', output['component_matches'])
        pose = output['pose'].detach()
        aligned = source['points'] @ pose[:3, :3].T + pose[:3, 3]
        points = torch.cat((aligned, target['points']))
        a, b = pairs.unbind(-1)
        source_centers = source['centers'][a] @ pose[:3, :3].T + pose[:3, 3]
        centers = ((source_centers + target['centers'][b]) / 2).detach()
        source_features, target_features = source['feature_centers'][a], target['feature_centers'][b]
        common_features = (source_features + target_features) / 2
        common_embeddings = F.normalize(output['cluster_head'](common_features.float()), dim=-1)
        embeddings = torch.cat((source['embedding'], target['embedding']))
        posterior = output['posterior_head']
        neighbors, distances, valid = posterior.graph(points, centers)
        log_probability, _ = posterior(points, embeddings, centers, common_embeddings,
            neighbors, distances, valid, output['posterior_temperature'])
        feature_costs, support_chunks = [], []
        features = torch.cat((source['features'], target['features']))
        for start in range(0, len(points), self.config.get('posterior_chunk_size', 1024)):
            stop = start + self.config.get('posterior_chunk_size', 1024)
            local = neighbors[start:stop]
            with torch.no_grad():
                feature_costs.append((features[start:stop, None] - common_features[local]).square().sum(-1))
                is_source = torch.arange(start, min(stop, len(points)), device=points.device) < len(source['points'])
                opposite_centers = torch.where(is_source[:, None, None], target['centers'][b][local], source_centers[local])
                opposite_variance = torch.where(is_source[:, None], target['spatial_variance'][b][local], source['spatial_variance'][a][local])
                distance = (points[start:stop, None] - opposite_centers).square().sum(-1)
                admitted = valid[start:stop] & (distance <= posterior.radius ** 2)
                support_chunks.append((torch.exp(-distance / (2 * opposite_variance.clamp(min=.0025))) * admitted).max(-1).values)
        teacher, _ = local_teacher(points, centers, neighbors, points.new_ones(len(centers)),
            self.config.get('cross_transport_epsilon', .05), self.config.get('transport_iterations', 30),
            torch.cat(feature_costs), valid=valid)
        # Overlap support: proximity to matched components of the opposite cloud
        # under the estimated pose.
        support = torch.cat(support_chunks).detach()
        consistency = confidence_weighted_kl(log_probability, teacher, valid, support,
            self.config.get('teacher_confidence_floor', .1))
        overlap = torch.cat((source['overlap'], target['overlap']))
        overlap_consistency = F.binary_cross_entropy(overlap.clamp(1e-6, 1 - 1e-6), support)
        return consistency + self.config.get('estimated_overlap_weight', .1) * overlap_consistency

    def forward(self, output):
        output = self.frozen_pose(output)
        source, target = output['source'], output['target']
        self_source, residual_source = self.self_loss(source)
        self_target, residual_target = self.self_loss(target)
        self_consistency = (self_source + self_target) / 2
        zero = (source['features'].sum() + target['features'].sum()) * 0
        # Disabled objectives are skipped and report zero.
        cross_consistency = self.cross_loss(output) if self.config.get('w_cross_consistency', 1.) != 0 else zero
        local = (self.local_loss(source) + self.local_loss(target)) / 2
        if self.config.get('w_cross_pseudo', .5) != 0:
            cross_pseudo, pseudo_fraction, pseudo_confidence = self.pseudo_loss(output)
        else:
            cross_pseudo, pseudo_fraction, pseudo_confidence = zero, zero.detach(), zero.detach()
        view_loss, view_active, view_repeatability, view_cosine = self.self_view_loss(output)
        view_overlap = self.self_view_overlap_loss(output)
        teacher_overlap = self.teacher_overlap_loss(output)
        pseudo_view_loss, pseudo_view_active = self.pseudo_view_loss(output)
        moments = [feature_moments(d['features'], self.config.get('feature_regularization_points', 2048),
                   self.config.get('feature_std_floor', .5)) for d in (source, target)]
        variance = sum(item[0] for item in moments) / 2
        covariance = sum(item[1] for item in moments) / 2
        # A weak prior guards against the all-outlier stationary solution.
        overlap_prior = sum(F.relu(self.config.get('overlap_floor', .05) - d['overlap'].mean()).square()
                            for d in (source, target)) / 2
        self_consistency = self_consistency + self.config.get('overlap_prior_weight', .1) * overlap_prior
        loss = (self.config.get('w_self_consistency', 1.) * self_consistency
                + self.config.get('w_cross_consistency', 1.) * cross_consistency
                + self.config.get('w_local_contrastive', 1.) * local
                + self.config.get('w_cross_pseudo', .5) * cross_pseudo
                + self.config.get('w_feature_variance', .1) * variance
                + self.config.get('w_feature_covariance', .01) * covariance)
        loss = loss + self.config.get('w_self_view', .5) * view_loss
        loss = loss + self.config.get('w_self_view_overlap', 0.) * view_overlap
        loss = loss + self.config.get('w_teacher_overlap', 0.) * teacher_overlap
        loss = loss + self.config.get('w_pseudo_view', 0.) * pseudo_view_loss
        superpoint_loss = loss.new_zeros(())
        superpoint_coverage = superpoint_groups = superpoint_loss
        if self.config.get('w_superpoint_consistency', 0.) > 0:
            from lib.superpoints import consistency
            terms = [consistency(d, self.config) for d in (source, target)]
            superpoint_loss, superpoint_coverage, superpoint_groups = [sum(t[i] for t in terms) / 2 for i in range(3)]
            loss = loss + self.config['w_superpoint_consistency'] * superpoint_loss
        return dict(loss=loss, self_consistency=self_consistency, cross_consistency=cross_consistency,
            superpoint_consistency=superpoint_loss, superpoint_coverage=superpoint_coverage,
            superpoint_groups=superpoint_groups,
            local_contrastive=local, estimated_pose_valid=output['pose_valid'].float(),
            cross_pseudo=cross_pseudo, feature_variance=variance, feature_covariance=covariance,
            pseudo_match_fraction=pseudo_fraction, pseudo_match_confidence=pseudo_confidence,
            self_view_loss=view_loss, self_view_active=view_active, self_view_overlap=view_overlap,
            teacher_overlap=teacher_overlap, self_view_repeatability=view_repeatability, self_view_positive_cosine=view_cosine,
            pseudo_view_loss=pseudo_view_loss, pseudo_view_active=pseudo_view_active,
            local_coverage=(source['local_coverage'].float().mean() + target['local_coverage'].float().mean()) / 2,
            local_multiple_candidates=sum((d['neighbor_mask'].sum(-1) > 1).float().mean()
                                          for d in (source, target)) / 2,
            self_marginal_residual=(residual_source + residual_target) / 2)
