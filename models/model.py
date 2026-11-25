"""Unsupervised UDPReg: learned sparse posteriors in geometry/feature space.

The method follows the UDPReg probabilistic consistency framework. No real
pose, overlap annotation or correspondence annotation enters this module.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from models import build_model
from models.local_posterior import LocalPosterior
from lib.pose_teacher import consensus_pose
from lib.probabilistic import (component_matches, estimate_pose, gaussian_transport,
                               partial_transport, posterior_distribution, symmetric_component_matches)


class UDPReg(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        if config.get('pose_teacher', 'least_squares') not in ('least_squares', 'consensus', 'fpfh'):
            raise ValueError('pose_teacher must be least_squares, consensus or fpfh')
        if (config.get('pose_min_inliers', 6) < 3 or config.get('pose_hypotheses', 8) < 1 or
                config.get('pose_refinement_steps', 3) < 1 or config.get('estimated_pose_radius', .3) <= 0 or
                not 0 < config.get('pose_min_inlier_fraction', .3) <= 1):
            raise ValueError('Invalid geometric consensus teacher settings')
        self.encoder = build_model(config)
        width = config.get('cluster_hidden_dim', 128)
        if width < 1 or config.get('n_clu', 128) < 2:
            raise ValueError('cluster width must be positive and n_clu must include at least one component plus the outlier')
        # Prototype-conditioned local classification makes component labels
        # permutation-equivariant while storing only k posterior edges/point.
        self.cluster = nn.Sequential(nn.Linear(config.final_feats_dim, width), nn.LayerNorm(width),
            nn.LeakyReLU(.2), nn.Linear(width, width), nn.LayerNorm(width))
        self.posterior = LocalPosterior(width, config)
        self.log_posterior_temperature = nn.Parameter(torch.tensor(math.log(config.get('posterior_temperature', .2))))

    def encode(self, batch):
        # Enforce the boundary for direct inference as well as Trainer calls.
        # Generated-view identity is a loss target, never an encoder input.
        inputs = {key:value for key,value in batch.items()
                  if key not in ('rot', 'trans', 'correspondences') and not key.startswith('self_view')}
        return self.encoder(inputs)

    def forward(self, batch):
        features, overlap, _ = self.encode(batch)
        with torch.cuda.amp.autocast(enabled=False):
            features = F.normalize(features.float(), dim=-1)
            overlap = overlap.float() * (1 - 2e-5) + 1e-5
            embedding = F.normalize(self.cluster(features), dim=-1)
            temperature = self.log_posterior_temperature.exp().clamp(.03, 1.)
            split = int(batch['stack_lengths'][0][0])
            points = batch['points'][0].float()
            source = posterior_distribution(points[:split], features[:split], overlap[:split],
                                             embedding[:split], temperature, self.config, self.posterior)
            target = posterior_distribution(points[split:], features[split:], overlap[split:],
                                             embedding[split:], temperature, self.config, self.posterior)
            # Matching and pose form the stopped-gradient teacher. Learning
            # gradients pass through predicted posteriors and pooled features.
            with torch.no_grad():
                transport = gaussian_transport(source, target, self.config)
                pairs, confidence = component_matches(transport, self.config.get('component_match_threshold', .1),
                                                       self.config.get('max_component_matches', 128))
                pose_pairs, pose_confidence = pairs, confidence
                if self.config.get('pose_teacher', 'least_squares') == 'fpfh':
                    from lib.fpfh import fpfh_pose, matched_components
                    estimate, accepted = fpfh_pose(source['points'], target['points'], self.config)
                    pose = torch.as_tensor(estimate, device=points.device, dtype=torch.float32)
                    pose_pairs, pose_confidence = matched_components(source['centers'], target['centers'],
                        pose, self.config.get('estimated_pose_radius', .3))
                    active = (source['mass'][pose_pairs[:, 0]] > 1e-8) & (target['mass'][pose_pairs[:, 1]] > 1e-8)
                    pose_pairs, pose_confidence = pose_pairs[active], pose_confidence[active]
                    valid = points.new_tensor(accepted and len(pose_pairs) >= 3, dtype=torch.bool)
                    if not accepted:
                        pose_pairs, pose_confidence = pose_pairs[:0], pose_confidence[:0]
                elif self.config.get('pose_teacher', 'least_squares') == 'consensus':
                    pose, valid, pose_pairs, pose_confidence = consensus_pose(
                        source['centers'], target['centers'], pairs, confidence, self.config)
                else:
                    pose, valid = estimate_pose(source['centers'], target['centers'], pairs, confidence,
                                                self.config.get('estimated_pose_radius', .3))
        return dict(source=source, target=target, component_transport=transport,
            component_matches=pairs, component_confidence=confidence, pose=pose, pose_valid=valid,
            pose_component_matches=pose_pairs, pose_component_confidence=pose_confidence,
            posterior_temperature=temperature, cluster_head=self.cluster, posterior_head=self.posterior,
            features=features, overlap=overlap)

    @staticmethod
    def _patches(distribution, patch_size):
        with torch.no_grad():
            points, centers = distribution['points'], distribution['centers']
            neighbors = distribution['neighbors']
            distance = (points[:, None] - centers[neighbors]).square().sum(-1)
            distance = distance.masked_fill(~distribution['neighbor_mask'], float('inf'))
            slot = distance.argmin(-1)
            labels = neighbors.gather(1, slot[:, None])[:, 0]
            probability = distribution['probability'].gather(1, slot[:, None])[:, 0]
            score = distribution['overlap'] * probability
            ranked = score.argsort(descending=True, stable=True)
            ranked = ranked[distribution['local_coverage'][ranked]]
            ranked = ranked[labels[ranked].argsort(stable=True)]
            counts = torch.bincount(labels[ranked], minlength=len(centers))
            starts = counts.cumsum(0) - counts
            positions = torch.arange(len(ranked), device=points.device) - starts[labels[ranked]]
            keep = positions < patch_size
            indices = torch.zeros((len(centers), patch_size), device=points.device, dtype=torch.long)
            mask = torch.zeros_like(indices, dtype=torch.bool)
            indices[labels[ranked[keep]], positions[keep]] = ranked[keep]
            mask[labels[ranked[keep]], positions[keep]] = True
            weight = score[indices] * mask
        return indices, mask, weight

    @torch.no_grad()
    def point_correspondences(self, output):
        """Distribution-level matching followed by bounded patch-level OT.

        This follows UDPReg's coarse-to-fine readout. Evaluation can pass the
        resulting pairs to OCFNet's correspondence-based RANSAC criterion.
        """
        source, target = output['source'], output['target']
        patch_size = self.config.get('registration_patch_size', 64)
        source_index, source_mask, source_weight = self._patches(source, patch_size)
        target_index, target_mask, target_weight = self._patches(target, patch_size)
        pairs = output['component_matches']
        component_confidence = output['component_confidence']
        readout = self.config.get('registration_readout','legacy')
        if readout not in ('legacy','conditional'):
            raise ValueError('registration_readout must be legacy or conditional')
        if readout == 'conditional':
            transport=gaussian_transport(source,target,self.config,normalize_inliers=True)
            pairs,component_confidence=symmetric_component_matches(transport,
                self.config.get('component_match_threshold',.1),self.config.get('max_component_matches',128))
        device = source['points'].device
        empty = (torch.empty((0, 2), dtype=torch.long, device=device), source['points'].new_empty(0))
        if not len(pairs):
            return empty
        a, b = pairs.unbind(-1)
        valid = source_mask[a].any(-1) & target_mask[b].any(-1)
        a, b = a[valid], b[valid]
        if not len(a):
            return empty
        si, ti = source_index[a], target_index[b]
        sm, tm = source_mask[a], target_mask[b]
        sf, tf = source['features'][si], target['features'][ti]
        cost = (2 - 2 * torch.einsum('bnd,bmd->bnm', sf, tf)).clamp(min=0)
        cost = cost.masked_fill(~(sm[:, :, None] & tm[:, None, :]), 1e4)
        sw,tw=source_weight[a],target_weight[b]
        if readout == 'conditional':
            sw=sw/sw.sum(-1,keepdim=True).clamp(min=1e-12)
            tw=tw/tw.sum(-1,keepdim=True).clamp(min=1e-12)
        plan = partial_transport(cost, sw, tw,
            self.config.get('fine_bin_cost', .5), self.config.get('fine_transport_epsilon', .05),
            self.config.get('transport_iterations', 30))
        real = plan[:, :-1, :-1]
        if readout == 'conditional':
            row_mass=plan[:,:-1].sum(-1,keepdim=True)
            col_mass=plan[:,:,:-1].sum(-2,keepdim=True)
            match_score=real/(row_mass*col_mass).sqrt().clamp(min=1e-12)
        else:
            match_score=real
        confidence, column = match_score.max(-1)
        row = torch.arange(patch_size, device=device)[None]
        mutual = match_score.argmax(-2).gather(-1, column) == row
        keep = mutual & sm & tm.gather(-1, column)
        if readout == 'conditional':
            keep &= confidence >= self.config.get('fine_confidence_threshold',.05)
        else:
            keep &= confidence > plan[:, :-1, -1]
            keep &= confidence > plan[:, -1, :-1].gather(-1, column)
        matches = torch.stack((si[keep], ti.gather(-1, column)[keep]), dim=-1)
        scores = (confidence * component_confidence[valid, None])[keep]
        if not len(matches):
            return empty
        keys = matches[:, 0] * len(target['points']) + matches[:, 1]
        order = keys.argsort(stable=True)
        unique = torch.ones(len(order), device=device, dtype=torch.bool)
        unique[1:] = keys[order[1:]] != keys[order[:-1]]
        return matches[order[unique]], scores[order[unique]]
