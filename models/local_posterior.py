"""Radius-restricted point/component posteriors with optional relative 3D RoPE."""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lib.serialized_knn import SerializedKNN
from lib.prototype_knn import prototype_knn
from models.serialized_attention import InterleavedRoPE3D


class LocalPosterior(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        self.mode = config.get('gmm_posterior', 'local_rope')
        self.radius = config.get('gmm_radius', .4)
        self.sigma = config.get('gmm_spatial_sigma', self.radius / 2)
        self.chunk_size = config.get('posterior_chunk_size', 1024)
        self.k = config.get('gmm_knn_k', 8)
        self.window = config.get('gmm_candidate_window', 32)
        self.grid_size = config.get('gmm_grid_size', .02)
        self.neighbor_backend = config.get('gmm_neighbor_backend', 'auto')
        self.exact_max_centers = config.get('gmm_exact_max_centers', 256)
        self.distance_chunk_size = config.get('gmm_distance_chunk_size', 2048)
        if self.neighbor_backend not in ('auto', 'multicurve', 'exact'):
            raise ValueError('gmm_neighbor_backend must be auto, multicurve or exact')
        if self.mode not in ('local', 'local_rope'):
            raise ValueError('gmm_posterior must be local or local_rope')
        if (not math.isfinite(self.radius) or self.radius <= 0 or
                not math.isfinite(self.sigma) or self.sigma <= 0 or
                min(self.chunk_size, self.k, self.window, self.exact_max_centers, self.distance_chunk_size) < 1):
            raise ValueError('Local posterior needs positive finite radius/sigma and positive chunk/k/window')
        self.rope = InterleavedRoPE3D(width, config.get('gmm_rope_base', 10000.),
                                     config.get('gmm_rope_scale', self.radius / 2))

    @torch.no_grad()
    def graph(self, points, anchors):
        if self.neighbor_backend == 'exact' or (self.neighbor_backend == 'auto' and len(anchors) <= self.exact_max_centers):
            neighbors, distance = prototype_knn(points, anchors, self.k, self.distance_chunk_size)
        else:
            lookup = SerializedKNN(points[None].detach(), self.grid_size)
            neighbors, distance = lookup(anchors[None].detach(), k=min(self.k, len(anchors)), window=self.window)
            neighbors, distance = neighbors[0], distance[0]
        valid = (neighbors < len(anchors)) & torch.isfinite(distance) & (distance <= self.radius ** 2)
        return neighbors.clamp(max=len(anchors) - 1), distance, valid

    def _logits(self, query, prototypes, positions, neighbors, distance, valid, temperature):
        if self.mode == 'local_rope':
            query = self.rope(query[None, None], positions[None])[0, 0]
        scores = (query[:, None].float() * prototypes[neighbors].float()).sum(-1) / temperature
        scores = scores - distance / (2 * self.sigma ** 2)
        # Empty rows have no inlier posterior. Keep their intermediate softmax
        # finite, then remove every masked edge from both values and gradients.
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        scores = torch.where(valid.any(-1, keepdim=True), scores, torch.zeros_like(scores))
        return scores.log_softmax(-1).masked_fill(~valid, 0)

    def forward(self, points, embeddings, anchors, prototypes, neighbors, distance, valid, temperature):
        # A shared origin controls numerical range. Rotating both Q and K
        # gives a dot product depending on anchor-minus-point displacement.
        # Rotate the small prototype set once, rather than in every chunk.
        positions = points
        if self.mode == 'local_rope':
            origin = anchors.detach().mean(0)
            positions = points - origin
            prototypes = self.rope(prototypes[None, None], (anchors - origin)[None])[0, 0]
        chunks = []
        for start in range(0, len(points), self.chunk_size):
            stop = start + self.chunk_size
            args = (embeddings[start:stop], prototypes, positions[start:stop],
                    neighbors[start:stop], distance[start:stop], valid[start:stop], temperature)
            if torch.is_grad_enabled() and (embeddings.requires_grad or prototypes.requires_grad):
                chunks.append(checkpoint(self._logits, *args, use_reentrant=False))
            else:
                chunks.append(self._logits(*args))
        log_probability = torch.cat(chunks)
        # log_probability is defined only on valid edges; zeros elsewhere are
        # neutral placeholders for masked cross-entropy, not log(1) assignments.
        probability = log_probability.exp() * valid
        return log_probability, probability
