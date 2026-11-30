"""Bounded global nearest-neighbor matching of learned point descriptors."""

import numpy as np
import torch


@torch.no_grad()
def descriptor_correspondences(source, target, keypoints=5000, seed=17, mutual=True, chunk_size=512):
    """Global descriptor matching with bounded keypoint and similarity storage.

    Sampling happens after encoding. Confidence is the nearest/second nearest
    squared descriptor-distance ratio, expressed with larger = better.
    """
    if keypoints < 1 or chunk_size < 1:
        raise ValueError('keypoints and chunk_size must be positive')
    rng = np.random.default_rng(seed)
    indices = []
    for side in (source, target):
        count = len(side['features'])
        if count != len(side['points']):
            raise ValueError('features and points must have equal lengths')
        chosen = rng.choice(count, min(keypoints, count), replace=False)
        indices.append(torch.as_tensor(chosen, device=side['features'].device))
    a, b = indices
    device = source['features'].device
    if not len(a) or not len(b):
        return torch.empty((0, 2), dtype=torch.long, device=device), source['features'].new_empty(0)
    fa = torch.nn.functional.normalize(source['features'][a].float(), dim=-1)
    fb = torch.nn.functional.normalize(target['features'][b].float(), dim=-1)
    columns, scores = [], []
    reverse_score = fa.new_full((len(b),), -float('inf'))
    reverse_index = torch.zeros(len(b), device=device, dtype=torch.long)
    for start in range(0, len(a), chunk_size):
        similarity = fa[start:start + chunk_size] @ fb.T
        values, nearest = similarity.topk(min(2, len(b)), dim=-1)
        columns.append(nearest[:, 0])
        if len(b) > 1:
            ratio = (1 - values[:, 0]).clamp(min=0) / (1 - values[:, 1]).clamp(min=1e-6)
            scores.append((1 - ratio).clamp(0, 1))
        else:
            scores.append(torch.ones_like(values[:, 0]))
        best, row = similarity.max(dim=0)
        update = best > reverse_score
        reverse_score = torch.maximum(reverse_score, best)
        reverse_index[update] = row[update] + start
    column, confidence = torch.cat(columns), torch.cat(scores)
    rows = torch.arange(len(a), device=device)
    keep = reverse_index[column] == rows if mutual else torch.ones_like(rows, dtype=torch.bool)
    return torch.stack((a[keep], b[column[keep]]), dim=-1), confidence[keep]
