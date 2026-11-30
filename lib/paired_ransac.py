"""RANSAC scored on fixed predicted correspondences, without geometry rematching."""

import numpy as np

from lib.ransac_validation import matched_validation_clouds


def _rigid_fit(source, target):
    source_mean, target_mean = source.mean(-2), target.mean(-2)
    a, b = source - source_mean[..., None, :], target - target_mean[..., None, :]
    u, singular, vh = np.linalg.svd(np.swapaxes(a, -1, -2) @ b)
    correction = np.broadcast_to(np.eye(3), u.shape).copy()
    correction[..., -1, -1] = np.linalg.det(np.swapaxes(vh, -1, -2) @ np.swapaxes(u, -1, -2))
    rotation = np.swapaxes(vh, -1, -2) @ correction @ np.swapaxes(u, -1, -2)
    translation = target_mean - (rotation @ source_mean[..., None]).squeeze(-1)
    return rotation, translation, singular


def paired_ransac(source, target, matches, seed=0, iterations=50000, radius=.05):
    """Use uniform triples and fixed-pair consensus, with up to three local refits.

    All requested triples are drawn. Edge-length checking rejects incompatible
    samples before fitting. Rank poses by inlier count, with truncated error as
    a tiebreaker. Local refits can only improve this score and never rematch
    points.
    """
    a, b, _ = matched_validation_clouds(source, target, matches)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (not isinstance(iterations, (int, np.integer)) or iterations < 1
            or not np.isfinite(radius) or radius <= 0
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Expected finite pairs, positive radius and positive integer iterations')
    pose = np.eye(4)
    if len(a) < 3:
        return pose
    sample = np.random.default_rng(seed).integers(len(a), size=(iterations, 3))
    x, y = a[sample], b[sample]
    source_edges = np.linalg.norm(x - x[:, [1, 2, 0]], axis=-1)
    target_edges = np.linalg.norm(y - y[:, [1, 2, 0]], axis=-1)
    shortest = np.minimum(source_edges, target_edges)
    longest = np.maximum(source_edges, target_edges)
    valid = ((shortest > .9 * longest) & (shortest > 1e-6)).all(-1)
    if not valid.any():
        return pose
    rotation, translation, singular = _rigid_fit(x[valid], y[valid])
    nondegenerate = singular[:, 1] > 1e-9
    rotation, translation = rotation[nondegenerate], translation[nondegenerate]
    best_count, best_cost = -1, float('inf')
    squared_radius = radius ** 2
    # Bound hypothesis-by-correspondence residual storage independently of the
    # number of drawn triples and full encoder input point counts.
    for start in range(0, len(rotation), 128):
        r, t = rotation[start:start + 128], translation[start:start + 128]
        residual = np.sum((a[None] @ np.swapaxes(r, -1, -2) + t[:, None] - b[None]) ** 2, axis=-1)
        counts = (residual < squared_radius).sum(-1)
        costs = np.minimum(residual, squared_radius).sum(-1)
        best = np.lexsort((costs, -counts))[0]
        if counts[best] > best_count or (counts[best] == best_count and costs[best] < best_cost):
            best_count, best_cost = int(counts[best]), float(costs[best])
            pose[:3, :3], pose[:3, 3] = r[best], t[best]
    for _ in range(3):
        residual = np.sum((a @ pose[:3, :3].T + pose[:3, 3] - b) ** 2, axis=-1)
        keep = residual < squared_radius
        if keep.sum() < 3:
            break
        r, t, singular = _rigid_fit(a[keep], b[keep])
        if singular[1] <= 1e-9:
            break
        residual = np.sum((a @ r.T + t - b) ** 2, axis=-1)
        count, cost = int((residual < squared_radius).sum()), float(np.minimum(residual, squared_radius).sum())
        if count > best_count or (count == best_count and cost < best_cost):
            pose[:3, :3], pose[:3, 3] = r, t
            best_count, best_cost = count, cost
        else:
            break
    return pose
