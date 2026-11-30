"""Rigid pose refinement using only the supplied predicted correspondences."""

import numpy as np


def refit_correspondence_pose(source, target, matches, pose, distance=.05, steps=5):
    """Refit current inliers, accepting only an improved correspondence fit.

    The correspondence set stays fixed. A fit requires six inliers with at least
    two spatial dimensions.
    """
    source, target = (np.asarray(x, dtype=np.float64) for x in (source, target))
    matches, current = np.asarray(matches), np.array(pose, dtype=np.float64, copy=True)
    if (source.ndim != 2 or source.shape[1] != 3 or target.ndim != 2 or target.shape[1] != 3
            or current.shape != (4, 4) or not np.isfinite(current).all()):
        raise ValueError('Refitting requires Nx3 point arrays and a finite 4x4 pose')
    if matches.ndim != 2 or matches.shape[1] != 2 or not np.issubdtype(matches.dtype, np.integer):
        raise ValueError('Predicted correspondences must be an integer Nx2 array')
    if not np.isfinite(distance) or distance <= 0 or not isinstance(steps, int) or steps < 1:
        raise ValueError('Refit distance and iteration count must be positive')
    if (matches < 0).any() or (matches[:, 0] >= len(source)).any() or (matches[:, 1] >= len(target)).any():
        raise ValueError('Predicted correspondence index is outside its point cloud')
    a, b = source[matches[:, 0]], target[matches[:, 1]]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Matched coordinates must be finite')
    if len(matches) < 6:
        return current

    def objective(candidate):
        residual = np.linalg.norm(a @ candidate[:3, :3].T + candidate[:3, 3] - b, axis=1)
        keep = residual < distance
        return (int(keep.sum()), -float(np.minimum(residual, distance).mean())), keep

    for _ in range(steps):
        previous, keep = objective(current)
        if keep.sum() < 6:
            break
        center_a, center_b = a[keep].mean(0), b[keep].mean(0)
        u, singular, vh = np.linalg.svd((a[keep] - center_a).T @ (b[keep] - center_b))
        if singular[1] < 1e-8:
            break
        sign = np.eye(3)
        sign[2, 2] = np.linalg.det(vh.T @ u.T)
        rotation = vh.T @ sign @ u.T
        candidate = np.eye(4)
        candidate[:3, :3], candidate[:3, 3] = rotation, center_b - center_a @ rotation.T
        updated, _ = objective(candidate)
        if updated < previous:
            break
        current = candidate
    return current
