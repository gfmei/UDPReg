"""Registration point sets restricted to predicted correspondence endpoints."""

import numpy as np


def matched_validation_clouds(source, target, matches):
    """Retain the exact predicted pairs and remap their endpoints to local IDs."""
    source, target, matches = map(np.asarray, (source, target, matches))
    if (source.ndim != 2 or source.shape[1] != 3 or target.ndim != 2 or target.shape[1] != 3
            or matches.ndim != 2 or matches.shape[1] != 2
            or not np.issubdtype(matches.dtype, np.integer)):
        raise ValueError('Expected Nx3 point clouds and integer Nx2 correspondences')
    if ((matches < 0).any() or (matches[:, 0] >= len(source)).any()
            or (matches[:, 1] >= len(target)).any()):
        raise ValueError('Correspondence endpoint is outside its point cloud')
    local = np.arange(len(matches), dtype=np.int32)
    return source[matches[:, 0]], target[matches[:, 1]], np.column_stack((local, local))


def select_correspondence_pose(source, target, matches, confidence, candidates, radius):
    """Select a pose by fixed predicted-pair support, weighted by confidence.

    Candidates can use different geometric validation sets. Scoring retains the
    same learned pair identities for every candidate and never introduces new
    nearest-neighbor pairs. Ties retain the first candidate.
    """
    a, b, _ = matched_validation_clouds(source, target, matches)
    weights, poses = np.asarray(confidence), np.asarray(candidates)
    if (weights.shape != (len(a),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isfinite(radius) or radius <= 0
            or poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses)
            or not np.isfinite(poses).all()):
        raise ValueError('Expected nonnegative pair confidence, finite poses and positive radius')
    scores = np.array([weights[np.linalg.norm(a @ pose[:3, :3].T + pose[:3, 3] - b, axis=1)
                              < radius].sum() for pose in poses])
    choice = int(scores.argmax())
    return poses[choice].copy(), choice, scores
