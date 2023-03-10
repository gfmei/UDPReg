"""Registration errors in meters/degrees and the 3DMatch information-matrix protocol."""

import numpy as np
from scipy.spatial.transform import Rotation


def redwood_error_squared(delta, information):
    quaternion = Rotation.from_matrix(np.asarray(delta)[:3, :3]).as_quat()
    if quaternion[3] < 0:
        quaternion = -quaternion
    residual = np.concatenate((np.asarray(delta)[:3, 3], quaternion[:3]))
    information = np.asarray(information)
    if information.shape != (6, 6) or not np.isfinite(information).all() or information[0, 0] < 0:
        raise ValueError('expected a nonnegative finite 6x6 registration information matrix')
    if information[0, 0] == 0:
        # The released 3DLoMatch ground truth contains one all-zero matrix.
        # It provides no support for a successful registration under this metric.
        return float('inf')
    return float(residual @ information @ residual / information[0, 0])


def pose_errors(prediction, ground_truth):
    rotation = np.asarray(ground_truth)[:3, :3].T @ np.asarray(prediction)[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    translation = np.linalg.norm(np.asarray(prediction)[:3, 3] - np.asarray(ground_truth)[:3, 3])
    return float(angle), float(translation)
