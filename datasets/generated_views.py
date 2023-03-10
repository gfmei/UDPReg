"""Contiguous partial augmentations with identities created by the augmentation."""

import numpy as np


def partial_views(points, minimum=.45, maximum=.8, minimum_shared=32):
    if not 0 < minimum <= maximum <= 1:
        raise ValueError('Generated-view crop ratios must satisfy 0 < min <= max <= 1')
    count = len(points)
    if not count:
        raise ValueError('Cannot augment an empty cloud')
    centered = points - points.mean(0)
    required = min(minimum_shared, count)
    for _ in range(8):
        views = []
        for _ in range(2):
            direction = np.random.normal(size=3)
            direction /= max(np.linalg.norm(direction), 1e-12)
            keep = max(required, int(np.ceil(np.random.uniform(minimum, maximum) * count)))
            projection = centered @ direction
            # Half-space selection preserves spatial neighborhoods, rather
            # than imposing a global fixed point-count budget.
            selected = np.argpartition(projection, count - keep)[count - keep:]
            views.append(np.sort(selected))
        shared, source, target = np.intersect1d(*views, assume_unique=True, return_indices=True)
        if len(shared) >= required:
            pairs = np.column_stack((source, target)).astype(np.int64)
            return points[views[0]].copy(), points[views[1]].copy(), pairs
    # A shared half-space guarantees usable identities even for unusually
    # disconnected fragments. No real registration labels are read.
    keep = max(required, int(np.ceil(maximum * count)))
    selected = np.argsort(centered[:, 0], kind='stable')[-keep:]
    pairs = np.column_stack((np.arange(keep), np.arange(keep))).astype(np.int64)
    return points[selected].copy(), points[selected].copy(), pairs
