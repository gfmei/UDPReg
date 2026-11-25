"""Contiguous partial augmentations with identities created by the augmentation."""

import numpy as np


def partial_views(points, minimum=.45, maximum=.8, minimum_shared=32, overlap_range=None,
                  return_indices=False):
    if not 0 < minimum <= maximum <= 1:
        raise ValueError('Generated-view crop ratios must satisfy 0 < min <= max <= 1')
    count = len(points)
    if not count:
        raise ValueError('Cannot augment an empty cloud')
    if overlap_range is not None:
        return overlap_controlled_views(points, minimum, maximum, minimum_shared, overlap_range, return_indices)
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
            result = (points[views[0]].copy(), points[views[1]].copy(), pairs)
            return (*result, *views) if return_indices else result
    # A shared half-space guarantees usable identities even for unusually
    # disconnected fragments. No real registration labels are read.
    keep = max(required, int(np.ceil(maximum * count)))
    selected = np.argsort(centered[:, 0], kind='stable')[-keep:]
    pairs = np.column_stack((np.arange(keep), np.arange(keep))).astype(np.int64)
    result = (points[selected].copy(), points[selected].copy(), pairs)
    return (*result, selected, selected) if return_indices else result


def overlap_controlled_views(points, minimum, maximum, minimum_shared, overlap_range, return_indices=False):
    """Crop two projection intervals with a prescribed shared/smaller fraction.

    Counts scale with the parent cloud. Identities come from these intervals,
    before noise/rotation, and are never estimated from real pair annotations.
    Unlike rejection sampling, this cannot silently fall back to full overlap.
    """
    low, high = overlap_range
    if not 0 < low <= high <= 1:
        raise ValueError('Generated overlap ratios must satisfy 0 < min <= max <= 1')
    count = len(points)
    ratio = np.random.uniform(low, high)
    lower = max(int(np.ceil(minimum * count)), int(np.ceil(minimum_shared / ratio)))
    upper = min(int(np.floor(maximum * count)), int(np.floor(count / (2 - ratio))))
    if lower > upper:
        raise ValueError('Crop size/overlap bounds cannot retain the required shared identities')
    small = np.random.randint(lower, upper + 1)
    shared_count = max(minimum_shared, int(round(ratio * small)))
    large = np.random.randint(small, min(int(np.floor(maximum * count)), count - small + shared_count) + 1)
    union = small + large - shared_count
    start = np.random.randint(count - union + 1)
    direction = np.random.normal(size=3)
    direction /= max(np.linalg.norm(direction), 1e-12)
    ordered = np.argsort((points - points.mean(0)) @ direction, kind='stable')
    source = np.sort(ordered[start:start + small])
    target = np.sort(ordered[start + small - shared_count:start + union])
    if np.random.random() < .5:
        source, target = target, source
    _, a, b = np.intersect1d(source, target, assume_unique=True, return_indices=True)
    result = (points[source].copy(), points[target].copy(), np.column_stack((a, b)).astype(np.int64))
    return (*result, source, target) if return_indices else result
