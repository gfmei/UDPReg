"""Partial views generated from a single point cloud."""

import numpy as np


def thin_views(source, target, pairs=None, keep_probability=.8, minimum_shared=32):
    """Randomly subsample two generated views and keep their shared point pairs."""
    if not 0 < keep_probability <= 1:
        raise ValueError('keep_probability must be in (0, 1]')
    if not len(source) or not len(target) or minimum_shared < 1:
        raise ValueError('generated views and minimum_shared must be nonempty/positive')
    if pairs is None:
        if len(source) != len(target):
            raise ValueError('unequal generated views require shared identities')
        pairs = np.column_stack((np.arange(len(source)), np.arange(len(target))))
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(pairs):
        raise ValueError('generated thinning requires shared identities')
    if keep_probability == 1:
        return source.copy(), target.copy(), pairs.copy(), np.arange(len(source)), np.arange(len(target))
    masks = [np.random.random(len(points)) < keep_probability for points in (source, target)]
    shared = masks[0][pairs[:, 0]] & masks[1][pairs[:, 1]]
    required = min(minimum_shared, len(pairs))
    if shared.sum() < required:
        missing = np.flatnonzero(~shared)
        added = np.random.choice(missing, required - int(shared.sum()), replace=False)
        masks[0][pairs[added, 0]] = True
        masks[1][pairs[added, 1]] = True
    kept = [np.flatnonzero(mask) for mask in masks]
    maps = [np.full(len(points), -1, dtype=np.int64) for points in (source, target)]
    for mapping, indices in zip(maps, kept):
        mapping[indices] = np.arange(len(indices))
    survived = masks[0][pairs[:, 0]] & masks[1][pairs[:, 1]]
    identities = np.column_stack((maps[0][pairs[survived, 0]], maps[1][pairs[survived, 1]]))
    return source[kept[0]].copy(), target[kept[1]].copy(), identities, kept[0], kept[1]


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
            selected = np.argpartition(projection, count - keep)[count - keep:]
            views.append(np.sort(selected))
        shared, source, target = np.intersect1d(*views, assume_unique=True, return_indices=True)
        if len(shared) >= required:
            pairs = np.column_stack((source, target)).astype(np.int64)
            result = (points[views[0]].copy(), points[views[1]].copy(), pairs)
            return (*result, *views) if return_indices else result
    keep = max(required, int(np.ceil(maximum * count)))
    selected = np.argsort(centered[:, 0], kind='stable')[-keep:]
    pairs = np.column_stack((np.arange(keep), np.arange(keep))).astype(np.int64)
    result = (points[selected].copy(), points[selected].copy(), pairs)
    return (*result, selected, selected) if return_indices else result


def overlap_controlled_views(points, minimum, maximum, minimum_shared, overlap_range, return_indices=False):
    """Crop two projection intervals with a prescribed overlap ratio."""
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
