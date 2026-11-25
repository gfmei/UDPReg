"""Geometry-only superpoint labels with a bounded per-worker memory cache."""

from collections import OrderedDict

from lib.pointcloud import estimate_normals, radius_graph
from lib.utils import normal_redirect
from segmentator import segment_point


class SuperpointCache:
    def __init__(self, config):
        self.radius = config.get('superpoint_graph_radius', config.voxel_size)
        self.normal_radius = config.get('superpoint_normal_radius', .1)
        self.neighbors = config.get('superpoint_graph_neighbors', 24)
        self.threshold = config.get('superpoint_threshold', .005)
        self.minimum = config.get('superpoint_segment_min_points', 64)
        self.capacity = config.get('superpoint_cache_size', 64)
        if (self.radius <= 0 or self.normal_radius <= 0 or self.neighbors < 1 or
                self.threshold < 0 or self.minimum < 1 or self.capacity < 0):
            raise ValueError('Invalid superpoint segmentation or cache settings')
        self.cache = OrderedDict()

    def labels(self, key, points):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key].copy()
        normals = normal_redirect(points, estimate_normals(points, radius=self.normal_radius),
                                  view_point=points.mean(0))
        edges = radius_graph(points, self.radius, self.neighbors).T
        labels = segment_point(points, normals, edges, kThresh=self.threshold,
                               segMinVerts=self.minimum).numpy()
        if self.capacity:
            self.cache[key] = labels.copy()
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return labels.copy()
