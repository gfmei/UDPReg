"""Annotation-free FPFH/RANSAC proposals for an optional pose teacher.

FPFH uses auxiliary voxel clouds. UDPReg still encodes every input point.
Open3D is imported lazily, keeping it optional for ordinary training.
"""

import numpy as np
from scipy.spatial import cKDTree

from lib.pointcloud import as_numpy, voxel_downsample


def fpfh_pose(source, target, config):
    """Estimate source-to-target pose using geometry alone; reject weak fits."""
    voxel = config.get('fpfh_voxel_size', .05)
    minimum = config.get('fpfh_min_inliers', 6)
    fraction = config.get('fpfh_min_inlier_fraction', .1)
    iterations = config.get('fpfh_ransac_iterations', 50000)
    if voxel <= 0 or minimum < 3 or not 0 < fraction <= 1 or iterations < 1:
        raise ValueError('Invalid FPFH voxel size or RANSAC acceptance settings')
    identity = np.eye(4, dtype=np.float32)
    source, target = [np.asarray(as_numpy(points), dtype=np.float64) for points in (source, target)]
    if any(points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
           for points in (source, target)):
        raise ValueError('FPFH needs finite N x 3 point clouds')
    if min(len(source), len(target)) < minimum:
        return identity, False
    import open3d as o3d

    clouds, descriptors = [], []
    for points in (source, target):
        points = voxel_downsample(points, voxel, method='representative')
        if len(points) < minimum:
            return identity, False
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
        cloud.orient_normals_towards_camera_location(points.mean(0))
        features = np.asarray(o3d.pipelines.registration.compute_fpfh_feature(
            cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100)).data).T.copy()
        norm = np.linalg.norm(features, axis=1)
        valid = np.isfinite(features).all(1) & (norm > 1e-12)
        if valid.sum() < minimum:
            return identity, False
        features = features[valid] / norm[valid, None]
        clouds.append(cloud.select_by_index(np.flatnonzero(valid).tolist()))
        descriptors.append(features)
    a, b = descriptors
    _, nearest_b = cKDTree(b).query(a)
    _, nearest_a = cKDTree(a).query(b)
    source_ids = np.flatnonzero(nearest_a[nearest_b] == np.arange(len(a)))
    pairs = np.column_stack((source_ids, nearest_b[source_ids])).astype(np.int32)
    if len(pairs) < minimum:
        return identity, False
    radius = 1.5 * voxel
    o3d.utility.random.seed(config.get('fpfh_seed', 0))
    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        *clouds, o3d.utility.Vector2iVector(pairs), radius,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(.9),
         o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(radius)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(iterations, .999))
    pose = np.asarray(result.transformation)
    aligned = np.asarray(clouds[0].points)[pairs[:, 0]] @ pose[:3, :3].T + pose[:3, 3]
    residual = np.linalg.norm(aligned - np.asarray(clouds[1].points)[pairs[:, 1]], axis=1)
    inlier = residual <= radius
    if not np.isfinite(pose).all() or inlier.sum() < minimum or inlier.mean() < fraction:
        return identity, False
    centered = aligned[inlier] - aligned[inlier].mean(0)
    if np.linalg.svd(centered, compute_uv=False)[1] < 1e-6:
        return identity, False
    return pose.astype(np.float32), True


def matched_components(source, target, pose, radius):
    """Pair bounded component banks under a detached estimated pose."""
    import torch
    aligned = source @ pose[:3, :3].T + pose[:3, 3]
    distance = torch.cdist(aligned.float(), target.float())
    residual, column = distance.min(-1)
    row = torch.arange(len(source), device=source.device)
    keep = (distance.argmin(0)[column] == row) & (residual <= radius)
    return torch.stack((row[keep], column[keep]), -1), torch.exp(-residual[keep].square() / (2 * radius ** 2))
