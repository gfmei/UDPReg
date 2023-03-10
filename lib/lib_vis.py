import open3d as o3d

from common.colors import SCANNET_COLOR_MAP_200
import numpy as np


def creat_labeled_point_cloud(points, labels, name=None):
    """
    Creates a point cloud where each point is colored based on its label, and saves it to a .ply file.

    Parameters:
    - points: NumPy array of shape (N, 3) representing the point cloud.
    - labels: NumPy array of shape (N,) containing integer labels for each point.
    - name: String representing the base filename for the output .ply file.
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Map labels to colors using the predefined color map
    # Normalize RGB values to [0, 1] range as expected by Open3D
    colors = np.array([SCANNET_COLOR_MAP_200.get(label, (0., 0., 0.)) for label in labels]) / 255.0
    pcd.colors = o3d.utility.Vector3dVector(colors)
    # o3d.visualization.draw_geometries([pcd])

    # Save the colored point cloud to a .ply file
    o3d.io.write_point_cloud(f'{name}.ply', pcd)