"""Check segmentation under a joint rigid rotation of points and normals."""

import unittest

import torch

from segmentator import segment_point


class EquivarianceTests(unittest.TestCase):
    def test_joint_rigid_rotation(self):
        points = torch.tensor([[0., 0, 0], [1., 0, 0], [2., 0, 0], [3., 0, 0]])
        normals = torch.tensor([[0., 0, 1], [0., 0, 1], [0., 1, 0], [0., 1, 0]])
        edges = torch.tensor([[0, 1], [1, 2], [2, 3]])
        rotation = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
        before = segment_point(points, normals, edges, segMinVerts=1)
        after = segment_point(points @ rotation, normals @ rotation, edges, segMinVerts=1)
        torch.testing.assert_close(before[:, None] == before[None], after[:, None] == after[None])


if __name__ == '__main__':
    unittest.main()
