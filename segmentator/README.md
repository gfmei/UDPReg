# Point-cloud and mesh segmentation

The implementation is Python/NumPy and returns compact CPU int64 labels through the existing API. It implements the normal-based Felzenszwalb graph algorithm used by ScanNet, including convexity weights and merging of small connected components. No native extension build, Numba or torch-cluster installation is needed.

```python
import torch
from lib.pointcloud import radius_graph
from segmentator import segment_point, segment_mesh, compute_vn

# vertices and normals: (N, 3); edges: (E, 2)
edges = radius_graph(vertices, radius=0.04, max_num_neighbors=32).T
labels = segment_point(vertices, normals, edges, kThresh=0.005, segMinVerts=64)

# Triangle faces: (F, 3)
mesh_labels = segment_mesh(vertices, faces)
```

The minimum segment size can only be enforced along supplied graph edges. Isolated/disconnected components remain separate. Degenerate triangles and duplicate point coordinates are handled without NaNs.

`compute_vn(mesh)` accepts an object exposing NumPy-compatible `vertices` and `faces`. It averages unit face normals and ignores degenerate faces.

```bash
python -m unittest segmentator.test_equivariance -v
```

The original segmentation algorithm was adapted from [ScanNet](https://github.com/ScanNet/ScanNet/tree/master/Segmentator).
