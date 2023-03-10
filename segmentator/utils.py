import numpy as np


def compute_vn_kernel(vertices, faces):
    """Average unit face normals at vertices; ignore degenerate triangles."""
    vertices, faces = np.asarray(vertices), np.asarray(faces, dtype=np.int64)
    normals = np.zeros((len(vertices), 3), dtype=np.float32)
    counts = np.zeros(len(vertices), dtype=np.int64)
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_normals = np.divide(face_normals, lengths, out=np.zeros_like(face_normals), where=lengths > 0)
    for col in range(3):
        np.add.at(normals, faces[:, col], face_normals)
        np.add.at(counts, faces[:, col], (lengths[:, 0] > 0).astype(np.int64))
    return normals / counts.clip(min=1)[:, None]


def compute_vn(mesh):
    """Compute averaged vertex normals for a mesh exposing vertices and faces."""
    return compute_vn_kernel(mesh.vertices, mesh.faces)
