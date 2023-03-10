"""PTv3-style Morton/Hilbert spatial orderings using integer PyTorch operations.

Uses the public Skilling Hilbert transform, with x/y transposition for the
alternate curves. No Pointcept package, custom CUDA kernels or bit expansions
of shape (N, 3, depth) are needed.
"""

import torch

ORDERS = ('z', 'z-trans', 'hilbert', 'hilbert-trans')


def _spread(value):
    value = value & 0x1fffff
    for shift, mask in ((32, 0x1f00000000ffff), (16, 0x1f0000ff0000ff),
                        (8, 0x100f00f00f00f00f), (4, 0x10c30c30c30c30c3),
                        (2, 0x1249249249249249)):
        value = (value | (value << shift)) & mask
    return value


@torch.no_grad()
def curve_codes(grid, depth=16, order='z', validate=True, active_depth=None):
    """Encode nonnegative integer coordinates (..., 3) into signed-safe int64 keys."""
    if order not in ORDERS or not isinstance(depth, int) or not 1 <= depth <= 21:
        raise ValueError('unsupported spatial order or serialization depth (expected 1..21)')
    if grid.shape[-1] != 3 or grid.is_floating_point():
        raise ValueError('grid coordinates must be integers of shape (..., 3)')
    if validate and (torch.any(grid < 0) or torch.any(grid >= 1 << depth)):
        raise ValueError('grid coordinates exceed serialization depth; increase depth or grid_size')
    if active_depth is not None and (not isinstance(active_depth, int) or not 1 <= active_depth <= depth):
        raise ValueError('active depth must be within the configured encoding depth')
    if validate and active_depth is not None and torch.any(grid >= 1 << active_depth):
        raise ValueError('coordinates exceed active encoding depth')
    xyz = grid.long()
    if order.endswith('-trans'):
        xyz = xyz[..., [1, 0, 2]]
    if order.startswith('hilbert'):
        xyz = xyz.clone()
        useful_depth = depth if active_depth is None else active_depth
        # A leading all-zero bit only cycles (x,y,z)->(z,x,y). Collapse those
        # passes while preserving the configured-depth Hilbert codes exactly.
        rotations = (depth - useful_depth) % 3
        if rotations:
            xyz = xyz[..., (2, 0, 1) if rotations == 1 else (1, 2, 0)].clone()
        for bit in range(useful_depth - 1, 0, -1):
            q, lower = 1 << bit, (1 << bit) - 1
            for axis in range(3):
                active = (xyz[..., axis] & q) != 0
                swap = (xyz[..., 0] ^ xyz[..., axis]) & lower
                swap = torch.where(active, torch.zeros_like(swap), swap)
                xyz[..., 0] ^= torch.where(active, lower, 0) ^ swap
                xyz[..., axis] ^= swap
        xyz[..., 1] ^= xyz[..., 0]
        xyz[..., 2] ^= xyz[..., 1]
        flip = torch.zeros_like(xyz[..., 0])
        for bit in range(useful_depth - 1, 0, -1):
            flip ^= torch.where((xyz[..., 2] & (1 << bit)) != 0, (1 << bit) - 1, 0)
        xyz ^= flip.unsqueeze(-1)
    return (_spread(xyz[..., 0]) << 2) | (_spread(xyz[..., 1]) << 1) | _spread(xyz[..., 2])


@torch.no_grad()
def serialize_points(points, grid_size=0.2, depth=16, orders=ORDERS):
    """Return per-cloud sort and inverse indices (B, curves, N).

    Call on CPU in the data loader to keep geometry preparation off the GPU.
    The same function also supports standalone CUDA model calls.
    """
    if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] == 0:
        raise ValueError('serialization requires nonempty (B, N, 3) point clouds')
    if not grid_size > 0 or not torch.isfinite(points).all():
        raise ValueError('grid size must be positive and coordinates must be finite')
    if not orders or any(order not in ORDERS for order in orders):
        raise ValueError(f'orders must be chosen from {ORDERS}')
    grid = torch.floor((points - points.amin(dim=1, keepdim=True)) / grid_size).long()
    if torch.any(grid >= 1 << depth):
        raise ValueError('cloud extent exceeds serialization depth; increase depth or grid_size')
    permutation = torch.stack([curve_codes(grid, depth, order, validate=False).argsort(dim=-1, stable=True)
                               for order in orders], dim=1)
    inverse = torch.empty_like(permutation)
    inverse.scatter_(-1, permutation, torch.arange(points.shape[1], device=points.device).expand_as(permutation))
    return permutation, inverse
