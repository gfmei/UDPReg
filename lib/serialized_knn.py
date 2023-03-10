"""Bounded candidate kNN from multiple Morton/Hilbert curves, without N*M distances."""

import torch

from models.serialization import ORDERS, curve_codes


class SerializedKNN:
    """Cache query codes; find reference candidates around each curve insertion rank.

    Neighbor selection is approximate unless candidates cover every reference.
    Distances and top-k ranking within the candidate set are exact. All curves
    use the same coordinate origin and resolution for queries and references.
    """
    def __init__(self, queries, grid_size=0.05, depth=16, orders=ORDERS, chunk_size=4096):
        if queries.ndim != 3 or queries.shape[-1] != 3 or queries.shape[1] == 0:
            raise ValueError('queries must have nonempty shape (B, N, 3)')
        if not grid_size > 0 or chunk_size < 1 or not orders:
            raise ValueError('grid size, chunk size and spatial orders must be valid')
        self.queries, self.grid_size, self.depth = queries, grid_size, depth
        self.orders, self.chunk_size = tuple(orders), chunk_size
        self.origin = queries.detach().amin(dim=1, keepdim=True)
        grid = self._grid(queries.detach())
        maximum = int(grid.max())
        if maximum >= 1 << depth or torch.any(grid < 0):
            raise ValueError('query coordinates exceed serialization depth')
        self.query_depth = min(depth, max(1, maximum.bit_length()))
        self.query_codes = [curve_codes(grid, depth, order, validate=False, active_depth=self.query_depth)
                            for order in self.orders]

    def _grid(self, points):
        return torch.floor((points - self.origin) / self.grid_size).long()

    @torch.no_grad()
    def __call__(self, references, k=8, window=8, exclude_self=False):
        if references.ndim != 3 or references.shape[0] != self.queries.shape[0] or references.shape[-1] != 3:
            raise ValueError('references must have shape (B, M, 3) matching queries')
        b, n, _ = self.queries.shape
        m = references.shape[1]
        if not m or k < 1 or window < 1:
            raise ValueError('references, k and candidate window must be nonempty/positive')
        if exclude_self and n != m:
            raise ValueError('self exclusion requires matching query/reference lengths')
        k = min(k, m)
        window = max(window, k - 1)
        reference_grid = self._grid(references.detach()).clamp(min=0)
        maximum = int(reference_grid.max())
        if maximum >= 1 << self.depth:
            raise ValueError('reference centers must stay within the query serialization grid')
        active_depth = min(self.depth, max(1, maximum.bit_length()))
        reference_codes = [curve_codes(reference_grid, self.depth, order, validate=False,
                                      active_depth=active_depth).sort(dim=-1, stable=True)
                           for order in self.orders]
        neighbor_chunks, distance_chunks = [], []
        batch = torch.arange(b, device=references.device)[:, None, None]
        offsets = torch.arange(-window, window + 1, device=references.device)
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            candidates = []
            for query_codes, (sorted_codes, permutation) in zip(self.query_codes, reference_codes):
                rank = torch.searchsorted(sorted_codes.contiguous(), query_codes[:, start:stop].contiguous())
                locations = (rank[..., None] + offsets).clamp(0, m - 1)
                candidates.append(permutation.gather(1, locations.reshape(b, -1)).reshape_as(locations))
            candidates = torch.cat(candidates, dim=-1).sort(dim=-1).values
            duplicate = torch.zeros_like(candidates, dtype=torch.bool)
            duplicate[..., 1:] = candidates[..., 1:] == candidates[..., :-1]
            if exclude_self:
                duplicate |= candidates == torch.arange(start, stop, device=candidates.device)[None, :, None]
            delta = references[batch, candidates] - self.queries[:, start:stop, None]
            distance = delta.float().square().sum(-1).masked_fill(duplicate, float('inf'))
            take = min(k, candidates.shape[-1])
            selected_dist, position = distance.topk(take, dim=-1, largest=False, sorted=True)
            selected = candidates.gather(-1, position)
            if take < k:
                selected = torch.nn.functional.pad(selected, (0, k - take), value=m)
                selected_dist = torch.nn.functional.pad(selected_dist, (0, k - take), value=float('inf'))
            selected = selected.masked_fill(~torch.isfinite(selected_dist), m)
            neighbor_chunks.append(selected)
            distance_chunks.append(selected_dist)
        return torch.cat(neighbor_chunks, dim=1), torch.cat(distance_chunks, dim=1)
