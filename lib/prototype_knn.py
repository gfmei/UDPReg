"""Exact kNN for small prototype banks with a bounded distance tile."""

import torch


@torch.no_grad()
def prototype_knn(queries, references, k=8, chunk_size=2048):
    if (queries.ndim != 2 or references.ndim != 2 or queries.shape[-1] != 3 or
            references.shape[-1] != 3 or not len(queries) or not len(references)):
        raise ValueError('Expected nonempty query/reference arrays with shape (N, 3)')
    if k < 1 or chunk_size < 1 or queries.device != references.device:
        raise ValueError('k/chunk size must be positive and coordinate devices must match')
    dtype = torch.float64 if queries.dtype == torch.float64 else torch.float32
    references = references.to(dtype)
    k = min(k, len(references))
    indices, distances = [], []
    for block in queries.split(chunk_size):
        # Only chunk_size * num_prototypes distances exist at once. The
        # retained result is N*k; no N*N or complete N*K matrix is stored.
        cost = (block.to(dtype)[:, None] - references[None]).square().sum(-1)
        distance, index = cost.topk(k, dim=-1, largest=False, sorted=True)
        indices.append(index)
        distances.append(distance)
    return torch.cat(indices), torch.cat(distances)
