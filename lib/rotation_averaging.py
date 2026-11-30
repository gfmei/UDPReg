"""Average aligned point descriptors across fixed input rotations."""

import torch
from torch.nn import functional as F


ROTATIONS = (
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
)


@torch.no_grad()
def rotation_average_encoding(model, batch, config, views=4, device='cuda'):
    """Encode every input point per view, preserving its original index.

    Rebuild sparse voxel maps after each joint rotation. Matching and pose
    estimation use the original, unrotated point clouds.
    """
    from datasets.sparse_collate import collate_sparse_pair

    if views not in (1, 2, 4) or model.training:
        raise ValueError('Rotation averaging needs 1, 2 or 4 views of an evaluation-mode model')
    points = batch['points'][0].detach().cpu()
    features = batch['features'].detach().cpu()
    lengths = batch['stack_lengths'][0].detach().cpu()
    descriptors, overlaps, saliencies = [], [], []
    for matrix in ROTATIONS[:views]:
        rotation = points.new_tensor(matrix)
        sparse = collate_sparse_pair(points @ rotation.T, features, lengths, config.input_voxel_size)
        sparse = {key: [value.to(device) for value in item] if isinstance(item, list) else item.to(device)
                  for key, item in sparse.items()}
        descriptor, overlap, saliency = model.encode(sparse)
        if len(descriptor) != len(points):
            raise ValueError('Rotation averaging requires one aligned descriptor per original point')
        descriptors.append(F.normalize(descriptor.float(), dim=-1))
        overlaps.append(overlap.float())
        saliencies.append(saliency.float())
    return (F.normalize(torch.stack(descriptors).mean(0), dim=-1),
            torch.stack(overlaps).mean(0), torch.stack(saliencies).mean(0))
