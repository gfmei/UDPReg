# UDPReg

**Unsupervised probabilistic registration of partial point clouds.**

Implementation of the probabilistic consistency framework introduced in
[Unsupervised Deep Probabilistic Approach for Partial Point Cloud Registration
(CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Mei_Unsupervised_Deep_Probabilistic_Approach_for_Partial_Point_Cloud_Registration_CVPR_2023_paper.html),
with a sparse convolutional backbone, multi-curve attention and local GMM
posteriors. Training uses unannotated cloud pairs; registration matches
learned distributions and predicts point correspondences for RANSAC.

The main registration method is GMM based: learned mixture posteriors,
component transport and patch correspondence matching (`--method udp`).
Global descriptor matching (`--method mnn`) is a separate readout ablation.

- Full 2 cm input clouds with sparse, bounded-memory processing.
- Unsupervised distribution consistency and contrastive descriptor learning.
- Optional geometry-derived superpoints for training and correspondence proposals.
- Generated-view augmentation and an optional FPFH pose teacher.

## Installation

Use Python 3.10 and install CUDA-enabled PyTorch, then:

```bash
python -m pip install -r requirements-spconv.txt
python -m pip install -r requirements-eval.txt
```

The sparse backbone requires CUDA and a compatible spconv wheel. See
[environment and configuration](docs/usage.md) for dependencies and optional
components.

## Data preparation

Prepare a representative-point voxel cache from the raw 3DMatch fragment
archive:

```bash
export UDPREG_DATA_ROOT=/path/to/3dmatch_voxel_002
python scripts/prepare_voxel_cache.py \
  --archive /path/to/3dmatch_raw.zip --output "$UDPREG_DATA_ROOT" \
  --voxel-size 0.02 --voxel-method representative --workers 4
```

Train/validation metadata requires only `src` and `tgt` filenames. Real poses,
correspondences and overlap labels are excluded from training.

## Training

```bash
python main.py configs/train/indoor.yaml \
  --root "$UDPREG_DATA_ROOT" --device cuda \
  --snapshot-dir snapshot/udpreg
```

Training is batch based: `--batch-size 4` trains on four registration
pairs per batch. The sparse encoder processes all pairs of a batch together,
and the objective averages the per-pair GMM losses. `--iter-size 2`
additionally accumulates gradients over two batches per optimizer step.
GPU memory grows with the batch size.

Add `--superpoint-weight 0.05` to enable local superpoint consistency.
Generated partial views can be enabled with `--self-view-probability 0.25`,
`--self-view-crop` and `--self-view-overlap-weight 0.1`. Resume with
`--pretrain /path/to/model_latest.pth`.

For self-training with a frozen geometry-only pose teacher, see
[scripts/selftrain/README.md](scripts/selftrain/README.md).

## Registration and evaluation

Train a checkpoint first, then evaluate both benchmarks:

```bash
for UDPREG_SPLIT in 3DMatch 3DLoMatch; do
  python scripts/evaluate_registration.py \
    --config configs/test/indoor.yaml \
    --checkpoint snapshot/udpreg/checkpoints/model_latest.pth \
    --root "$UDPREG_DATA_ROOT" --benchmark "$UDPREG_SPLIT" \
    --method udp --correspondences 1000 --device cuda \
    --output "snapshot/eval_$UDPREG_SPLIT"
done
```

Add `--superpoint-matching` for additional superpoint-based correspondence
proposals. Superpoint IDs are independent across clouds; learned descriptors
establish matches. Training and matching options are configured separately.

[Usage reference](docs/usage.md)

## Tests

```bash
python -m unittest discover -s tests -v
python -m unittest segmentator.test_equivariance -v
```

## License and attribution

Released under the [MIT license](LICENSE). Third-party attribution is in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
