# Usage and configuration

Run commands from the repository root. Configuration files are YAML sections
flattened by `lib.utils.load_config`; CLI arguments override matching keys.

## Environment

The reference environment is Python 3.10, PyTorch 2.2.0+cu121,
spconv-cu120 2.3.6 and Open3D 0.20.0. Install CUDA-enabled PyTorch first and
select a spconv wheel compatible with the CUDA version. CPU reference tests
need `requirements.txt`; registration and FPFH additionally need
`requirements-eval.txt`.

## Data

`scripts/prepare_voxel_cache.py` produces representative-point 2 cm voxels,
per-fragment NumPy files and a preprocessing manifest. The loader checks
voxel resolution and aggregation against that manifest. Use the raw fragment
archive so preprocessing can retain every occupied voxel.

Pair metadata contains `src` and `tgt` relative filenames. Real transform,
correspondence and overlap annotations are not training inputs. Ground-truth
trajectories under `configs/benchmarks/` are used only for evaluation.

## Training

`configs/train/indoor.yaml` configures AdamW with learning rate 1e-4, weight
decay 1e-6 and batch size 1. The 200-epoch schedule halves the learning rate
every 70 epochs. The default losses combine local/cross consistency, local
contrast, reliability-filtered pseudo matches, and feature regularization.

| Option | Purpose |
| --- | --- |
| `--pretrain PATH` | Restore an unsupervised checkpoint and optimizer/scheduler/scaler state |
| `--snapshot-dir PATH` | Write checkpoints and runtime output to this directory |
| `--max-train-seconds SECONDS` | Limit training time; validation time is additional |
| `--self-view-probability 0.25` | Replace this fraction of pairs with generated views |
| `--self-view-crop` | Generate partial views retaining 45–80% of their parent cloud |
| `--self-view-overlap-weight 0.1` | Learn visibility from generated point identities |
| `--self-view-overlap-range 0.1 0.7` | Control shared identity count relative to the smaller generated view |
| `--self-view-unmatched-samples 256` | Include nonshared generated points as contrastive negatives |
| `--pose-teacher consensus` | Use rigid-distance consensus for the pose teacher |
| `--pose-teacher fpfh` | Use geometry-only FPFH/RANSAC pose proposals |
| `--superpoint-weight 0.05` | Enable local within-superpoint descriptor consistency |

Checkpoints include model weights, optimizer, scheduler and AMP scaler state.
Resume starts the following epoch, rather than the exact interrupted sample.
Periodic and final checkpoints are saved before validation. Unverified or
supervised checkpoints are rejected by unsupervised training. Keep the same
loss/augmentation settings when comparing resumed runs.

## Superpoints

Superpoints are connected groups built from point coordinates, estimated
normals and a bounded radius graph. They are computed before augmentation
and cached in a bounded per-worker LRU. Subsampling and generated crops
propagate the original point labels, so shared generated identities keep
consistent group membership. File modification time and size invalidate
cached groups. Group IDs are local to each cloud and have no semantic or
cross-cloud identity meaning.

Two independent options use this information:

- **Training:** `--superpoint-weight 0.05` pulls descriptors toward detached
  means within small same-superpoint spatial cells. The 10 cm cells bound
  smoothing on large planes; groups with fewer than four points are skipped.
  Existing contrastive and feature regularization losses remain active.
- **Correspondences:** `--superpoint-matching` pools local superpoint
  descriptors into at most 128 spatially distributed components per cloud,
  matches components with partial transport, then applies bounded point-patch
  transport. These proposals merge with GMM candidates; duplicate point pairs
  retain their maximum confidence. Additional proposals must pass rigid
  within-patch distance agreement with at least three other matches.
  Cross-cloud labels are never compared.

Both options keep complete encoder inputs. Group metadata is excluded from
encoder inputs and provided only to the regularizer and correspondence
readout. Correspondence proposals are an optional extension; the published
benchmark summary does not measure this extension's accuracy.

Relevant YAML keys:

| Key | Default | Meaning |
| --- | ---: | --- |
| `w_superpoint_consistency` | 0.0 | Weight of the auxiliary training loss |
| `superpoint_training_cell_size` | 0.1 | Training cell size in metres |
| `superpoint_matching` | false | Add superpoint correspondence proposals |
| `superpoint_matching_cell_size` | 0.2 | Correspondence cell size in metres |
| `superpoint_max_components` | 128 | Maximum pooled components per cloud |
| `superpoint_min_points` | 4 | Minimum points per local group |
| `superpoint_geometry_tolerance` | 0.05 | Maximum within-patch length discrepancy in metres |
| `superpoint_min_correspondences` | 4 | Minimum geometrically supported patch matches |
| `superpoint_min_agreement` | 0.6 | Minimum fraction of agreeing eligible patch matches |
| `superpoint_graph_radius` | 0.06 | Segmentation graph radius in metres |
| `superpoint_normal_radius` | 0.1 | Normal estimation radius in metres |
| `superpoint_cache_size` | 64 | Maximum cached clouds per data-loader worker |

The segmentation implementation and API are described in
[segmentator/README.md](../segmentator/README.md).

## FPFH

The optional FPFH teacher uses auxiliary 5 cm voxel clouds, estimates normals,
searches mutual FPFH neighbors, and runs RANSAC. Accepted estimates associate
geometrically consistent GMM components for cross-consistency. Weak or
degenerate fits are rejected. This does not cap the learned encoder inputs.

The descriptor settings follow the [Open3D global-registration
recipe](https://www.open3d.org/docs/release/tutorial/pipelines/global_registration.html).
Set `fpfh_voxel_size`, `fpfh_min_inliers`, `fpfh_min_inlier_fraction` and
`fpfh_ransac_iterations` in a copied YAML's loss section. FPFH adds CPU work;
benchmark gains from this teacher are not established.

## Evaluation

`--superpoint-matching` enables the additional proposals at evaluation.
The normal UDP correspondence pipeline remains available without this flag.
Training-only superpoint regularization is disabled during benchmark
inference. `--max-pairs 256` evaluates a scene-stratified subset; omitting it
evaluates every pair. Subset measurements must be reported as such.

Correspondence RANSAC uses distance 0.05 m, three samples, edge-length ratio
0.9, 50,000 iterations, confidence 0.999 and no ICP. Registration recall uses
information-matrix RMSE 0.2 and excludes consecutive fragments. FMR uses
inlier radius 0.1 m and inlier ratio above 0.05. Ground truth is accessed only
for scoring. A correspondence budget limits RANSAC input, not encoder points.

Output contains `summary.json`, `pairs.jsonl` and `transforms.npz`.
The sparse GPU backend can exhibit process-to-process numerical variation;
use repeated runs to assess small differences.

## Slurm

Install dependencies in a dedicated compute environment and make the
prepared dataset available on cluster storage. Submit from the repository
root, overriding the partition/account for your cluster:

```bash
export UDPREG_PYTHON=/path/to/environment/bin/python
export UDPREG_DATA_ROOT=/path/to/3dmatch_voxel_002
export UDPREG_OUTPUT=/path/to/runs/udpreg
mkdir -p "$(dirname "$UDPREG_OUTPUT")"
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --output="$UDPREG_OUTPUT.slurm.out" scripts/train_slurm.sh \
  --superpoint-weight 0.05 --pose-teacher consensus
```

The launcher requests one GPU. Resource/dependency checks requiring CUDA
must run on an allocated compute node.
