# UDPReg

Unsupervised probabilistic registration of partial point clouds, based on
[Unsupervised Deep Probabilistic Approach for Partial Point Cloud Registration
(CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Mei_Unsupervised_Deep_Probabilistic_Approach_for_Partial_Point_Cloud_Registration_CVPR_2023_paper.html).

The active pipeline uses a sparse spconv U-Net, multi-curve attention with
3D RoPE, learned local GMM assignments, component transport, patch matching,
and correspondence-based RANSAC. A tested KPConv reference supports CPU
checks. This research implementation extends the paper; it is not an exact
numerical reproduction.

Training uses no real poses, correspondences, or overlap labels. Real
annotations are excluded from model inputs and the loss. Optional generated
views provide identities from the augmentation itself. Every real 2 cm
input voxel is retained; local attention, sparse assignments and bounded
patch matching control memory.

## Install

Use Python 3.10 and a compatible PyTorch/CUDA installation, then:

```bash
python -m pip install -r requirements-spconv.txt
python -m pip install -r requirements-eval.txt
```

The local verified stack is PyTorch 2.2.0+cu121, spconv-cu120 2.3.6 and
Open3D 0.20.0. Select the appropriate spconv wheel for other CUDA versions.
The sparse backbone requires CUDA. CPU reference checks need only
`requirements.txt`; FPFH and registration evaluation also need Open3D.

## Prepare data

Download the original 3DMatch fragment archive and create a representative
2 cm voxel cache. Previously subsampled point clouds cannot recover lost
points.

```bash
export UDPREG_DATA_ROOT=/path/to/3dmatch_voxel_002
python scripts/prepare_voxel_cache.py \
  --archive /path/to/3dmatch_raw.zip \
  --output "$UDPREG_DATA_ROOT" \
  --voxel-size 0.02 --voxel-method representative --workers 4
```

The loader validates the cache manifest. Train/validation metadata requires
only `src` and `tgt` filenames. Official benchmark trajectories in
`configs/benchmarks/` are scoring inputs, not generated logs.

## Train

```bash
python main.py configs/train/indoor.yaml \
  --root "$UDPREG_DATA_ROOT" --device cuda \
  --snapshot-dir snapshot/udpreg
```

The default objective combines local/cross consistency, spatial contrastive
learning, reliability-filtered pseudo matches and feature variance/covariance
regularization. The optimizer is AdamW, with learning rate 1e-4, weight decay
1e-6 and batch size 1. The configured schedule is 200 epochs, halving the
learning rate every 70 epochs.

For the selected experimental generated-view recipe:

```bash
python main.py configs/train/indoor.yaml \
  --root "$UDPREG_DATA_ROOT" --device cuda \
  --self-view-probability 0.25 --self-view-crop \
  --self-view-overlap-weight 0.1 --pose-teacher consensus \
  --snapshot-dir snapshot/udpreg_partial
```

Generated crops retain 45–80% of their parent cloud. They affect only selected
auxiliary training pairs. `--self-view-overlap-range 0.1 0.7` enables a
controlled-overlap crop variant; `--self-view-unmatched-samples 256` adds
nonshared contrastive negatives. Both remain optional because the bounded
study did not establish a consistent gain.

Use `--max-train-seconds 1800` for a bounded pilot. Validation time is
additional. Outputs include configuration/source snapshots, `metrics.jsonl`,
TensorBoard events and checkpoints, all under the selected output directory.
Periodic and final checkpoints preserve successful work before validation.

Resume with `--pretrain /path/to/model_latest.pth` and the same recipe.
Optimizer, scheduler and AMP scaler state are restored. The next epoch starts
from its beginning, not the exact interrupted pair. Unverified or supervised
checkpoints are rejected by unsupervised training.

### Optional FPFH pose teacher

`--pose-teacher fpfh` estimates a detached pose from FPFH nearest-neighbor
correspondences and RANSAC, then pairs geometrically consistent GMM
components for cross-consistency. It uses no real annotations. The default
teacher is unchanged; FPFH is an experimental alternative with additional
CPU cost and no registration-accuracy claim yet.

The auxiliary geometry cloud uses 5 cm voxels, normal radius 10 cm and FPFH
radius 25 cm, following the [Open3D global-registration
recipe](https://www.open3d.org/docs/release/tutorial/pipelines/global_registration.html).
Weak or degenerate estimates are rejected. UDPReg still encodes the complete
2 cm inputs. Tune `fpfh_voxel_size`, `fpfh_min_inliers`,
`fpfh_min_inlier_fraction` and `fpfh_ransac_iterations` in the loss section
of a copied YAML configuration.

### DICLUB / Slurm

The launcher requests one GPU from the L40S queue and keeps output outside tracked
source. Install dependencies in a dedicated cluster environment, make the
prepared dataset accessible there, and submit from the repository root:

```bash
export UDPREG_PYTHON=/path/to/cluster/environment/bin/python
export UDPREG_DATA_ROOT=/path/to/cluster/3dmatch_voxel_002
export UDPREG_OUTPUT=/path/to/cluster/runs/udpreg
mkdir -p "$(dirname "$UDPREG_OUTPUT")"
sbatch --account=tev --output="$UDPREG_OUTPUT.slurm.out" \
  scripts/train_slurm.sh --self-view-probability 0.25 \
  --self-view-crop --self-view-overlap-weight 0.1 --pose-teacher consensus
```

Override the partition or resource limits through `sbatch` when needed.
GPU allocation and dependency checks must run on an allocated compute node,
not the login node.

## Evaluate

```bash
for UDPREG_SPLIT in 3DMatch 3DLoMatch; do
  python scripts/evaluate_registration.py \
    --config configs/test/indoor.yaml \
    --checkpoint snapshot/udpreg_partial/checkpoints/model_latest.pth \
    --root "$UDPREG_DATA_ROOT" --benchmark "$UDPREG_SPLIT" \
    --method udp --correspondences 1000 --device cuda \
    --output "snapshot/eval_$UDPREG_SPLIT"
done
```

The default evaluates all 1,623 / 1,781 pairs. `--max-pairs 256` requests a
labelled scene-stratified subset. The correspondence budget does not cap
encoder inputs. Evaluation uses OCFNet's criteria: correspondence RANSAC,
0.05 m distance, three samples, 50,000 iterations, confidence 0.999 and no
ICP. RR uses information-matrix RMSE 0.2 and excludes consecutive fragments.
FMR uses a 0.1 m correspondence radius and inlier ratio above 0.05.
Ground truth is accessed only after inference for scoring.

Latest selected-model RR is **38.96% / 4.61%** on the complete benchmarks.
The overlap-controlled variant reached 39.79% / 5.05% on one full run, but
its advantage did not repeat on second-seed subsets. See
[verified development results](benchmarks/README.md) and the compact
[metrics](benchmarks/results.json). These are short runs from one common
warmstart, not converged or independently initialized replications.
On the tested sparse GPU stack, repeated processes can produce numerical
variation even with unchanged code; small differences need replication.

## Check and profile

```bash
python -m unittest discover -s tests -v
python -m unittest segmentator.test_equivariance -v
python scripts/benchmark_backbone.py --backbones spconv --pairs 32 \
  --root "$UDPREG_DATA_ROOT" --output snapshot/resource_profile.json
```

Tests cover annotation isolation, generated identities, finite gradients,
sparse transport, local support, geometric pose acceptance, checkpoint
protection, CPU/CUDA paths and FPFH rejection/recovery. Profilers and
unlabeled development tools live in `scripts/`. Dataset-specific legacy
demos and generated experiment reports are excluded from the release.

Implementation attribution and licenses are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[models/ocfnet/UPSTREAM.json](models/ocfnet/UPSTREAM.json).
