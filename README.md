# UDPReg — Unsupervised Probabilistic Point Cloud Registration

This project develops the method in **[“Unsupervised Deep Probabilistic Approach for Partial Point Cloud Registration” (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Mei_Unsupervised_Deep_Probabilistic_Approach_for_Partial_Point_Cloud_Registration_CVPR_2023_paper.html)**.

**The method develops UDPReg with tunable, strictly unsupervised objectives. OCFNet supplies the evaluation reference, not supervised training targets.** The spconv backbone reuses attributed implementation code; its weights start from random initialization for an unsupervised run.

- Training uses no real registration pose, correspondence, or overlap annotations. Optional generated views supply point identity by construction.
- The learned GMM posterior uses **local/cross consistency, spatial contrastive learning, reliability-filtered pseudo matches, and descriptor regularization**.
- Full **2 cm** voxel clouds are processed without a 4,096-point cap.
- Multi-curve attention, interleaved 3D RoPE, and sparse local posteriors bound memory.
- Registration matches Gaussian components, then predicts point correspondences inside matched patches.

## Method and supervision boundary

The method specification, original training settings and reported results are in the [published paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Mei_Unsupervised_Deep_Probabilistic_Approach_for_Partial_Point_Cloud_Registration_CVPR_2023_paper.pdf). A separate local Overleaf checkout (`62ecbdce378abd546f3f25ad`) was used during development and is excluded from the code release.

```mermaid
flowchart TD
    A[Unlabeled source and target point clouds] --> B[2 cm voxels and shared spconv encoder]
    B --> C[Multi-curve attention with interleaved 3D RoPE]
    C --> D[Point descriptors and overlap predictions]
    D --> E[Learned sparse local GMM posteriors]
    E --> F[Self-consistency and local contrastive learning]
    E --> G[Distribution matching and self-estimated pose]
    G --> H[Cross-consistency learning]
    G --> K[Transport reliability and rigid-distance checks]
    K --> L[Filtered cross-cloud contrastive learning]
    D --> M[Descriptor variance and covariance regularization]
    G --> I[Patch-level point correspondence prediction]
    I --> J[Correspondence RANSAC and evaluation]
```

The loss is

```text
L = w_sc * L_self_consistency
  + w_cc * L_cross_consistency
  + w_lc * L_local_contrastive
  + w_pm * L_reliable_cross_contrastive
  + w_var * L_feature_variance
  + w_cov * L_feature_covariance
```

| Objective | Source of its targets |
| --- | --- |
| Self-consistency | Confidence-weighted KL to the geometry-derived empirical posterior on the local graph |
| Cross-consistency | Joint clustering under the model's **estimated** pose, supported by matched components of the opposite cloud |
| Local contrastive | A component's own geometric representative; nearby/duplicate representatives are excluded as negatives |
| Reliable cross contrastive | Mutual transport matches passing bidirectional probability, entropy-certainty and within-cloud rigid-distance consistency checks |
| Feature variance/covariance | Moments of the cloud's own descriptors, sampled at up to 2,048 points for bounded cost |

Defaults use weights **1 / 1 / 1 / 0.5 / 0.1 / 0.01**, respectively. Each added term can be disabled with a zero weight for ablation. The original three losses are a starting point, not a fixed constraint on this research variant.

The previous unconditional cross-cloud soft contrastive target has been removed. Uncertain transport is not automatically treated as a positive match. Pseudo matches require at least three candidates, and compare pairwise lengths *within* each cloud, so they do not require aligned coordinate frames or an annotated pose. Detached confidence scales their gradient without renormalizing weak accepted matches to full strength.

KL subtracts the empirical teacher's entropy; this subtraction alone does not change gradients. Entropy-based confidence weighting is the optimization change. Cross-consistency's overlap proxy now checks the **opposite cloud's matched component geometry**, since proximity to a joint centroid alone cannot establish overlap. It is a component-level estimate, not a ground-truth overlap label or exact surface-visibility test.

Variance/covariance regularization is inspired by [VICReg](https://arxiv.org/abs/2105.04906). It is adapted to unit point descriptors with `sqrt(feature_dimension)` scaling and a default standard-deviation floor of 0.5; it does not reproduce VICReg's full two-view objective. It adds no encoder pass, labeled targets, or full point-by-point matrix. These changes require convergence experiments and ablations before claiming better registration accuracy.

The default data loader ignores annotation transforms and does not compute true point correspondences. The collator removes `rot`, `trans`, and `correspondences`; the loss accepts only model output. Tests replace annotation fields with NaNs and illegal indices and verify unchanged losses and gradients. Training and validation also work with pair files containing only `src` and `tgt`.

True poses/correspondences are used **only by the separate evaluation code to score predictions**. A supervised or unverified checkpoint is rejected when starting/resuming an unsupervised run. The earlier circle/overlap/saliency trainer remains an explicitly selected legacy diagnostic; it is not the default UDPReg method.

### Sparse extension of the supplied method

This implementation retains the paper's probabilistic consistency framework and makes the following adaptations. They are method changes to validate by ablation, not a claim of exact numerical reproduction or improved benchmark accuracy:

1. **Sparse feature extraction:** a spconv residual U-Net replaces KPConv. Its implementation is attributed in [UPSTREAM.json](models/ocfnet/UPSTREAM.json).
2. **Multi-curve context:** Morton/Hilbert patch attention uses interleaved x/y/z RoPE. Alternating patch boundaries let nearby points communicate across the previous partition without wrapping distant endpoints together.
3. **Spatially constrained posterior:** at most `k` component candidates are kept per point. Small prototype banks use bounded exact-distance tiles; larger banks use multi-curve proposals. An exact Euclidean **0.4 m radius gate** removes distant edges before softmax. The shared prototype-conditioned head scores remaining candidates using interleaved 3D RoPE and a Gaussian distance bias; only admitted edges enter the COO posterior. `gmm_posterior: local` disables RoPE for ablation while retaining the radius gate and distance bias. Component labels are matched through transport rather than assumed to share an index across clouds.
4. **Distribution-aware matching:** diagonal Gaussian Wasserstein-2 cost provides a stable covariance-aware alternative to the manuscript's Gaussian density-L2 cost. Unmatched mass is absorbed by a dustbin.
5. **Estimated-pose consistency:** cross-consistency is enabled only for a nondegenerate, geometrically accepted model pose estimate. A weak overlap-floor prior guards against an all-outlier solution; overlap targets inside cross-consistency come from estimated geometry.

Self-consistency's empirical posterior and pose estimation are stopped-gradient teachers. Predicted local posterior probabilities and pooled feature centroids remain differentiable. Fine matching runs batched, bounded patch transport. No complete point-by-point correspondence matrix is stored.

An optional `pose_teacher: consensus` uses pairwise length compatibility among at most 127 component matches, fits up to eight weighted rigid hypotheses, and refines them with robust residual weights. It requires at least six inliers and a 30% consensus under the 0.3 m coarse threshold. **Only accepted component pairs** enter cross-consistency. This uses a bounded component graph, no real transform labels, and no full point-by-point distance matrix. Acceptance is an internal geometric test, not proof of a correct registration. `least_squares` remains the default for controlled comparison; final point-correspondence RANSAC is unchanged.

Multi-curve candidate search is approximate. With `gmm_neighbor_backend: auto`, banks of at most 256 centers use exact kNN in tiles of at most `2048 × num_centers` distances; larger banks retain multi-curve search. For the default 127 inlier centers the distance tile is about 1 MiB, and only `N × k` neighbors/posterior edges are retained. This does not construct a complete cloud-by-cloud distance matrix. Use `--neighbor-backend multicurve` for the earlier search behavior. Attention still uses multiple spatial curves.

A restricted graph need not admit exact global transport marginals, so `self_marginal_residual` is logged rather than claiming exact marginal satisfaction. `n_clu: 128` counts the outlier component: up to 127 inlier components plus outlier mass. Patch size 64 limits matching work, not network input points. FPS uses an elementwise minimum update to avoid repeated CUDA synchronization from boolean indexing; its anchor sequence is preserved.

The indoor YAML defaults to `self_transport_prior: overlap`: point mass uses the same **predicted** overlap weights that pool the inlier GMM, `p_i ∝ O_i`, `q_j ∝ sum_i O_i S_ij`. This makes the student's local assignment a feasible transport plan by construction. Uniform point masses and overlap-weighted component masses can otherwise be incompatible on disconnected local supports. Teacher row weights and the KL expectation both use the detached point prior. Finite Sinkhorn iterations can still leave a numerical residual; cross-consistency's separate uniform-component problem is unchanged. `--self-transport-prior uniform` reproduces the earlier teacher. Old configurations without this field also retain uniform weighting. Neither mode uses annotated overlap labels.

The local posterior is

```text
logit(i, j) = dot(Rope(p_i) e_i, Rope(a_j) e_j) / temperature
              - ||p_i - a_j||² / (2 sigma²),  only if ||p_i - a_j|| <= radius
```

Here `a_j` is a fixed sampled anchor and `sigma = 0.2 m` by default. RoPE guides relative spatial affinity; the radius gate supplies the hard locality guarantee. A component cannot contain points more than `2 * radius` apart. This is a Euclidean locality constraint, not a guarantee of object or surface connectivity. Points with no admitted candidate contribute entirely to the outlier component; there is no remote nearest-component fallback. They remain in the full encoder input. Self-/cross-consistency teachers, geometric representatives, and final patch partitioning all respect the same admitted edges. Logs include `local_coverage` and `local_multiple_candidates` to detect insufficient support or assignments with no learnable choice.

An [audit of 16 full 3DMatch training clouds](benchmarks/local_support_audit_20261125.json) with 127 anchors found 99.996% mean point coverage and 99.779% with multiple candidates at the default radius. These are geometry/support diagnostics, not registration-accuracy measurements.

## Installation

Run commands from the repository root. The verified runtime uses **Python 3.10, PyTorch 2.2.0+cu121, spconv-cu120 2.3.6, Open3D 0.20.0**, and an RTX A4500.

Install a compatible PyTorch build, then:

```bash
python -m pip install -r requirements-spconv.txt
python -m pip install -r requirements-eval.txt
```

The sparse backbone requires CUDA. `requirements-spconv.txt` selects the CUDA 12.x wheel; use [spconv's corresponding wheel](https://github.com/traveller59/spconv#install) for another CUDA major version. No project-specific C++/CUDA build, torch-cluster, CuPy, cuML, MinkowskiEngine, or separate FlashAttention package is needed. CPU preprocessing and the optional KPConv diagnostic use `requirements.txt`.

Training uses AMP. Sparse inference uses float32 consistently to avoid spconv 2.3.6's mixed-precision mismatch between its native 5×5 stem and implicit-GEMM inference kernels.

## Prepare 3DMatch / 3DLoMatch

Use the raw fragment archive to build a new 2 cm cache. Already downsampled `.pth` files cannot recover points removed by earlier preprocessing.

```bash
UDPREG_DATA_ROOT=/data/disk1/data/3DMatch
mkdir -p "$UDPREG_DATA_ROOT"
curl --fail --location --retry 3 --continue-at - \
  --output "$UDPREG_DATA_ROOT/3dmatch_raw.zip" \
  'https://share.phys.ethz.ch/~gseg/pairwise_reg/3dmatch.zip'

python scripts/prepare_voxel_cache.py \
  --archive "$UDPREG_DATA_ROOT/3dmatch_raw.zip" \
  --output "$UDPREG_DATA_ROOT/voxel_002_ocf" \
  --voxel-size 0.02 --voxel-method representative --workers 4
```

The cache uses floor/unique representative-point quantization and keeps every occupied voxel. It is written to a new directory with `preprocessing.json`, per-fragment counts, and `.npy` clouds under `train/<scene>/` and `test/<scene>/`. The loader checks resolution and aggregation against the manifest.

The local cache is already prepared at `/data/disk1/data/3DMatch/voxel_002_ocf`: **3,676 fragments, median 28,687 points, maximum 92,887**. See the [point-count audit](benchmarks/point_count_summary_2cm.json). Train/validation pair filenames are sufficient for learning; annotation fields in existing metadata are ignored.

## Train

```bash
python main.py configs/train/indoor.yaml \
  --root /data/disk1/data/3DMatch/voxel_002_ocf --device cuda
```

The optimizer schedule follows the supplied UDPReg manuscript: **AdamW, learning rate 1e-4, weight decay 1e-6, batch size 1, 200 epochs**, with the learning rate halved every 70 epochs. The current unsupervised objective extends the original losses as described above.

### Optional generated-view bootstrap

The default `self_view_probability: 0.0` keeps real input pairs. For an experimental bootstrap:

```bash
python main.py configs/train/indoor.yaml --device cuda \
  --self-view-probability 0.25 --neighbor-backend auto --self-transport-prior overlap \
  --max-train-seconds 1800 --snapshot-dir snapshot/udpreg_self_view
```

In full-view mode, the selected training iterations use a second rigidly transformed/noisy view of the source cloud, preserving point identity/order. A spatially masked InfoNCE term uses at most **512 descriptor samples**, with default weight 0.5. This sample budget limits the auxiliary loss, **not encoder input points**. There are still two encoder inputs per iteration, with no extra encoder pass. The generated-view marker and any augmentation identities are removed before the encoder sees inputs; only the training loss receives them. Validation and real-pair evaluation keep their original pairs and disable these auxiliary terms. Real annotation transforms/correspondences are never used.

This is self-supervision from a generated view, not a claim of improved benchmark recall. A paired 512-update diagnostic improved generated-view repeatability but increased the common unlabeled validation loss; the tradeoff is recorded in [the design report](benchmarks/autonomous_design_20261125.json). It remains opt-in.

Prepare filename-only, cloud-disjoint development splits and measure repeatability on generated validation views:

```bash
python scripts/prepare_development_split.py --output snapshot/development_split
python scripts/evaluate_self_view.py \
  --checkpoint snapshot/udpreg_self_view/checkpoints/model_latest.pth \
  --pairs snapshot/development_split/strict_val_pairs.pkl --max-pairs 16 \
  --output snapshot/udpreg_self_view/generated_view_diagnostic.json
```

The split tool excludes validation cloud identities from both warmup and continued training. Set `dataset.train_info` and `dataset.val_info` in a copied YAML to the resulting `strict_train_pairs.pkl` and `strict_val_pairs.pkl` for continued experiments. This is cloud isolation, not a scene-disjoint split. The repeatability diagnostic uses generated point identity for scoring, reads no real geometric annotations, and is distinct from 3DMatch/3DLoMatch registration recall. Its 512 sampled descriptors also do not cap encoder inputs. Add `--matching-mode all` to compare both correspondence readouts on the same encoded views and checkpoint.

### Partial generated views and a controlled comparison

`--self-view-crop` constructs two independent half-space views, each retaining 45–80% of its parent fragment. Shared identities come from the crop operation; the InfoNCE term now supports unequal view lengths. `--self-view-overlap-weight 0.1` adds a visibility BCE derived solely from the generated shared identities. Its default weight is zero. **These are auxiliary augmentations on selected training iterations; real input pairs and benchmark clouds retain every 2 cm voxel.** The crop sizes scale with the fragment, without a fixed input point cap. Generated identities are loss/scoring metadata and never enter the encoder.

The four-arm study compares the existing full-view method, partial-view/visibility self-supervision, the consensus pose teacher, and their combination. Prepare cloud-isolated pairs first, then:

```bash
UDPREG_INITIAL_CHECKPOINT=snapshot/udpreg_self_view/checkpoints/model_latest.pth
UDPREG_STUDY_ROOT=snapshot/partial_study
python scripts/prepare_partial_study.py \
  --train-info snapshot/development_split/strict_train_pairs.pkl \
  --val-info snapshot/development_split/strict_val_pairs.pkl \
  --checkpoint "$UDPREG_INITIAL_CHECKPOINT" --output "$UDPREG_STUDY_ROOT"

for UDPREG_ARM in control partial consensus combined; do
  python main.py "$UDPREG_STUDY_ROOT/$UDPREG_ARM/config.yaml" --device cuda \
    --snapshot-dir "$UDPREG_STUDY_ROOT/$UDPREG_ARM/output"
  python scripts/evaluate_self_view.py \
    --config "$UDPREG_STUDY_ROOT/$UDPREG_ARM/config.yaml" \
    --checkpoint "$UDPREG_STUDY_ROOT/$UDPREG_ARM/output/checkpoints/model_latest.pth" \
    --pairs "$UDPREG_STUDY_ROOT/val_pairs.pkl" --partial-views --seed 23 \
    --matching-mode conditional --output "$UDPREG_STUDY_ROOT/$UDPREG_ARM/partial_eval.json"
done
```

Each arm starts from the same verified unsupervised checkpoint and optimizer/scaler state, with 1,280 training pairs and a 420-second training limit. The helper fixes per-sample augmentation seeds for this **single-epoch comparison**, including the real/generated selection. Omit `augmentation_seed` for ordinary multi-epoch training. Check actual successful optimizer updates and AMP skips before calling a run a matched-update comparison: a time limit can interrupt an epoch. Models are selected on generated partial-view pose success, breaking ties with descriptor repeatability; real benchmark recall is reserved for the final evaluation. Partial cropping and visibility learning form one experimental factor here, rather than separate ablations.

To continue the selected combination after a full-view unsupervised warmup:

```bash
python main.py configs/train/indoor.yaml --device cuda \
  --pretrain snapshot/udpreg_self_view/checkpoints/model_latest.pth \
  --self-view-probability 0.25 --self-view-crop --self-view-overlap-weight 0.1 \
  --pose-teacher consensus --max-train-seconds 1800 \
  --snapshot-dir snapshot/udpreg_partial
```

The reported study is a finetuning comparison from a common unsupervised warmup. It does not establish the same accuracy from a fresh random initialization or convergence of this recipe.

For a bounded pilot:

```bash
python main.py configs/train/indoor.yaml --device cuda \
  --max-train-seconds 1800 --snapshot-dir snapshot/udpreg_pilot
```

`model_latest.pth` is updated every five minutes and before validation. `model_best_loss.pth` is selected by **unlabeled validation consistency loss**, not test recall or true pose accuracy. Validation/evaluation take additional time beyond the training limit.

Resume an unsupervised checkpoint:

```bash
python main.py configs/train/indoor.yaml --device cuda \
  --pretrain snapshot/udpreg_unsupervised/checkpoints/model_latest.pth \
  --snapshot-dir snapshot/udpreg_unsupervised
```

Resume restores weights, optimizer, scheduler, and AMP scaler state and starts the next epoch. A partial epoch is not resumed at its exact pair index. Supervised diagnostic checkpoints cannot be used for this path.

Run outputs include configuration/source snapshots, TensorBoard logs, and `metrics.jsonl`. Metrics record all six loss terms, pseudo-match acceptance/confidence, self-estimated pose acceptance, transport marginal residual, actual point counts, throughput, AMP skips, and allocated/reserved GPU memory. They contain no ground-truth training recall or supervised overlap accuracy. Resume with the same loss settings; validation losses from different objectives are not comparable.

## Evaluate using OCFNet's criteria

The model predicts correspondences through **component matching → patch matching**. OCFNet's [correspondence-based evaluation](https://github.com/gfmei/OCFNet/blob/fb5e1cb00cdc1ee53d8b8fa8bcfeec75a3a8e595/scripts/evaluate_ocfnet.py) is the reference: confidence-sample predicted pairs, then run RANSAC on those pairs directly.

```bash
UDPREG_CHECKPOINT=snapshot/udpreg_unsupervised/checkpoints/model_best_loss.pth
for UDPREG_SPLIT in 3DMatch 3DLoMatch; do
  python scripts/evaluate_registration.py \
    --config configs/test/indoor.yaml --checkpoint "$UDPREG_CHECKPOINT" \
    --benchmark "$UDPREG_SPLIT" --device cuda \
    --method udp --correspondences 1000 \
    --output "snapshot/udpreg_unsupervised/eval_${UDPREG_SPLIT}"
done
```

Here `--correspondences` is the maximum number of **predicted correspondences** sent to RANSAC (`--keypoints` remains a compatibility alias). It does not cap network inputs. Fewer predictions are used as-is; the UDP path does not manufacture extra correspondences by resampling. `--max-pairs 128` requests an explicitly labelled scene-stratified subset. Without it, all **1,623 3DMatch** or **1,781 3DLoMatch** pairs are evaluated.

The indoor YAML uses `registration_readout: conditional`. It normalizes the source/target inlier masses separately at component level and each patch's weights at point level. Mutual matches use `T_ij / sqrt(row_mass_i * column_mass_j)`, including dustbin mass in the denominators. This avoids comparing a single transport cell against a whole dustbin row/column when patch populations or predicted overlap scales differ. Fine confidence must be at least 0.05. `--registration-readout legacy` reproduces the previous readout, and old configurations without the field retain that behavior. This switch changes correspondence inference; it does not change the training pose teacher or RANSAC/scoring criteria.

The reference RANSAC uses point-to-point estimation, three samples, edge-length threshold 0.9, distance threshold **0.05 m**, 50,000 maximum iterations, confidence 0.999, and no ICP. Registration recall uses the benchmark information-matrix threshold **0.2**, excluding consecutive fragments. FMR uses the fraction of predicted pairs within **0.1 m**, with an inlier-ratio threshold of **0.05**. The released 3DLoMatch all-zero information matrix is recorded as an uninformative failure. Fewer than three predictions also count as a failure.

| Output | Contents |
| --- | --- |
| `summary.json` | Protocol, full/subset status, recalls, errors, stage timing and GPU allocation |
| `pairs.jsonl` | Pair-level predictions/counts, inlier ratios, errors and success flags |
| `transforms.npz` | Estimated source-to-target transforms and pair indices |

Ground truth is read solely for scoring. Test predictions never receive true poses or true correspondences. Inference timing includes learned distributions/component transport; matching timing measures patch transport/readout. The older `points` and `gmm` modes are legacy descriptor diagnostics, not the UDPReg correspondence pipeline.

## Research status and comparison target

The supplied manuscript reports **91.4% / 64.3% RR** on 3DMatch / 3DLoMatch and lists PREDATOR-1K at **90.5% / 62.5%** ([paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Mei_Unsupervised_Deep_Probabilistic_Approach_for_Partial_Point_Cloud_Registration_CVPR_2023_paper.pdf)). Those are manuscript figures, **not results reproduced by this code**. The objective is to improve the original UDPReg method while preserving unsupervised training.

The new partial-view study uses four arms with **1,280 successful updates each**, starting from the same earlier 7,212-update unsupervised checkpoint. All arms share the same training filenames and real-pair augmentations, and none skipped an AMP update. Of 1,280 samples, 979 are complete real pairs and 301 are generated auxiliary pairs. A dataset-wide audit verified that every real cached point was retained and that real inputs were identical between augmentation settings.

| Arm | Updates | Generated partial-view pose success | Descriptor repeatability |
| --- | ---: | ---: | ---: |
| Full-view control | 1,280 | 9/16 | 22.73% |
| Partial views + generated visibility | 1,280 | 10/16 | 25.16% |
| Consensus pose teacher | 1,280 | 10/16 | 23.25% |
| Both changes | 1,280 | 12/16 | 26.01% |

The combination was selected using these generated held-out views before real benchmark results were available. These are small, single-seed development diagnostics, **not real-pair registration recall or evidence of statistical significance**. The new options remain opt-in.

<!-- partial-benchmark-results -->
The [latest partial-view study](benchmarks/partial_view_study_20261125.json) evaluated the control and selected combination on all **1,623 3DMatch / 1,781 3DLoMatch pairs**, using full 2 cm clouds and the same OCFNet RANSAC/scoring criteria. Each checkpoint contains **8,492 cumulative successful unsupervised updates**. Both metrics below are percentages.

| Model | 3DMatch RR / FMR | 3DLoMatch RR / FMR |
| --- | ---: | ---: |
| Full-view control | 29.72 / 29.78 | 1.96 / 1.93 |
| Partial views + visibility + consensus | 35.30 / 37.71 | 3.30 / 1.97 |

These results do not establish convergence or superiority over reported PREDATOR results. The four-arm study and both disposable allocator probes together used 27.59 minutes of new training, including the 16-step preflight. Accuracy evaluation took additional time. Allocator probe weights were never used to select or replace the evaluated checkpoints.
<!-- /partial-benchmark-results -->

An earlier full-view study used full 2 cm inputs and all 1,623 / 1,781 benchmark pairs with the OCFNet criteria above. Its selected model received **7,212 successful optimizer updates (about 27 minutes of training)**; both controls and continuations together used about 29 minutes of training, with evaluation time additional. These are single-seed, unconverged results. Both metrics below are percentages.

| Checkpoint / readout | Successful updates | 3DMatch RR / FMR | 3DLoMatch RR / FMR |
| --- | ---: | ---: | ---: |
| Uniform teacher / legacy readout | 3,257 | 19.56 / 31.59 | 0.48 / 3.03 |
| Overlap teacher / legacy readout | 7,212 | 25.38 / 36.60 | 2.35 / 4.81 |
| Same weights / conditional readout | 7,212 | 29.98 / 31.07 | 2.45 / 2.78 |

The same-weight readout comparison improves 3DMatch registration recall while reducing FMR; it does not improve every metric. Its median patch-matching time increased from 4.39 to 6.90 ms. For that earlier checkpoint, strict real-pair validation accepted **0/30** coarse SVD pose teachers, despite **16/16** acceptance on generated full views. Partial-overlap transfer and robust pose bootstrapping remain unresolved.

The [earlier full-view report](benchmarks/autonomous_design_20261125.json) records paired controls, full-cloud efficiency checks, bounded training and complete benchmark evaluations. Training has not reached convergence. Losses from different objectives cannot be compared directly, and continuation gains combine additional training with a changed objective; they are not a controlled loss ablation. The [loss report](benchmarks/unsupervised_loss_verification_20261125.json), [local clustering report](benchmarks/local_clustering_verification_20261125.json) and [earlier report](benchmarks/unsupervised_verification_20261125.json) describe previous versions.

Earlier files reporting supervised descriptor/overlap pilots or backbone-only resource measurements are explicitly marked `valid_as_unsupervised_udpreg_result: false`. They must not be used as UDPReg accuracy results or as full unsupervised training throughput. Component-only attention/GMM benchmarks retain their narrower stated scope.

## Tests and profiling

```bash
python -m unittest discover -s tests -v
python -m unittest segmentator.test_equivariance -v
python scripts/benchmark_backbone.py --backbones spconv --pairs 32 \
  --output benchmarks/unsupervised_profile.json
```

The full-model profiler uses the configured unsupervised objective and AdamW. The release passed **118 tests plus one segmentator equivariance check** from an independent Git archive. Tests cover annotation independence, rejection of supervised checkpoints, conditional transport feasibility, pseudo-match reliability and CUDA gradients, sparse posterior normalization/mass, cluster-head gradients, asymmetric patch populations/confidences, rejection of unsupported matches, generated-view identity and marker isolation, cloud-disjoint splits, exact prototype kNN, FPS anchor order, shifted patches, interleaved RoPE, inverse-convolution alignment, checkpoint protection, and CUDA AMP when available.

<!-- allocator-results -->
The latest combination trained at **4.75 pairs/s** with 301 generated partial-view pairs and 979 complete real pairs. Its actual input counts are recorded separately in the study report; the crop-related throughput change is not a full-real-cloud kernel speedup.

A separate paired **1,280-step allocator comparison** repeated the same initial weights, optimizer/scaler state, filenames and augmentations after accuracy evaluation. PyTorch peak allocator measurements on the RTX A4500 were:

| Allocator | Allocated GiB | Reserved GiB |
| --- | ---: | ---: |
| Native | 1.98 | 5.14 |
| Native + expandable segments | 1.96 | 2.15 |

PyTorch describes [expandable segments](https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf) as experimental support for changing allocation sizes. It was tested here with PyTorch 2.2.0+cu121 and this GPU. To opt in before starting a training process:

```bash
PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:True \
  python main.py configs/train/indoor.yaml --device cuda
```

This setting changes allocator reservation and preserves the input point budget. It is an optional runtime setting; the native allocator remains the default. The paired probe does not establish a statistical throughput improvement.
<!-- /allocator-results -->

The earlier 3,955-update continuation processed **4.39 pairs/s**, averaging **29,631 / 29,038 source/target points**, with full inputs up to 87,237 points. PyTorch reported peak **allocated memory 2,028 MiB (1.98 GiB)** and **reserved memory 4,480 MiB (4.38 GiB)** on the RTX A4500. These are allocator measurements, not total device memory including the CUDA context.

The [design report](benchmarks/autonomous_design_20261125.json) also records short 32-step resource checks of the earlier uniform-teacher objective: multi-curve prototype search measured 4.40 pairs/s, versus 4.85 with bounded exact prototype search and the FPS update. Teacher activation differs between runs, so these are resource diagnostics rather than a statistically established speedup. The [earlier loss resource check](benchmarks/unsupervised_loss_resources_20261125.json) and backbone-only profiles describe their own configurations; their throughput must not be attributed to the latest objective. None of these checks establishes convergence or registration accuracy.

## Code layout and attribution

| Path | Responsibility |
| --- | --- |
| `models/model.py` | UDPReg learned posteriors, distribution matching and patch correspondence readout |
| `lib/unsupervised_loss.py` | Local/cross consistency, spatial/reliable contrastive learning and feature regularization |
| `lib/unsupervised_regularizers.py` | Confidence-weighted KL, spatial negative masks, rigid pseudo-match filtering and bounded feature moments |
| `lib/probabilistic.py` | Local posterior statistics, empirical teachers, transport and self-estimated pose |
| `models/local_posterior.py` | Radius admission, geometric bias and relative interleaved 3D RoPE for clustering |
| `lib/prototype_knn.py` | Bounded exact neighbor search for small prototype banks |
| `lib/pose_teacher.py` | Component-level rigid consensus and robust pose refinement |
| `datasets/generated_views.py` | Half-space augmentations and generated shared identities |
| `scripts/prepare_development_split.py`, `scripts/evaluate_self_view.py` | Cloud-disjoint development splits and generated-view diagnostics |
| `scripts/prepare_partial_study.py` | Reproducible four-arm, one-epoch study configuration |
| `scripts/benchmark_allocator.py` | Paired allocator measurements and validated saved-log summaries |
| `lib/trainer.py` | Unsupervised training, checkpointing and unlabeled validation |
| `models/serialization.py`, `models/serialized_attention.py` | Multi-curve attention and interleaved 3D RoPE |
| `datasets/sparse_collate.py` | Sparse voxel coordinates and full-point inverse maps |
| `scripts/evaluate_registration.py` | OCFNet-style correspondence evaluation and reporting |

The spconv backbone implementation is adapted from [OCFNet](https://github.com/gfmei/OCFNet), with revision/source changes in [UPSTREAM.json](models/ocfnet/UPSTREAM.json). This is architectural code reuse; OCFNet's supervised loss/trainer is not used. Spatial serialization follows the original [MIT-licensed Point Transformer V3 implementation](https://github.com/Pointcept/PointTransformerV3/tree/legacy). The core method starts from the supplied UDPReg manuscript; the loss changes and VICReg-inspired regularizers are described above.

Project-specific C++/CUDA extensions, binaries, and cut-pursuit code have been removed. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source attribution.

The repository is an independent `gfmei/UDPReg` repository. Its active history is consolidated into one parentless `Initial commit`, preserving the original UDPReg author's metadata and the current code snapshot. The sole remote is `origin` at `https://github.com/gfmei/UDPReg.git`; the previous upstream remote and development branches have been removed. Third-party copyrights and licenses remain intact. Earlier experiment reports retain source fingerprints from before consolidation; the corresponding source snapshots remain in the local run directories.

## Citation

```bibtex
@inproceedings{Mei_2023_CVPR,
  author = {Mei, Guofeng and Tang, Hao and Huang, Xiaoshui and Wang, Weijie and Liu, Juan and Zhang, Jian and Van Gool, Luc and Wu, Qiang},
  title = {Unsupervised Deep Probabilistic Approach for Partial Point Cloud Registration},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2023},
  pages = {13611--13620}
}
```
