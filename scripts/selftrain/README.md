# Self-training with a frozen geometry teacher

These scripts build pseudo labels for unsupervised UDPReg training. A
geometry-only teacher estimates a pose for each training pair. The GMM model
then trains with this pose in place of its own estimate. Registration
uses the GMM method (`--method udp`). The teacher is used only during training.

Pair lists contain only `src`/`tgt` filenames.

## Training losses

`configs/train/indoor_selftrain.yaml` keeps the GMM objectives active:

| Weight | Objective |
| --- | --- |
| `w_self_consistency: 1.0` | Per-cloud GMM posterior vs. local transport assignment |
| `w_cross_consistency: 1.0` | Shared-component posterior consistency under the teacher pose |
| `w_cross_pseudo: 0.5` | Contrast of GMM components matched under the teacher pose |
| `w_local_contrastive: 0.1` | Component prototype vs. its representative point |
| `w_pseudo_view: 2.5` | Point contrast on teacher point pairs (labelled pairs) |
| `w_teacher_overlap: 1.0` | Overlap head targets from teacher-pose visibility |
| `w_self_view: 5.0`, `w_self_view_overlap: 0.2` | Generated views for pairs without a teacher label |
| `w_feature_variance: 0.1`, `w_feature_covariance: 0.01` | Descriptor regularization |

`frozen_pose_teacher: true` with `frozen_pose_fallback: none` disables the
cross-consistency term for unlabelled real pairs. These pairs are replaced
by generated views, whose pose is the exact identity.

## One round

Round 1 starts from an unsupervised UDPReg checkpoint trained with
`configs/train/indoor.yaml`, the GMM objectives and generated views. It
uses the FPFH-only teacher, so it skips step 2. Later rounds fuse the
previous round's last checkpoint into the teacher.

```bash
DATA=$UDPREG_DATA_ROOT          # 2 cm voxel cache, see the main README
WORK=data/selftrain
S=scripts/selftrain

# 1. Filename-only pair lists, plus four scene-preserving shards.
python $S/make_pair_list.py --info configs/indoor/train_info.pkl \
  --output $WORK/train_pairs.pkl --shards 4
python $S/make_pair_list.py --info configs/indoor/val_info.pkl \
  --output $WORK/val_pairs.pkl

# 2. Later rounds only: GMM correspondences from the previous last checkpoint.
python $S/extract_gmm_correspondences.py --config configs/train/indoor_selftrain.yaml \
  --checkpoint $PREVIOUS_LAST_CHECKPOINT --pairs $WORK/train_pairs.pkl \
  --indices $WORK/train_pairs_shard$K.npy --root $DATA \
  --output $WORK/corr_shard$K.pkl

# 3. Pairwise geometry teacher (CPU). Omit --extra-corr in round 1.
python $S/geometry_teacher.py --pairs $WORK/train_pairs.pkl --root $DATA \
  --indices $WORK/train_pairs_shard$K.npy --workers 24 \
  --extra-corr $WORK/corr_shard$K.pkl --output $WORK/teacher_shard$K.pkl

# 4. Scene pose graph with cycle consistency (CPU).
python $S/pose_graph_labels.py --teacher $WORK/teacher_shard$K.pkl --root $DATA \
  --min-inliers 40 --isolated-inliers 150 --workers 24 \
  --output $WORK/graph_shard$K.pkl

# 5. Frozen teacher file (default: graph drift < 2 deg / 5 cm, ICP fitness >= 0.05).
python $S/make_teacher_file.py --graph $WORK/graph_shard{0,1,2,3}.pkl \
  --pairs $WORK/train_pairs.pkl --root $DATA --output $WORK/teacher_round$N.pkl
```

Run steps 2–4 once per shard (`K=0..3`). Before training, set
`pseudo_view_info` in the config to the new teacher file. Set `max_epoch` to
the starting checkpoint's epoch plus the number of epochs to train (three per
round). Then continue training and evaluate the last epoch:

```bash
python main.py configs/train/indoor_selftrain.yaml --root "$DATA" --device cuda \
  --pretrain $PREVIOUS_LAST_CHECKPOINT --snapshot-dir snapshot/selftrain_round$N

python scripts/evaluate_registration.py --config configs/train/indoor_selftrain.yaml \
  --checkpoint snapshot/selftrain_round$N/checkpoints/model_latest.pth --root "$DATA" \
  --benchmark 3DLoMatch --method udp --correspondences 1000 --seed 0 \
  --output results/round$N/3DLoMatch
```

`--pretrain` restores the checkpoint's optimizer and scheduler state, including
its learning rate. Set `w_teacher_overlap: 0` in round 1 and 1.0 in later rounds.
