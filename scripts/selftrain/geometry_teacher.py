"""Geometry-only pairwise pose teacher for self-training.

  * FPFH features with normals oriented towards the fragment's reference camera
    (origin), so signatures and point-to-plane ICP use consistent normal signs;
  * SC2-PCR style second-order spatial-compatibility hypotheses (Chen et al.,
    CVPR 2022) in addition to Open3D RANSAC, keeping several distinct poses;
  * optional learned correspondences (`--extra-corr`, from
    extract_gmm_correspondences.py) are fused with the FPFH matches;
  * every hypothesis is ICP-refined and verified with dense overlap, normal
    agreement and a free-space (visibility) violation test in both cameras.

Without `--extra-corr` only FPFH matches are used.
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '2')
import open3d as o3d  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
REG = o3d.pipelines.registration
_A = None
_CACHE = {}
_EXTRA = {}  # pair index -> learned correspondences (loaded before forking workers)


# ---------------------------------------------------------------- features
def _pcd(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return pcd


def _normals(pcd, radius):
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    return pcd


def features(rel):
    if rel in _CACHE:
        return _CACHE[rel]
    raw = np.load((Path(_A.root) / rel).with_suffix('.npy')).astype(np.float64)
    full = _pcd(raw)
    v = _A.voxel
    down = _normals(full.voxel_down_sample(v), 2 * v)
    fpfh = REG.compute_fpfh_feature(down, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * v, max_nn=100))
    fine = _normals(full.voxel_down_sample(_A.fine_voxel), 4 * _A.fine_voxel)
    depth = depth_image(np.asarray(fine.points))
    if len(_CACHE) > 48:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[rel] = dict(down=down, fpfh=fpfh, feat=np.asarray(fpfh.data).T.astype(np.float32),
                       xyz=np.asarray(down.points), fine=fine, depth=depth)
    return _CACHE[rel]


# ---------------------------------------------------------------- visibility
F, W, H = 575. / 4, 160, 120  # coarse virtual camera of the fragment's reference frame


def project(points):
    z = points[:, 2]
    ok = z > .2
    u = np.full(len(points), -1)
    v = np.full(len(points), -1)
    u[ok] = np.floor(F * points[ok, 0] / z[ok] + W / 2).astype(int)
    v[ok] = np.floor(F * points[ok, 1] / z[ok] + H / 2).astype(int)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, ok


def depth_image(points):
    u, v, z, ok = project(points)
    depth = np.full((H, W), np.inf)
    np.minimum.at(depth, (v[ok], u[ok]), z[ok])
    return depth


def freespace_violation(points_in_other_frame, other_depth, margin):
    """Fraction of points that land in space the other camera observed as empty."""
    u, v, z, ok = project(points_in_other_frame)
    if ok.sum() < 20:
        return 0., int(ok.sum())
    d = other_depth[v[ok], u[ok]]
    seen = np.isfinite(d)
    if seen.sum() < 20:
        return 0., int(seen.sum())
    return float((z[ok][seen] < d[seen] - margin).mean()), int(seen.sum())


# ---------------------------------------------------------------- SC2-PCR
def weighted_svd(src, tgt, w):
    """Batched weighted Kabsch: src,tgt [B,k,3], w [B,k] -> R [B,3,3], t [B,3]."""
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-12)
    cs, ct = (w[..., None] * src).sum(1), (w[..., None] * tgt).sum(1)
    A = (src - cs[:, None]) * w[..., None]
    Hm = A.transpose(1, 2) @ (tgt - ct[:, None])
    U, _, Vt = torch.linalg.svd(Hm)
    V = Vt.transpose(1, 2)
    d = torch.det(V @ U.transpose(1, 2))
    D = torch.diag_embed(torch.stack((torch.ones_like(d), torch.ones_like(d), d), -1))
    R = V @ D @ U.transpose(1, 2)
    return R, ct - (R @ cs[..., None])[..., 0]


def leading_eigvec(M, iters=15):
    v = torch.ones(M.shape[:-1], dtype=M.dtype)
    for _ in range(iters):
        v = (M @ v[..., None])[..., 0]
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return v


def sc2_hypotheses(s, t, d_thre, inlier_th, n_seeds=100, k=30):
    s, t = torch.as_tensor(s, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32)
    n = len(s)
    if n < 6:
        return []
    Hc = ((torch.cdist(s, s) - torch.cdist(t, t)).abs() < d_thre).float()
    Hc.fill_diagonal_(0)
    sc2 = Hc * (Hc @ Hc)
    score = leading_eigvec(sc2)
    # spatial NMS of seeds on source coordinates
    order = torch.argsort(score, descending=True)
    seeds, taken = [], torch.zeros(n, dtype=torch.bool)
    dist_s = torch.cdist(s, s)
    for i in order.tolist():
        if taken[i]:
            continue
        seeds.append(i)
        taken |= dist_s[i] < d_thre
        if len(seeds) >= n_seeds:
            break
    seeds = torch.as_tensor(seeds)
    kk = min(k, n - 1)
    nbr = torch.topk(sc2[seeds], kk, dim=-1).indices
    idx = torch.cat((seeds[:, None], nbr), 1)
    local = sc2[idx[:, :, None], idx[:, None, :]]
    w = leading_eigvec(local)
    R, tr = weighted_svd(s[idx], t[idx], w + 1e-6)
    res = ((s[None] @ R.transpose(1, 2) + tr[:, None]) - t[None]).norm(dim=-1)
    inl = res < inlier_th
    counts = inl.sum(-1)
    # refine each hypothesis on its own inliers (2 rounds)
    for _ in range(2):
        w2 = inl.float()
        R, tr = weighted_svd(s[None].expand(len(R), -1, -1), t[None].expand(len(R), -1, -1), w2 + 1e-9)
        res = ((s[None] @ R.transpose(1, 2) + tr[:, None]) - t[None]).norm(dim=-1)
        inl = res < inlier_th
        counts = inl.sum(-1)
    out = []
    for j in torch.argsort(counts, descending=True).tolist():
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R[j].numpy(), tr[j].numpy()
        out.append((int(counts[j]), T))
    return out


def distinct(hyps, rot_deg=5., trans=.1, limit=4):
    kept = []
    for c, T in hyps:
        ok = True
        for _, U in kept:
            D = np.linalg.inv(U) @ T
            ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
            if ang < rot_deg and np.linalg.norm(D[:3, 3]) < trans:
                ok = False
                break
        if ok:
            kept.append((c, T))
        if len(kept) >= limit:
            break
    return kept


# ---------------------------------------------------------------- matching
def correspondences(fs, ft, max_corr):
    """Union of forward/backward feature nearest neighbours, ranked by ratio test."""
    a, b = torch.as_tensor(fs), torch.as_tensor(ft)
    out = []
    for x, y, flip in ((a, b, False), (b, a, True)):
        d = torch.cdist(x, y)
        top = torch.topk(d, 2, largest=False)
        ratio = top.values[:, 0] / top.values[:, 1].clamp(min=1e-9)
        idx = torch.arange(len(x))
        pairs = torch.stack((idx, top.indices[:, 0]), -1)
        if flip:
            pairs = pairs.flip(-1)
        out.append((pairs, ratio))
    pairs = torch.cat([p for p, _ in out])
    ratio = torch.cat([r for _, r in out])
    key = pairs[:, 0] * (len(b) + 1) + pairs[:, 1]
    order = torch.argsort(ratio)
    _, first = np.unique(key[order].numpy(), return_index=True)
    sel = order[torch.as_tensor(np.sort(first))]
    sel = sel[torch.argsort(ratio[sel])][:max_corr]
    return pairs[sel].numpy()


# ---------------------------------------------------------------- verification
def verify(S, Tt, T):
    a = _A.fine_voxel
    icp = REG.registration_icp(S['fine'], Tt['fine'], 2 * a, T, REG.TransformationEstimationPointToPlane(),
                               REG.ICPConvergenceCriteria(max_iteration=30))
    icp = REG.registration_icp(S['fine'], Tt['fine'], a, np.asarray(icp.transformation),
                               REG.TransformationEstimationPointToPlane(), REG.ICPConvergenceCriteria(max_iteration=30))
    T = np.asarray(icp.transformation).copy()
    ps, pt = np.asarray(S['fine'].points), np.asarray(Tt['fine'].points)
    ns, nt = np.asarray(S['fine'].normals), np.asarray(Tt['fine'].normals)
    Ti = np.linalg.inv(T)
    s_in_t = ps @ T[:3, :3].T + T[:3, 3]
    t_in_s = pt @ Ti[:3, :3].T + Ti[:3, 3]
    tree_t = o3d.geometry.KDTreeFlann(Tt['fine'])
    r = 1.5 * a
    hit, agree = 0, 0
    sample = np.arange(0, len(s_in_t), 2)
    rn = ns @ T[:3, :3].T
    for i in sample:
        k, idx, _ = tree_t.search_hybrid_vector_3d(s_in_t[i], r, 1)
        if k:
            hit += 1
            agree += float(rn[i] @ nt[idx[0]]) > .8  # oriented normals: sign matters
    overlap_s = hit / max(1, len(sample))
    normal_agree = agree / max(1, hit)
    tree_s = o3d.geometry.KDTreeFlann(S['fine'])
    sample_t = np.arange(0, len(t_in_s), 2)
    hit_t = sum(tree_s.search_hybrid_vector_3d(t_in_s[i], r, 1)[0] > 0 for i in sample_t)
    overlap_t = hit_t / max(1, len(sample_t))
    fs1, n1 = freespace_violation(s_in_t, Tt['depth'], _A.fs_margin)
    fs2, n2 = freespace_violation(t_in_s, S['depth'], _A.fs_margin)
    # feature-correspondence support of the refined pose
    return T, dict(icp_fitness=float(icp.fitness), icp_rmse=float(icp.inlier_rmse), overlap_src=overlap_s,
                   overlap_tgt=overlap_t, normal_agreement=normal_agree, freespace=max(fs1, fs2),
                   freespace_src=fs1, freespace_tgt=fs2, visible_src=n1, visible_tgt=n2)


def work(item):
    index, src_rel, tgt_rel = item
    started = time.perf_counter()
    try:
        S, Tt = features(src_rel), features(tgt_rel)
        v = _A.voxel
        corr = correspondences(S['feat'], Tt['feat'], _A.max_corr)
        cs, ct = S['xyz'][corr[:, 0]], Tt['xyz'][corr[:, 1]]
        n_fpfh = len(cs)
        extra = _EXTRA.get(int(index))
        if extra is not None:
            # learned correspondences complement FPFH: union enters SC2 and the inlier counts
            parts_s, parts_t = [cs], [ct]
            budget, used = _A.extra_max, 0
            for key, score in (('udp', 'udp_conf'), ('feat', 'feat_sim')):
                es, et, sc = extra[key + '_src'], extra[key + '_tgt'], extra[score]
                take = np.argsort(-sc)[:budget // 2 if key == 'udp' else budget - used]
                used += len(take)
                parts_s.append(es[take].astype(np.float64))
                parts_t.append(et[take].astype(np.float64))
            cs, ct = np.concatenate(parts_s), np.concatenate(parts_t)
        hyps = sc2_hypotheses(cs, ct, _A.sc2_dthre, _A.inlier_th, _A.seeds, _A.k)
        o3d.utility.random.seed(int(index) + 17)
        ransac = REG.registration_ransac_based_on_feature_matching(
            S['down'], Tt['down'], S['fpfh'], Tt['fpfh'], False, 1.5 * v,
            REG.TransformationEstimationPointToPoint(False), 3,
            [REG.CorrespondenceCheckerBasedOnEdgeLength(.9), REG.CorrespondenceCheckerBasedOnDistance(1.5 * v)],
            REG.RANSACConvergenceCriteria(_A.ransac_iterations, .9999))
        Tr = np.asarray(ransac.transformation).copy()
        res = np.linalg.norm(cs @ Tr[:3, :3].T + Tr[:3, 3] - ct, axis=1)
        hyps.append((int((res < _A.inlier_th).sum()), Tr))
        hyps.sort(key=lambda h: -h[0])
        cands = distinct(hyps, limit=_A.hypotheses)
        results = []
        for count, T0 in cands:
            T, stats = verify(S, Tt, T0)
            res = np.linalg.norm(cs @ T[:3, :3].T + T[:3, 3] - ct, axis=1)
            inl = res < _A.inlier_th
            stats.update(corr_inliers=int(inl.sum()), seed_inliers=count,
                         fpfh_inliers=int(inl[:n_fpfh].sum()), learned_inliers=int(inl[n_fpfh:].sum()))
            results.append((T, stats))
        return dict(index=int(index), src=src_rel, tgt=tgt_rel, ok=True, correspondences=len(corr),
                    hypotheses=results, seconds=time.perf_counter() - started)
    except Exception as error:
        return dict(index=int(index), src=src_rel, tgt=tgt_rel, ok=False, error=repr(error),
                    seconds=time.perf_counter() - started)


def init(args):
    global _A
    _A = args


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--indices', default=None)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--voxel', type=float, default=.05)
    p.add_argument('--fine-voxel', type=float, default=.025)
    p.add_argument('--max-corr', type=int, default=3000)
    p.add_argument('--sc2-dthre', type=float, default=.1)
    p.add_argument('--inlier-th', type=float, default=.1)
    p.add_argument('--seeds', type=int, default=100)
    p.add_argument('--k', type=int, default=30)
    p.add_argument('--hypotheses', type=int, default=4)
    p.add_argument('--ransac-iterations', type=int, default=1000000)
    p.add_argument('--fs-margin', type=float, default=.1)
    p.add_argument('--extra-corr', nargs='*', default=[], help='learned correspondence pickles to fuse')
    p.add_argument('--extra-max', type=int, default=1500)
    args = p.parse_args()
    for path in args.extra_corr:
        _EXTRA.update(pickle.load(open(path, 'rb'))['correspondences'])
    print(f'learned correspondences for {len(_EXTRA)} pairs', flush=True)
    info = pickle.load(open(args.pairs, 'rb'))
    src, tgt = list(info['src']), list(info['tgt'])
    del info
    indices = np.load(args.indices) if args.indices else np.arange(len(src))
    order = sorted(indices.tolist(), key=lambda i: (src[i], tgt[i]))
    items = [(i, src[i], tgt[i]) for i in order]
    rows, started = [], time.time()
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for n, row in enumerate(pool.imap(work, items, chunksize=2)):
            rows.append(row)
            if (n + 1) % 200 == 0:
                print(f'{n + 1}/{len(items)} pairs, {time.time() - started:.0f}s', flush=True)
    rows.sort(key=lambda r: r['index'])
    pickle.dump(dict(rows=rows, settings=vars(args)), open(args.output, 'wb'))
    print(f'done {len(rows)} pairs in {time.time() - started:.0f}s, failures {sum(not r["ok"] for r in rows)}',
          flush=True)


if __name__ == '__main__':
    main()
