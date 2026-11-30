"""Scene-level pose synchronisation of pairwise teacher estimates.

Input: teacher rows (pairwise poses + geometric scores) and the point clouds.
Output: one pseudo pose per listed pair, derived from cycle-consistent edges
and pose-graph optimisation, then refined by ICP on the pair itself.

Convention: T_ij maps cloud i (src) into cloud j (tgt); absolute pose P_i maps
cloud i into the scene frame, so T_ij = inv(P_j) @ P_i.
"""
import argparse
import os
import pickle
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
import open3d as o3d  # noqa: E402

REG = o3d.pipelines.registration


def angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def discrepancy(A, B):
    D = np.linalg.inv(A) @ B
    return angle(D[:3, :3]), np.linalg.norm(D[:3, 3])


def load(root, rel, voxel):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.load((Path(root) / rel).with_suffix('.npy')).astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    return pcd


def hypothesis_score(stats):
    return stats['corr_inliers'] * (1 - stats['freespace']) ** 4 * stats['normal_agreement']


def adapt_v2(row):
    """geometry_teacher.py rows carry several verified hypotheses; expose the best as the edge."""
    if 'hypotheses' not in row:
        return row
    row = dict(row)
    if not row.get('ok') or not row['hypotheses']:
        row['ok'] = False
        return row
    ranked = sorted(row['hypotheses'], key=lambda h: -hypothesis_score(h[1]))
    row['transform'] = ranked[0][0]
    row['mutual_inliers'] = hypothesis_score(ranked[0][1])
    row['alternatives'] = [T for T, _ in ranked]
    row['best_stats'] = ranked[0][1]
    return row


def scene_job(job):
    scene, rows, a = job
    rows = [adapt_v2(r) for r in rows]
    started = time.perf_counter()
    nodes = sorted({r['src'] for r in rows} | {r['tgt'] for r in rows})
    nid = {n: i for i, n in enumerate(nodes)}
    T, score = {}, {}
    for r in rows:
        if not r.get('ok'):
            continue
        i, j = nid[r['src']], nid[r['tgt']]
        T[(i, j)] = r['transform']
        T[(j, i)] = np.linalg.inv(r['transform'])
        score[(i, j)] = score[(j, i)] = r['mutual_inliers']
    # Candidate edges and triangle consistency.
    cand = {e for e, s in score.items() if s >= a.min_inliers and e[0] < e[1]}
    adj = defaultdict(set)
    for i, j in cand:
        adj[i].add(j)
        adj[j].add(i)
    support, conflict = defaultdict(int), defaultdict(int)
    for i, j in cand:
        for k in adj[i] & adj[j]:
            # i -> j -> k versus i -> k
            rot, tra = discrepancy(T[(i, k)], T[(j, k)] @ T[(i, j)])
            if rot < a.cycle_rot and tra < a.cycle_trans:
                support[(i, j)] += 1
            else:
                conflict[(i, j)] += 1
    kept = []
    for e in cand:
        s, c = support[e], conflict[e]
        if (s >= a.min_support and s >= c) or (s + c == 0 and score[e] >= a.isolated_inliers):
            kept.append(e)
    # Maximum spanning forest over kept edges (Kruskal).
    parent = list(range(len(nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    weight = {e: score[e] + 50 * support[e] for e in kept}
    tree = []
    for e in sorted(kept, key=lambda e: -weight[e]):
        ri, rj = find(e[0]), find(e[1])
        if ri != rj:
            parent[ri] = rj
            tree.append(e)
    # Initial absolute poses by BFS over the tree from each component root.
    tadj = defaultdict(list)
    for i, j in tree:
        tadj[i].append(j)
        tadj[j].append(i)
    P = [None] * len(nodes)
    comp = [-1] * len(nodes)
    for root in range(len(nodes)):
        if P[root] is not None:
            continue
        P[root] = np.eye(4)
        comp[root] = root
        stack = [root]
        while stack:
            u = stack.pop()
            for v in tadj[u]:
                if P[v] is None:
                    # T_vu maps v into u: P_v = P_u @ T_vu
                    P[v] = P[u] @ T[(v, u)]
                    comp[v] = root
                    stack.append(v)
    # Pose graph optimisation with line process on all kept edges.
    clouds = {}
    if a.optimize and len(kept) > len(tree):
        graph = REG.PoseGraph()
        for p in P:
            graph.nodes.append(REG.PoseGraphNode(p))
        tree_set = set(tree)
        for i, j in kept:
            if comp[i] != comp[j]:
                continue
            for n in (i, j):
                if n not in clouds:
                    clouds[n] = load(a.root, nodes[n], a.graph_voxel)
            info = REG.get_information_matrix_from_point_clouds(clouds[i], clouds[j], 1.5 * a.graph_voxel, T[(i, j)])
            graph.edges.append(REG.PoseGraphEdge(i, j, T[(i, j)], info, uncertain=(i, j) not in tree_set))
        option = REG.GlobalOptimizationOption(max_correspondence_distance=1.5 * a.graph_voxel,
                                              edge_prune_threshold=.25, reference_node=0)
        REG.global_optimization(graph, REG.GlobalOptimizationLevenbergMarquardt(),
                                REG.GlobalOptimizationConvergenceCriteria(), option)
        P = [np.asarray(n.pose).copy() for n in graph.nodes]
    # Per-pair pseudo labels.
    fine = {}
    out = []
    for r in rows:
        i, j = nid[r['src']], nid[r['tgt']]
        rec = dict(index=r['index'], src=r['src'], tgt=r['tgt'], scene=scene,
                   pair_inliers=r.get('mutual_inliers', 0), pair_transform=r.get('transform'))
        if comp[i] != comp[j]:
            rec.update(status='disconnected')
            out.append(rec)
            continue
        G = np.linalg.inv(P[j]) @ P[i]
        for n in (i, j):
            if n not in fine:
                fine[n] = load(a.root, nodes[n], a.fine_voxel)
        icp = REG.registration_icp(fine[i], fine[j], 2 * a.fine_voxel, G,
                                   REG.TransformationEstimationPointToPlane(), REG.ICPConvergenceCriteria(max_iteration=30))
        icp = REG.registration_icp(fine[i], fine[j], a.fine_voxel, np.asarray(icp.transformation),
                                   REG.TransformationEstimationPointToPlane(), REG.ICPConvergenceCriteria(max_iteration=30))
        F = np.asarray(icp.transformation).copy()
        drift_rot, drift_trans = discrepancy(G, F)
        agree = None
        if r.get('ok'):
            agree = False
            for alt in r.get('alternatives', [r['transform']]):
                pr, pt = discrepancy(G, alt)
                agree |= bool(pr < a.cycle_rot and pt < a.cycle_trans)
        rec.update(status='graph', graph_transform=G, transform=F, icp_fitness=float(icp.fitness),
                   icp_rmse=float(icp.inlier_rmse), drift_rot=float(drift_rot), drift_trans=float(drift_trans),
                   pairwise_agrees=agree, edge_kept=(min(i, j), max(i, j)) in set(kept),
                   component_size=sum(c == comp[i] for c in comp))
        out.append(rec)
    return dict(scene=scene, rows=out, nodes=len(nodes), candidates=len(cand), kept=len(kept),
                tree=len(tree), components=len(set(comp)), seconds=time.perf_counter() - started)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--min-inliers', type=float, default=25, help='minimum verified edge score')
    p.add_argument('--isolated-inliers', type=float, default=80)
    p.add_argument('--min-support', type=int, default=1, help='consistent triangles required per kept edge')
    p.add_argument('--cycle-rot', type=float, default=5.)
    p.add_argument('--cycle-trans', type=float, default=.15)
    p.add_argument('--graph-voxel', type=float, default=.05)
    p.add_argument('--fine-voxel', type=float, default=.025)
    p.add_argument('--no-optimize', dest='optimize', action='store_false')
    a = p.parse_args()
    rows = pickle.load(open(a.teacher, 'rb'))['rows']
    scenes = defaultdict(list)
    for r in rows:
        scenes[Path(r['src']).parent.name].append(r)
    jobs = sorted(((s, rs, a) for s, rs in scenes.items()), key=lambda j: -len(j[1]))
    results = []
    with Pool(a.workers) as pool:
        for res in pool.imap_unordered(scene_job, jobs):
            results.append(res)
            print(f"{res['scene'][:40]:40s} nodes={res['nodes']:3d} cand={res['candidates']:4d} kept={res['kept']:4d} "
                  f"comps={res['components']:3d} {res['seconds']:.0f}s", flush=True)
    pickle.dump(dict(scenes=results, settings=vars(a)), open(a.output, 'wb'))


if __name__ == '__main__':
    main()
