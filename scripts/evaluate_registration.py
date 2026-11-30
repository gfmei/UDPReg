"""Evaluate a trained model on full voxelized 3DMatch/3DLoMatch point clouds."""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import pickle
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict
from tqdm import tqdm

from datasets.dataloader import collate_fn_descriptor
from datasets.indoor import IndoorDataset
from lib.benchmark import read_trajectory, read_trajectory_info
from lib.clulib import fogmm
from lib.registration_metrics import pose_errors, redwood_error_squared
from lib.utils import load_config, setup_seed
from models import build_model


def stratified_indices(info, count, seed):
    if not count or count >= len(info['src']):
        return np.arange(len(info['src']))
    groups = defaultdict(list)
    for index, path in enumerate(info['src']):
        groups[Path(path).parent.name].append(index)
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(group).tolist() for _, group in sorted(groups.items())]
    selected = []
    for offset in range(max(map(len, shuffled))):
        for group in shuffled:
            if offset < len(group):
                selected.append(group[offset])
                if len(selected) == count:
                    return np.sort(selected)
    return np.sort(selected)


def ground_truth_map(split):
    result = {}
    for folder in sorted((Path('configs/benchmarks') / split).iterdir()):
        keys, transforms = read_trajectory(str(folder / 'gt.log'))
        _, information = read_trajectory_info(str(folder / 'gt.info'))
        if len(transforms) != len(information):
            raise ValueError(f'ground-truth/information count mismatch in {folder}')
        for key, transform, info in zip(keys, transforms, information):
            result[(folder.name, int(key[0]), int(key[1]))] = (transform, info)
    return result


def select_points(points, features, scores, count, rng):
    if len(points) < count:
        # Sample with replacement to keep a fixed keypoint budget on small fragments.
        indices = torch.as_tensor(rng.choice(len(points), count, replace=True), device=points.device)
        points, features = points[indices], features[indices]
    elif len(points) > count:
        weights = scores.detach().cpu().numpy().astype(np.float64).clip(min=1e-12)
        indices = rng.choice(len(points), count, replace=False, p=weights / weights.sum())
        indices = torch.as_tensor(indices, device=points.device)
        points, features = points[indices], features[indices]
    return points, F.normalize(features.float(), dim=-1)


def evaluate(args):
    import open3d as o3d
    if args.keypoints < 1 or args.max_pairs < 0 or getattr(args,'descriptor_keypoints',5000) < 1:
        raise ValueError('correspondence/keypoint budget must be positive; max-pairs must be nonnegative')
    config = EasyDict(load_config(args.config))
    config.setdefault('training_regime', 'unsupervised')
    config.update(getattr(args, 'config_overrides', {}))
    if getattr(args,'neighbor_backend',None):
        config.gmm_neighbor_backend=args.neighbor_backend
    if getattr(args,'registration_readout',None):
        config.registration_readout=args.registration_readout
    if getattr(args, 'component_matching', None):
        config.registration_component_matching = args.component_matching
    if getattr(args, 'superpoint_matching', None) is not None:
        config.superpoint_matching = args.superpoint_matching
    config.update(mode='val', compute_superpoints=False, w_superpoint_consistency=0., max_input_points=0)
    if args.root:
        config.root = args.root
    setup_seed(args.seed)
    torch.set_num_threads(args.threads)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    device = torch.device(args.device)
    unsupervised = config.get('training_regime') == 'unsupervised'
    args.method = args.method or ('udp' if unsupervised else 'points')
    refit = getattr(args, 'refit_correspondences', False)
    if refit and args.method not in ('udp', 'mnn'):
        raise ValueError('Correspondence refitting requires --method udp or mnn')
    rotation_views = getattr(args, 'rotation_views', 1)
    ransac_validation = getattr(args, 'ransac_validation', 'full')
    if ransac_validation != 'full' and args.method not in ('udp', 'mnn'):
        raise ValueError('Alternative validation requires --method udp or mnn')
    if ransac_validation == 'fixed' and refit:
        raise ValueError('Fixed-pair RANSAC already performs correspondence-only local refitting')
    if rotation_views != 1 and args.method != 'mnn':
        raise ValueError('Rotation averaging requires --method mnn')
    if args.method in ('udp','mnn') and not unsupervised:
        raise ValueError('Unsupervised correspondence evaluation requires an unsupervised UDPReg checkpoint/config.')
    if unsupervised:
        from models.model import UDPReg
        model = UDPReg(config).to(device).eval()
    else:
        model = build_model(config).to(device).eval()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if unsupervised and state.get('training_regime') != 'unsupervised':
        raise ValueError('Checkpoint is not verified as unsupervised; supervised weights cannot be used as an unsupervised result.')
    model.load_state_dict(state['state_dict'])
    checkpoint_epoch = state.get('epoch')
    del state
    with open(f'configs/indoor/{args.benchmark}.pkl', 'rb') as handle:
        full_info = pickle.load(handle)
    indices = stratified_indices(full_info, args.max_pairs, args.seed)
    info = {key: [value[i] for i in indices] for key, value in full_info.items()}
    dataset = IndoorDataset(info, config, data_augmentation=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=args.workers,
        pin_memory=device.type == 'cuda', persistent_workers=args.workers > 0,
        collate_fn=partial(collate_fn_descriptor, config=config))
    truth = ground_truth_map(args.benchmark)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    rows, transforms = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with torch.inference_mode(), (args.output / 'pairs.jsonl').open('w') as pairs_file:
        for index, batch in enumerate(tqdm(loader, desc=args.benchmark + '/' + args.method)):
            unrotated_batch = batch if rotation_views > 1 else None
            source_path, target_path = Path(info['src'][index]), Path(info['tgt'][index])
            scene = source_path.parent.name
            source_id, target_id = int(source_path.stem.split('_')[-1]), int(target_path.stem.split('_')[-1])
            gt, information = truth[(scene, target_id, source_id)]
            tick = time.perf_counter()
            batch = {key: [value.to(device, non_blocking=True) for value in item] if isinstance(item, list)
                     else item.to(device, non_blocking=True) for key, item in batch.items()}
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            inference_started = time.perf_counter()
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda' and not args.no_amp):
                output = model(batch) if args.method == 'udp' else None
                if output is not None:
                    features, overlap = output['features'], output['overlap']
                    saliency = torch.ones_like(overlap)
                else:
                    if rotation_views > 1:
                        from lib.rotation_averaging import rotation_average_encoding
                        features, overlap, saliency = rotation_average_encoding(
                            model, unrotated_batch, config, rotation_views, device)
                    else:
                        features, overlap, saliency = model.encode(batch) if unsupervised else model(batch)
            features = F.normalize(features.float(), dim=-1)
            scores = overlap.float() if unsupervised else overlap.float() * saliency.float()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            inference_seconds = time.perf_counter() - inference_started
            split = int(batch['stack_lengths'][0][0])
            points = batch['points'][0]
            source, target = points[:split], points[split:]
            source_features, target_features = features[:split], features[split:]
            rng = np.random.default_rng(args.seed + int(indices[index]))
            matching_started = time.perf_counter()
            matches = None
            predicted_correspondences = None
            if args.method in ('udp','mnn'):
                if args.method == 'udp':
                    pairs, confidence = model.point_correspondences(output)
                else:
                    from lib.descriptor_matching import descriptor_correspondences
                    pairs,confidence=descriptor_correspondences(
                        dict(points=source,features=source_features),dict(points=target,features=target_features),
                        keypoints=getattr(args,'descriptor_keypoints',5000),seed=args.seed+int(indices[index]))
                predicted_correspondences = len(pairs)
                if len(pairs) > args.keypoints:
                    if args.method == 'mnn':
                        take = confidence.topk(args.keypoints).indices
                    else:
                        probability = confidence.cpu().numpy().astype(np.float64).clip(min=1e-12)
                        take = rng.choice(len(pairs), args.keypoints, replace=False, p=probability / probability.sum())
                        take = torch.as_tensor(take,device=pairs.device)
                    pairs, confidence = pairs[take], confidence[take]
                matches = pairs.cpu().numpy().astype(np.int32)
                a, b = source.cpu().numpy(), target.cpu().numpy()
                if len(matches):
                    aligned = a[matches[:, 0]] @ gt[:3, :3].T + gt[:3, 3]
                    inlier_ratio = float((np.linalg.norm(aligned - b[matches[:, 1]], axis=-1) < .1).mean())
                else:
                    inlier_ratio = 0.
                source_keys, target_keys = source[pairs[:, 0]], target[pairs[:, 1]]
            else:
                source_keys, source_desc = select_points(source, source_features, scores[:split], args.keypoints, rng)
                target_keys, target_desc = select_points(target, target_features, scores[split:], args.keypoints, rng)
                a, b = source_keys.cpu().numpy(), target_keys.cpu().numpy()
                da, db = source_desc.cpu().numpy(), target_desc.cpu().numpy()
                nearest = np.concatenate([(chunk @ db.T).argmax(-1) for chunk in np.array_split(da, max(1, (len(da) + 255) // 256))])
                aligned = a @ gt[:3, :3].T + gt[:3, 3]
                inlier_ratio = float((np.linalg.norm(aligned - b[nearest], axis=-1) < .1).mean())
            matching_seconds = time.perf_counter() - matching_started
            gmm_seconds = 0.
            gmm_used = args.method == 'udp'
            if args.method == 'gmm':
                gmm_started = time.perf_counter()
                pooled = []
                for cloud, feats, score in ((source, source_features, scores[:split]), (target, target_features, scores[split:])):
                    centers, descriptors, mass = fogmm(cloud[None], score[None], [feats[None]], None, [1.], ['cos'],
                        n_clus=args.clusters, iters=args.gmm_iterations, knn_k=args.gmm_k,
                        grid_size=config.input_voxel_size, candidate_window=args.gmm_window)
                    active = mass[0] > 1e-8
                    pooled.append((centers[0, active], F.normalize(descriptors[0][0, active], dim=-1)))
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                gmm_seconds = time.perf_counter() - gmm_started
                if min(len(item[0]) for item in pooled) >= 3:
                    a, da = [item.cpu().numpy() for item in pooled[0]]
                    b, db = [item.cpu().numpy() for item in pooled[1]]
                    gmm_used = True
            if ransac_validation == 'matched':
                from lib.ransac_validation import matched_validation_clouds
                a, b, matches = matched_validation_clouds(a, b, matches)
            source_pcd, target_pcd = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
            source_pcd.points, target_pcd.points = o3d.utility.Vector3dVector(a), o3d.utility.Vector3dVector(b)
            o3d.utility.random.seed(args.seed + int(indices[index]))
            ransac_started = time.perf_counter()
            criteria = o3d.pipelines.registration.RANSACConvergenceCriteria(args.ransac_iterations, .999)
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint(False)
            checkers = [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(.9),
                        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(args.ransac_distance)]
            has_matches = matches is None or len(matches) >= 3
            candidate_choice, candidate_support = None, None
            if ransac_validation == 'fixed' and has_matches:
                from lib.paired_ransac import paired_ransac
                prediction = paired_ransac(a, b, matches, seed=args.seed + int(indices[index]),
                                          iterations=args.ransac_iterations, radius=args.ransac_distance)
            elif matches is not None and has_matches:
                registration = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                    source_pcd, target_pcd, o3d.utility.Vector2iVector(matches), args.ransac_distance,
                    estimation, 3, checkers, criteria)
                prediction = np.asarray(registration.transformation)
                if ransac_validation == 'consensus':
                    from lib.ransac_validation import matched_validation_clouds, select_correspondence_pose
                    matched_a, matched_b, local = matched_validation_clouds(a, b, matches)
                    matched_source, matched_target = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
                    matched_source.points = o3d.utility.Vector3dVector(matched_a)
                    matched_target.points = o3d.utility.Vector3dVector(matched_b)
                    o3d.utility.random.seed(args.seed + int(indices[index]))
                    alternative = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                        matched_source, matched_target, o3d.utility.Vector2iVector(local), args.ransac_distance,
                        estimation, 3, checkers, criteria)
                    prediction, candidate_choice, candidate_support = select_correspondence_pose(
                        a, b, matches, confidence.cpu().numpy(),
                        [prediction, np.asarray(alternative.transformation)], args.ransac_distance)
            elif matches is not None:
                prediction = np.eye(4)
            else:
                source_embedding, target_embedding = o3d.pipelines.registration.Feature(), o3d.pipelines.registration.Feature()
                source_embedding.data, target_embedding.data = da.T.astype(np.float64), db.T.astype(np.float64)
                registration = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                    source_pcd, target_pcd, source_embedding, target_embedding, True, args.ransac_distance,
                    estimation, 3, checkers, criteria)
                prediction = np.asarray(registration.transformation)
            ransac_seconds = time.perf_counter() - ransac_started
            if refit:
                from lib.correspondence_refit import refit_correspondence_pose
                refit_started = time.perf_counter()
                prediction = refit_correspondence_pose(a, b, matches, prediction, args.ransac_distance)
                refit_seconds = time.perf_counter() - refit_started
            rotation_error, translation_error = pose_errors(prediction, gt)
            error = float(np.sqrt(max(0, redwood_error_squared(np.linalg.inv(gt) @ prediction, information))))
            row = dict(index=int(indices[index]), scene=scene, source=str(source_path), target=str(target_path),
                       source_points=len(source), target_points=len(target), inlier_ratio=inlier_ratio,
                       source_local_coverage=float(output['source']['local_coverage'].float().mean()) if output is not None else None,
                       target_local_coverage=float(output['target']['local_coverage'].float().mean()) if output is not None else None,
                       source_keypoints=len(source_keys), target_keypoints=len(target_keys),
                       source_registration_points=len(a), target_registration_points=len(b), gmm_used=gmm_used,
                       predicted_correspondences=predicted_correspondences,
                       ransac_correspondences=len(matches) if matches is not None else None,
                       feature_match_success=inlier_ratio > .05, registration_success=has_matches and error <= .2,
                       registration_eligible=source_id - target_id > 1,
                       information_valid=bool(information[0, 0] > 0),
                       information_rmse=error if np.isfinite(error) else None,
                       rotation_error_degrees=rotation_error, translation_error_meters=translation_error,
                       inference_seconds=inference_seconds, matching_seconds=matching_seconds, gmm_seconds=gmm_seconds,
                       ransac_seconds=ransac_seconds, model_and_registration_seconds=time.perf_counter() - tick)
            if refit:
                row['correspondence_refit_seconds'] = refit_seconds
            if ransac_validation == 'consensus':
                row['ransac_candidate_choice'] = candidate_choice
                row['ransac_candidate_support'] = candidate_support.tolist() if candidate_support is not None else None
            rows.append(row)
            transforms.append(prediction)
            pairs_file.write(json.dumps(row) + '\n')
            pairs_file.flush()
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row['scene']].append(row)
    scenes = {}
    for scene, items in by_scene.items():
        eligible = [row for row in items if row['registration_eligible']]
        successful = [row for row in eligible if row['registration_success']]
        scenes[scene] = dict(pairs=len(items), eligible_pairs=len(eligible),
            successful_pairs=len(successful),
            successful_mean_rre_degrees=float(np.mean([row['rotation_error_degrees'] for row in successful])) if successful else None,
            successful_mean_rte_meters=float(np.mean([row['translation_error_meters'] for row in successful])) if successful else None,
            registration_recall=float(np.mean([row['registration_success'] for row in eligible])) if eligible else None,
            feature_match_recall=float(np.mean([row['feature_match_success'] for row in items])))
    scene_recalls = [row['registration_recall'] for row in scenes.values() if row['registration_recall'] is not None]
    summary = dict(benchmark=args.benchmark, backbone=config.get('backbone', 'spconv'),
        training_regime=config.get('training_regime', 'supervised_legacy'),
        method=args.method, checkpoint=str(args.checkpoint.resolve()),
        checkpoint_epoch=checkpoint_epoch, evaluated_pairs=len(rows), total_benchmark_pairs=len(full_info['src']),
        full_benchmark=len(rows) == len(full_info['src']), input_voxel_size=config.input_voxel_size,
        uninformative_ground_truth_pairs=sum(not row['information_valid'] for row in rows),
        input_voxel_method=config.get('input_voxel_method', 'barycenter'),
        input_point_count_cap=None,
        feature_matching_keypoints=(getattr(args,'descriptor_keypoints',5000) if args.method=='mnn'
                                    else args.keypoints if args.method != 'udp' else None),
        correspondence_budget=args.keypoints if args.method in ('udp','mnn') else None,
        registration_keypoints=args.keypoints if args.method == 'points' else None,
        gmm_fallback_pairs=sum(not row['gmm_used'] for row in rows) if args.method == 'gmm' else 0, seed=args.seed,
        registration_protocol=dict(information_rmse_threshold=.2, exclude_consecutive_fragments=True,
            uninformative_information='counted_as_failure',
            ransac_distance=args.ransac_distance, ransac_iterations=args.ransac_iterations,
            ransac_confidence=None if ransac_validation == 'fixed' else .999,
            mutual_feature_matching=args.method != 'udp',
            ransac_validation=ransac_validation,
            ransac_candidates=2 if ransac_validation == 'consensus' else 1,
            hypothesis_scoring='fixed_correspondence_inlier_count' if ransac_validation == 'fixed' else 'pointcloud_nearest_neighbor',
            refinement='correspondence_inliers' if refit or ransac_validation == 'fixed' else 'none',
            **(dict(refit_iterations=3 if ransac_validation == 'fixed' else 5,
                    refit_distance=args.ransac_distance,
                    minimum_refit_inliers=3 if ransac_validation == 'fixed' else 6)
               if refit or ransac_validation == 'fixed' else {})),
        gmm_settings=(dict(total_components=config.n_clu, outlier_component=True, learned_posterior=True,
                          posterior=model.posterior.mode, radius_m=model.posterior.radius,
                          registration_readout=config.get('registration_readout','legacy'),
                          component_matching=config.get('registration_component_matching', 'mutual'),
                          superpoint_matching=config.get('superpoint_matching', False),
                          pose_teacher=config.get('pose_teacher','least_squares'),
                          neighbor_backend=model.posterior.neighbor_backend,
                          exact_max_centers=model.posterior.exact_max_centers,
                          spatial_sigma_m=model.posterior.sigma, rope_scale_m=model.posterior.rope.coord_scale,
                          k=config.gmm_knn_k, candidate_window=config.gmm_candidate_window,
                          patch_size=config.get('registration_patch_size',64)) if args.method == 'udp' else
                      dict(clusters=args.clusters, k=args.gmm_k, candidate_window=args.gmm_window,
                           iterations=args.gmm_iterations) if args.method == 'gmm' else None),
        macro_registration_recall=float(np.mean(scene_recalls)) if scene_recalls else None,
        macro_feature_match_recall=float(np.mean([row['feature_match_recall'] for row in scenes.values()])),
        macro_successful_rre_degrees=float(np.mean([row['successful_mean_rre_degrees'] for row in scenes.values()
            if row['successful_mean_rre_degrees'] is not None])) if any(row['successful_pairs'] for row in scenes.values()) else None,
        macro_successful_rte_meters=float(np.mean([row['successful_mean_rte_meters'] for row in scenes.values()
            if row['successful_mean_rte_meters'] is not None])) if any(row['successful_pairs'] for row in scenes.values()) else None,
        median_rotation_error_degrees=float(np.median([row['rotation_error_degrees'] for row in rows])),
        median_translation_error_meters=float(np.median([row['translation_error_meters'] for row in rows])),
        median_inference_ms=float(np.median([row['inference_seconds'] for row in rows]) * 1000),
        median_matching_ms=float(np.median([row['matching_seconds'] for row in rows]) * 1000),
        mean_local_coverage=float(np.mean([.5 * (row['source_local_coverage'] + row['target_local_coverage'])
            for row in rows])) if args.method == 'udp' else None,
        median_gmm_ms=float(np.median([row['gmm_seconds'] for row in rows]) * 1000),
        median_ransac_ms=float(np.median([row['ransac_seconds'] for row in rows]) * 1000),
        duration_seconds=time.perf_counter() - started, scenes=scenes)
    if device.type == 'cuda':
        summary['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2 ** 20
    if refit:
        summary['median_correspondence_refit_ms'] = float(np.median([
            row['correspondence_refit_seconds'] for row in rows])) * 1000
    if rotation_views > 1:
        summary['descriptor_rotation_views'] = rotation_views
        summary['descriptor_rotations'] = ['identity', 'x90', 'y90', 'z90'][:rotation_views]
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(args.output / 'transforms.npz', indices=indices, transforms=np.asarray(transforms))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--root')
    parser.add_argument('--neighbor-backend', choices=('auto','exact','multicurve'))
    parser.add_argument('--registration-readout',choices=('legacy','conditional'))
    parser.add_argument('--component-matching', choices=('mutual', 'threshold'),
                        help='Select mutual-best or thresholded GMM component pairs.')
    parser.add_argument('--superpoint-matching', action='store_true', default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--benchmark', choices=('3DMatch', '3DLoMatch'), default='3DMatch')
    parser.add_argument('--method', choices=('udp', 'mnn', 'points', 'gmm'))
    parser.add_argument('--max-pairs', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--correspondences', '--keypoints', dest='keypoints', type=int, default=1000,
                        help='Predicted correspondence budget for UDP; keypoint budget for legacy diagnostics.')
    parser.add_argument('--descriptor-keypoints',type=int,default=5000,
                        help='Post-encoder keypoint sample for --method mnn; encoder inputs remain complete.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ransac-distance', type=float, default=.05)
    parser.add_argument('--ransac-iterations', type=int, default=50000)
    parser.add_argument('--refit-correspondences', action='store_true',
                        help='Refit RANSAC inliers within the same predicted-pair budget; no ICP.')
    parser.add_argument('--rotation-views', type=int, choices=(1, 2, 4), default=1,
                        help='Average descriptors from fixed joint rotations for spconv MNN readout.')
    parser.add_argument('--ransac-validation', choices=('full', 'matched', 'consensus', 'fixed'), default='full',
                        help='Use full clouds, predicted endpoints, two candidates, or RANSAC scored on fixed pair identities.')
    parser.add_argument('--clusters', type=int, default=128)
    parser.add_argument('--gmm-k', type=int, default=8)
    parser.add_argument('--gmm-window', type=int, default=32)
    parser.add_argument('--gmm-iterations', type=int, default=10)
    parser.add_argument('--no-amp', action='store_true')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
