"""Score matching policies on generated views."""

import numpy as np
import torch


from lib.descriptor_matching import descriptor_correspondences


def score_generated_matching(model,output,mode,budget=1000,seed=17,reference_pairs=None,keypoints=5000):
    import open3d as o3d
    if mode in ('nn', 'mnn'):
        pairs,confidence=descriptor_correspondences(output['source'],output['target'],keypoints,seed,mutual=mode=='mnn')
    else:
        previous=model.config.get('registration_readout','legacy')
        model.config['registration_readout']=mode
        try:
            pairs,confidence=model.point_correspondences(output)
        finally:
            model.config['registration_readout']=previous
    predicted=len(pairs)
    if len(pairs)>budget:
        if mode in ('nn', 'mnn'):
            take=confidence.topk(budget).indices
        else:
            weights=confidence.cpu().numpy().astype(np.float64).clip(min=1e-12)
            take=np.random.default_rng(seed).choice(len(pairs),budget,replace=False,p=weights/weights.sum())
            take=torch.as_tensor(take,device=pairs.device)
        pairs=pairs[take]
    source,target=output['source']['points'],output['target']['points']
    if reference_pairs is None:
        if len(source)!=len(target):
            raise ValueError('Unequal generated views require augmentation identities for scoring')
        source_ids=torch.arange(len(source),device=source.device)
        target_ids=source_ids
        ratio=float(((target[pairs[:,0]]-target[pairs[:,1]]).norm(dim=-1)<.1).float().mean()) if len(pairs) else 0.
    else:
        from lib.pose_teacher import weighted_rigid_fit
        source_ids,target_ids=reference_pairs.unbind(-1)
        rotation,translation,_=weighted_rigid_fit(source[source_ids],target[target_ids],source.new_ones(len(source_ids)))
        error=(source[pairs[:,0]]@rotation.T+translation-target[pairs[:,1]]).norm(dim=-1)
        ratio=float((error<.1).float().mean()) if len(pairs) else 0.
    prediction=np.eye(4)
    if len(pairs)>=3:
        a,b=o3d.geometry.PointCloud(),o3d.geometry.PointCloud()
        a.points=o3d.utility.Vector3dVector(source.cpu().numpy())
        b.points=o3d.utility.Vector3dVector(target.cpu().numpy())
        o3d.utility.random.seed(seed)
        result=o3d.pipelines.registration.registration_ransac_based_on_correspondence(
            a,b,o3d.utility.Vector2iVector(pairs.cpu().numpy().astype(np.int32)),.05,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(.9),
             o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(.05)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(50000,.999))
        prediction=np.asarray(result.transformation)
    pose=torch.as_tensor(prediction,device=source.device,dtype=source.dtype)
    rmse=(source[source_ids]@pose[:3,:3].T+pose[:3,3]-target[target_ids]).square().sum(-1).mean().sqrt()
    return dict(predicted_correspondences=predicted,used_correspondences=len(pairs),
                inlier_ratio=ratio,pose_rmse_m=float(rmse),success=bool(len(pairs)>=3 and rmse<=.1))
