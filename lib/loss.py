"""
Loss functions

Author: Shengyu Huang
Last modified: 30.11.2020
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.clulib import sinkhorn
from lib.utils import square_distance


class MetricLoss(nn.Module):
    """
    We evaluate both contrastive loss and circle loss
    """

    def __init__(self, configs, log_scale=16, pos_optimal=0.1, neg_optimal=1.4):
        super(MetricLoss, self).__init__()
        self.log_scale = log_scale
        self.pos_optimal = pos_optimal
        self.neg_optimal = neg_optimal

        self.pos_margin = configs.pos_margin
        self.neg_margin = configs.neg_margin
        self.max_points = configs.max_points

        self.safe_radius = configs.safe_radius
        self.matchability_radius = configs.matchability_radius
        self.pos_radius = configs.pos_radius  # just to take care of the numeric precision

    def get_circle_loss(self, coords_dist, feats_dist):
        """
        Modified from: https://github.com/XuyangBai/D3Feat.pytorch
        """
        pos_mask = coords_dist < self.pos_radius
        neg_mask = coords_dist > self.safe_radius

        ## get anchors that have both positive and negative pairs
        row_sel = ((pos_mask.sum(-1) > 0) * (neg_mask.sum(-1) > 0)).detach()
        col_sel = ((pos_mask.sum(-2) > 0) * (neg_mask.sum(-2) > 0)).detach()

        # get alpha for both positive and negative pairs
        pos_weight = feats_dist - 1e5 * (~pos_mask).float()  # mask the non-positive
        pos_weight = (pos_weight - self.pos_optimal)  # mask the uninformative positive
        pos_weight = torch.max(torch.zeros_like(pos_weight), pos_weight).detach()

        neg_weight = feats_dist + 1e5 * (~neg_mask).float()  # mask the non-negative
        neg_weight = (self.neg_optimal - neg_weight)  # mask the uninformative negative
        neg_weight = torch.max(torch.zeros_like(neg_weight), neg_weight).detach()

        lse_pos_row = torch.logsumexp(self.log_scale * (feats_dist - self.pos_margin) * pos_weight, dim=-1)
        lse_pos_col = torch.logsumexp(self.log_scale * (feats_dist - self.pos_margin) * pos_weight, dim=-2)

        lse_neg_row = torch.logsumexp(self.log_scale * (self.neg_margin - feats_dist) * neg_weight, dim=-1)
        lse_neg_col = torch.logsumexp(self.log_scale * (self.neg_margin - feats_dist) * neg_weight, dim=-2)

        loss_row = F.softplus(lse_pos_row + lse_neg_row) / self.log_scale
        loss_col = F.softplus(lse_pos_col + lse_neg_col) / self.log_scale

        row_loss = loss_row[row_sel].mean() if row_sel.any() else feats_dist.sum() * 0
        col_loss = loss_col[col_sel].mean() if col_sel.any() else feats_dist.sum() * 0
        circle_loss = (row_loss + col_loss) / 2

        return circle_loss

    def get_recall(self, coords_dist, feats_dist):
        """
        Get feature match recall, divided by number of true inliers
        """
        pos_mask = coords_dist < self.pos_radius
        n_gt_pos = (pos_mask.sum(-1) > 0).float().sum() + 1e-12
        _, sel_idx = torch.min(feats_dist, -1)
        sel_dist = torch.gather(coords_dist, dim=-1, index=sel_idx[:, None])[pos_mask.sum(-1) > 0]
        n_pred_pos = (sel_dist < self.pos_radius).float().sum()
        recall = n_pred_pos / n_gt_pos
        return recall

    def get_weighted_bce_loss(self, prediction, gt):
        if not gt.numel():
            return prediction.sum() * 0, 0.0, 0.0
        loss = nn.BCELoss(reduction='none')

        class_loss = loss(prediction, gt)

        weights = torch.ones_like(gt)
        w_negative = gt.sum() / gt.size(0)
        w_positive = 1 - w_negative

        weights[gt >= 0.5] = w_positive
        weights[gt < 0.5] = w_negative
        weights = torch.where((gt.sum() > 0) & (gt.sum() < gt.numel()), weights, torch.ones_like(weights))
        w_class_loss = torch.mean(weights * class_loss)

        #######################################
        # get classification precision and recall
        predicted_labels = prediction.detach().round().bool()
        positives = gt.bool()
        true_positives = (predicted_labels & positives).sum().float()
        cls_precision = (true_positives / predicted_labels.sum().clamp(min=1)).item()
        cls_recall = (true_positives / positives.sum().clamp(min=1)).item()

        return w_class_loss, cls_precision, cls_recall

    def forward(self, src_pcd, tgt_pcd, src_feats, tgt_feats, correspondence, rot, trans, scores_overlap,
                scores_saliency, compute_saliency=True):
        """
        Circle loss for metric learning, here we feed the positive pairs only
        Input:
            src_pcd:        [N, 3]  
            tgt_pcd:        [M, 3]
            rot:            [3, 3]
            trans:          [3, 1]
            src_feats:      [N, C]
            tgt_feats:      [M, C]
        """
        src_pcd = (torch.matmul(rot, src_pcd.transpose(0, 1)) + trans).transpose(0, 1)
        src_feats, tgt_feats = F.normalize(src_feats.float(), dim=-1), F.normalize(tgt_feats.float(), dim=-1)
        stats = dict()

        src_idx = torch.unique(correspondence[:, 0].long())
        tgt_idx = torch.unique(correspondence[:, 1].long())

        #######################
        # get BCE loss for overlap, here the ground truth label is obtained from correspondence information
        src_gt = scores_overlap.new_zeros(src_pcd.size(0))
        src_gt[src_idx] = 1.
        tgt_gt = scores_overlap.new_zeros(tgt_pcd.size(0))
        tgt_gt[tgt_idx] = 1.
        gt_labels = torch.cat((src_gt, tgt_gt))

        class_loss, cls_precision, cls_recall = self.get_weighted_bce_loss(scores_overlap, gt_labels)
        stats['overlap_loss'] = class_loss
        stats['overlap_recall'] = cls_recall
        stats['overlap_precision'] = cls_precision

        # A low-overlap pair may have no positive correspondences. Keep the
        # losses differentiable without reductions over empty tensors.
        if not src_idx.numel() or not tgt_idx.numel():
            stats.update(saliency_loss=scores_saliency.sum() * 0,
                         saliency_recall=0.0, saliency_precision=0.0,
                         circle_loss=(src_feats.sum() + tgt_feats.sum()) * 0,
                         recall=0.0)
            return stats

        #######################
        # get BCE loss for saliency part, here we only supervise points in the overlap region
        if compute_saliency:
            src_feats_sel, src_pcd_sel = src_feats[src_idx], src_pcd[src_idx]
            tgt_feats_sel, tgt_pcd_sel = tgt_feats[tgt_idx], tgt_pcd[tgt_idx]
            # These matches only define ground-truth labels. Compute them without
            # autograd and bound the temporary logits by query chunks.
            with torch.no_grad():
                src_match = torch.cat([(query @ tgt_feats_sel.T).argmax(dim=-1)
                                       for query in src_feats_sel.split(256)])
                tgt_match = torch.cat([(query @ src_feats_sel.T).argmax(dim=-1)
                                       for query in tgt_feats_sel.split(256)])
                distance_1 = torch.norm(src_pcd_sel - tgt_pcd_sel[src_match], p=2, dim=1)
                distance_2 = torch.norm(tgt_pcd_sel - src_pcd_sel[tgt_match], p=2, dim=1)

            gt_labels = torch.cat(
                ((distance_1 < self.matchability_radius).float(), (distance_2 < self.matchability_radius).float()))
            src_saliency_scores = scores_saliency[:src_pcd.size(0)][src_idx]
            tgt_saliency_scores = scores_saliency[src_pcd.size(0):][tgt_idx]
            selected_scores = torch.cat((src_saliency_scores, tgt_saliency_scores))
            class_loss, cls_precision, cls_recall = self.get_weighted_bce_loss(selected_scores, gt_labels)
            stats['saliency_loss'] = class_loss
            stats['saliency_recall'] = cls_recall
            stats['saliency_precision'] = cls_precision
        else:
            # Saliency supervision is disabled until descriptor recall reaches
            # the configured training threshold. Avoid its full-cloud searches.
            stats.update(saliency_loss=scores_saliency.sum() * 0,
                         saliency_recall=0.0, saliency_precision=0.0)

        #######################################
        # filter some of correspondence as we are using different radius for "overlap" and "correspondence"
        c_dist = torch.norm(src_pcd[correspondence[:, 0]] - tgt_pcd[correspondence[:, 1]], dim=1)
        c_select = c_dist < self.pos_radius - 0.001
        correspondence = correspondence[c_select]
        if not correspondence.numel():
            stats['circle_loss'] = (src_feats.sum() + tgt_feats.sum()) * 0
            stats['recall'] = 0.0
            return stats
        if (correspondence.size(0) > self.max_points):
            choice = np.random.permutation(correspondence.size(0))[:self.max_points]
            correspondence = correspondence[choice]
        src_idx = correspondence[:, 0]
        tgt_idx = correspondence[:, 1]
        src_pcd, tgt_pcd = src_pcd[src_idx], tgt_pcd[tgt_idx]
        src_feats, tgt_feats = src_feats[src_idx], tgt_feats[tgt_idx]

        #######################
        # get L2 distance between source / target point cloud
        coords_dist = torch.sqrt(square_distance(src_pcd[None, :, :], tgt_pcd[None, :, :]).squeeze(0))
        feats_dist = torch.sqrt(square_distance(src_feats[None, :, :], tgt_feats[None, :, :], normalised=True)).squeeze(
            0)

        ##############################
        # get FMR and circle loss
        ##############################
        recall = self.get_recall(coords_dist, feats_dist)
        circle_loss = self.get_circle_loss(coords_dist, feats_dist)

        stats['circle_loss'] = circle_loss
        stats['recall'] = recall

        return stats


# Compatibility import: the implemented paper objective lives in its own module.
from lib.unsupervised_loss import UnsupervisedDistributionLoss as UnSupLoss
