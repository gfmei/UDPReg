import copy
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from lib.unsupervised_loss import UnsupervisedDistributionLoss
from lib.unsupervised_regularizers import (confidence_weighted_kl, feature_moments,
                                          reliable_component_pairs, spatial_infonce)
from models.local_posterior import LocalPosterior


def pseudo_output(outlier=False, ambiguous=False):
    source = torch.tensor([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
    if outlier:
        source = torch.cat((source, torch.ones(1, 3)))
    n = len(source)
    target = source + torch.tensor([3., -2., 7.])
    if outlier:
        target[-1] = torch.tensor([20., -10., 7.])
    # An almost uniform, but technically mutual, plan must still be rejected.
    plan = torch.ones(n + 1, n + 1) * (1. if ambiguous else .001)
    plan[torch.arange(n), torch.arange(n)] = 1.0001 if ambiguous else 1.
    features = [F.normalize(torch.randn(n, 8), dim=-1).requires_grad_() for _ in range(2)]
    return dict(source=dict(centers=source, feature_centers=features[0], features=features[0]),
                target=dict(centers=target, feature_centers=features[1], features=features[1]),
                component_transport=plan, component_matches=torch.arange(n).repeat(2, 1).T,
                component_confidence=torch.ones(n))


class UnsupervisedRegularizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def test_ambiguous_mutual_transport_produces_no_pseudo_gradient(self):
        output = pseudo_output(ambiguous=True)
        pairs, _ = reliable_component_pairs(output, {})
        self.assertEqual(len(pairs), 0)
        loss, fraction, _ = UnsupervisedDistributionLoss({}).pseudo_loss(output)
        self.assertEqual(float(loss), 0)
        self.assertEqual(float(fraction), 0)
        loss.backward()
        for side in ('source', 'target'):
            self.assertTrue((output[side]['features'].grad == 0).all())

    def test_rigidity_filter_is_independent_of_coordinate_frames(self):
        output = pseudo_output()
        pairs, weights = reliable_component_pairs(output, {})
        self.assertEqual(len(pairs), 4)
        changed = copy.deepcopy(output)
        rotation = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
        changed['target']['centers'] = output['target']['centers'] @ rotation.T + 20
        new_pairs, new_weights = reliable_component_pairs(changed, {})
        torch.testing.assert_close(pairs, new_pairs)
        torch.testing.assert_close(weights, new_weights)
        loss, fraction, _ = UnsupervisedDistributionLoss({}).pseudo_loss(output)
        self.assertGreater(float(loss), 0)
        self.assertEqual(float(fraction), 1)
        loss.backward()
        self.assertGreater(float(output['source']['features'].grad.abs().sum()), 0)

    def test_confident_but_nonrigid_positive_is_rejected(self):
        pairs, _ = reliable_component_pairs(pseudo_output(outlier=True), {})
        self.assertEqual(len(pairs), 4)
        self.assertTrue((pairs < 4).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_reliable_pseudo_branch_has_finite_cuda_gradients(self):
        output = pseudo_output()
        for side in ('source', 'target'):
            features = output[side]['features'].detach().cuda().requires_grad_()
            output[side].update(features=features, feature_centers=features,
                                centers=output[side]['centers'].cuda())
        for key in ('component_transport', 'component_matches', 'component_confidence'):
            output[key] = output[key].cuda()
        loss, fraction, confidence = UnsupervisedDistributionLoss({}).pseudo_loss(output)
        self.assertEqual(float(fraction), 1)
        self.assertGreater(float(confidence), 0)
        loss.backward()
        for side in ('source', 'target'):
            gradient = output[side]['features'].grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)

    def test_nearby_false_negatives_have_zero_gradient(self):
        scores = torch.zeros(2, 3, requires_grad=True)
        positions = torch.tensor([[0., 0, 0], [.01, 0, 0], [1., 0, 0]])
        loss = spatial_infonce(scores, torch.tensor([0, 1]), positions, .2).mean()
        torch.testing.assert_close(loss, torch.tensor(2.).log())
        loss.backward()
        self.assertEqual(float(scores.grad[0, 1]), 0)
        self.assertEqual(float(scores.grad[1, 0]), 0)
        self.assertLess(float(scores.grad[0, 0]), 0)
        self.assertGreater(float(scores.grad[0, 2]), 0)

    def test_feature_moments_penalize_collapse_and_channel_redundancy(self):
        random = F.normalize(torch.randn(512, 16), dim=-1)
        constant = F.normalize(torch.ones_like(random), dim=-1)
        correlated = F.normalize(torch.randn(512, 1).expand(-1, 16), dim=-1)
        random_var, random_cov = feature_moments(random)
        constant_var, _ = feature_moments(constant)
        _, correlated_cov = feature_moments(correlated)
        self.assertGreater(float(constant_var), float(random_var) + .4)
        self.assertGreater(float(correlated_cov), float(random_cov) + 1)
        noisy = (constant + .01 * torch.randn_like(constant)).requires_grad_()
        variance, covariance = feature_moments(noisy, max_points=64)
        (variance + covariance).backward()
        self.assertTrue(torch.isfinite(noisy.grad).all())
        self.assertGreater(float(noisy.grad.abs().sum()), 0)

    def test_uncertain_empirical_teacher_has_less_influence(self):
        logits = torch.tensor([[.9, .1], [.9, .1]]).log().requires_grad_()
        teacher = torch.tensor([[1., 0], [.5, .5]])
        loss = confidence_weighted_kl(logits.log_softmax(-1), teacher, torch.ones(2, 2, dtype=torch.bool))
        self.assertLess(float(loss), .2)
        loss.backward()
        self.assertLess(float(logits.grad[1].norm()), float(logits.grad[0].norm()))

    def test_own_cloud_proximity_cannot_create_positive_overlap_targets(self):
        cfg = dict(gmm_radius=.4, gmm_spatial_sigma=.2, posterior_chunk_size=2)
        centers = torch.tensor([[0., 0, 0], [0., 5, 0], [0., 0, 5]])
        head = torch.nn.Linear(8, 12)
        features = F.normalize(torch.randn(3, 8), dim=-1)
        def distribution(points):
            return dict(points=points, centers=points, features=features, feature_centers=features,
                embedding=F.normalize(head(features), dim=-1), spatial_variance=torch.full((3,), .01),
                overlap=torch.full((3,), .5, requires_grad=True))
        # Both clouds lie within .4 m of joint midpoints, but none of their
        # matched opposite-cloud components is within the .4 m support radius.
        output = dict(source=distribution(centers), target=distribution(centers + torch.tensor([.6, 0, 0])),
            pose=torch.eye(4), pose_valid=torch.tensor(True), component_matches=torch.arange(3).repeat(2, 1).T,
            cluster_head=head, posterior_head=LocalPosterior(12, cfg), posterior_temperature=torch.tensor(.2))
        with patch('lib.unsupervised_loss.F.binary_cross_entropy', wraps=F.binary_cross_entropy) as bce:
            loss = UnsupervisedDistributionLoss(cfg).cross_loss(output)
        self.assertTrue(torch.isfinite(loss))
        target = bce.call_args.args[1]
        self.assertTrue((target == 0).all())
        loss.backward()
        self.assertTrue(torch.isfinite(output['source']['overlap'].grad).all())

    def test_disabled_cross_objectives_build_no_teacher_graph(self):
        from tests.test_unsupervised import setup_model
        cfg, model, batch = setup_model()
        cfg.update(w_cross_consistency=0., w_cross_pseudo=0.)
        objective = UnsupervisedDistributionLoss(cfg)
        output = model(batch)
        with patch.object(objective, 'cross_loss', side_effect=AssertionError('disabled cross loss ran')), \
             patch.object(objective, 'pseudo_loss', side_effect=AssertionError('disabled pseudo loss ran')):
            stats = objective(output)
        for key in ('cross_consistency', 'cross_pseudo', 'pseudo_match_fraction', 'pseudo_match_confidence'):
            self.assertEqual(float(stats[key]), 0.)
        stats['loss'].backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertTrue(any(gradient.abs().sum() > 0 for gradient in gradients))


if __name__ == '__main__':
    unittest.main()
