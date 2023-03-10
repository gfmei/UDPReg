import unittest

import torch

from lib.probabilistic import local_teacher
from lib.unsupervised_loss import UnsupervisedDistributionLoss
from tests.test_unsupervised import setup_model


class TransportPriorTests(unittest.TestCase):
    def test_overlap_conditioning_resolves_infeasible_disconnected_marginals(self):
        points=torch.tensor([[0.,0,0],[.01,0,0],[5.,0,0],[5.01,0,0]])
        centers=torch.tensor([[.005,0,0],[5.005,0,0]])
        neighbors=torch.tensor([[0],[0],[1],[1]])
        weights=torch.tensor([1.,1.,.1,.1])
        mass=torch.tensor([.5,.05])
        uniform,uniform_residual=local_teacher(points,centers,neighbors,mass)
        conditional,conditional_residual=local_teacher(points,centers,neighbors,mass,point_mass=weights)
        self.assertGreater(float(uniform_residual),.8)
        self.assertLess(float(conditional_residual),1e-5)
        torch.testing.assert_close(conditional,torch.ones_like(conditional))
        torch.testing.assert_close(uniform,conditional)

    def test_equal_point_weights_recover_uniform_measure(self):
        torch.manual_seed(52)
        points,centers=torch.rand(12,3),torch.rand(3,3)
        neighbors=torch.arange(3).expand(12,-1)
        mass=torch.tensor([.2,.3,.5])
        a,ra=local_teacher(points,centers,neighbors,mass)
        b,rb=local_teacher(points,centers,neighbors,mass,point_mass=torch.ones(12))
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(ra,rb,atol=1e-6,rtol=1e-5)

    def test_zero_conditioning_mass_has_no_teacher_target(self):
        points=torch.zeros(3,3)
        target,residual=local_teacher(points,torch.zeros(1,3),torch.zeros(3,1,dtype=torch.long),
                                      torch.zeros(1),point_mass=torch.zeros(3))
        self.assertTrue((target==0).all())
        self.assertEqual(float(residual),0)

    def test_conditional_objective_has_finite_cluster_head_gradients(self):
        cfg,model,batch=setup_model()
        cfg.self_transport_prior='overlap'
        losses=UnsupervisedDistributionLoss(cfg)(model(batch))
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        losses['loss'].backward()
        gradients=[p.grad for p in model.cluster.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0)


if __name__=='__main__':
    unittest.main()
