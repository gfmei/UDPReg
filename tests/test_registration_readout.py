import unittest

import torch
from torch import nn

from lib.probabilistic import partial_transport, symmetric_component_matches
from models.model import UDPReg


def distribution(count, weight, dimension=16):
    features=torch.eye(dimension)[:count]
    points=torch.zeros(count,3);points[:,0]=torch.arange(count)*.01
    return dict(points=points,features=features,overlap=torch.full((count,),weight),
        centers=points.mean(0,keepdim=True),feature_centers=features.mean(0,keepdim=True),
        feature_variance=torch.full((1,dimension),.01),mass=torch.tensor([weight]),
        neighbors=torch.zeros(count,1,dtype=torch.long),neighbor_mask=torch.ones(count,1,dtype=torch.bool),
        local_coverage=torch.ones(count,dtype=torch.bool),probability=torch.ones(count,1))


def matcher(mode):
    model=UDPReg.__new__(UDPReg)
    nn.Module.__init__(model)
    model.config={'registration_readout':mode,'registration_patch_size':16,'transport_iterations':60}
    return model


class RegistrationReadoutTests(unittest.TestCase):
    def test_correct_matches_survive_global_confidence_scale_difference(self):
        output=dict(source=distribution(16,.01),target=distribution(16,.9),
                    component_matches=torch.tensor([[0,0]]),component_confidence=torch.ones(1))
        legacy,_=matcher('legacy').point_correspondences(output)
        pairs,scores=matcher('conditional').point_correspondences(output)
        self.assertEqual(len(legacy),0)
        self.assertEqual(len(pairs),16)
        self.assertTrue((pairs[:,0]==pairs[:,1]).all())
        self.assertTrue(torch.isfinite(scores).all())
        changed=dict(output,source=distribution(16,.7),target=distribution(16,.2))
        other,other_scores=matcher('conditional').point_correspondences(changed)
        torch.testing.assert_close(pairs,other)
        torch.testing.assert_close(scores,other_scores,atol=1e-5,rtol=1e-5)

    def test_unequal_patch_populations_keep_shared_point_identities(self):
        output=dict(source=distribution(8,.1),target=distribution(16,.8),
                    component_matches=torch.tensor([[0,0]]),component_confidence=torch.ones(1))
        pairs,_=matcher('conditional').point_correspondences(output)
        self.assertEqual(len(pairs),8)
        self.assertTrue((pairs[:,0]==pairs[:,1]).all())

    def test_symmetric_component_confidence_is_unchanged_by_direction_swap(self):
        cost=torch.tensor([[0.,1,1,2],[1,0.,1,2],[1,1,0.,2]])
        plan=partial_transport(cost,torch.tensor([.2,.3,.5]),torch.tensor([.2,.3,.4,.1]))
        a,sa=symmetric_component_matches(plan)
        b,sb=symmetric_component_matches(plan.T)
        self.assertEqual(len(a),3)
        torch.testing.assert_close(a,b.flip(-1))
        torch.testing.assert_close(sa,sb)

    def test_threshold_matching_retains_split_components_and_respects_budget(self):
        # One source component covers two target components; mutual-best
        # selection keeps only one of the two patch pairs.
        plan=torch.tensor([[.2,.2,.0],[.0,.0,.4]])
        mutual,_=symmetric_component_matches(plan)
        pairs,scores=symmetric_component_matches(plan,mutual=False)
        self.assertEqual(len(mutual),1)
        torch.testing.assert_close(pairs,torch.tensor([[0,0],[0,1]]))
        reverse,reverse_scores=symmetric_component_matches(plan.T,mutual=False)
        torch.testing.assert_close(pairs,reverse.flip(-1))
        torch.testing.assert_close(scores,reverse_scores)
        bounded,_=symmetric_component_matches(plan,limit=1,mutual=False)
        self.assertEqual(len(bounded),1)
        # Transport to the dustbin must not become real component matches.
        rejected=plan.clone(); rejected[0,:2]=0
        self.assertEqual(len(symmetric_component_matches(rejected,mutual=False)[0]),0)

    def test_threshold_readout_keeps_real_patch_matches_and_validates_mode(self):
        output=dict(source=distribution(16,.5),target=distribution(16,.8),
                    component_matches=torch.tensor([[0,0]]),component_confidence=torch.ones(1))
        model=matcher('conditional')
        model.config['registration_component_matching']='threshold'
        pairs,_=model.point_correspondences(output)
        torch.testing.assert_close(pairs[:,0],pairs[:,1])
        self.assertEqual(len(pairs),16)
        model.config['registration_component_matching']='invalid'
        with self.assertRaises(ValueError):
            model.point_correspondences(output)
        model.config['registration_component_matching']='threshold'
        model.config['registration_readout']='legacy'
        with self.assertRaises(ValueError):
            model.point_correspondences(output)

    def test_conditional_readout_rejects_unrelated_or_unsupported_inputs(self):
        for case in ('opposite_features', 'zero_mass', 'uncovered'):
            with self.subTest(case=case):
                source, target = distribution(16, .1), distribution(16, .8)
                if case == 'opposite_features':
                    target['features'] = -source['features']
                    target['feature_centers'] = -source['feature_centers']
                elif case == 'zero_mass':
                    source['overlap'].zero_()
                    source['mass'].zero_()
                else:
                    source['neighbor_mask'].zero_()
                    source['local_coverage'].zero_()
                output = dict(source=source, target=target,
                              component_matches=torch.tensor([[0, 0]]),
                              component_confidence=torch.ones(1))
                pairs, _ = matcher('conditional').point_correspondences(output)
                self.assertEqual(len(pairs), 0)


if __name__=='__main__':
    unittest.main()
