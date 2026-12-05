import unittest
import numpy as np
from rhappo.studies.gradient_probe.audit_core import VectorMoments,clipped_objective,factors_from_masks,gradient_comparison,weight_statistics
try:
    import torch
except ImportError:
    torch=None


class AuditCoreTests(unittest.TestCase):
    def test_covariance_trace_independent_reference(self):
        x=np.random.default_rng(7).normal(size=(16,21))
        result=VectorMoments()
        for value in x:result.update(value)
        np.testing.assert_allclose(result.mean,x.mean(axis=0),atol=1e-14)
        self.assertAlmostEqual(result.covariance_trace,np.trace(np.cov(x,rowvar=False,ddof=1)),places=12)

    def test_constant_and_single_batch(self):
        r=VectorMoments();r.update([1,2])
        with self.assertRaises(ValueError):_ = r.covariance_trace
        r.update([1,2]);self.assertEqual(r.covariance_trace,0)

    def test_factors_and_roots(self):
        x=np.array([[.5,2,3],[2,3,4]])
        actual=factors_from_masks(x,[(),(0,),(0,1)])
        np.testing.assert_array_equal(actual,[[1,1],[.5,2],[1,6]])

    def test_mask_duplicate_rejected(self):
        with self.assertRaises(ValueError):factors_from_masks(np.ones((2,3)),[(0,0)])

    def test_ess_active_mask(self):
        actual=weight_statistics([1,2,100],[1,1,0])
        self.assertAlmostEqual(actual['factor_ess_fraction'],.9)
        self.assertEqual(actual['active_count'],2)

    def test_identical_gradient_control(self):
        a=VectorMoments();b=VectorMoments()
        for x in [[1,0],[2,3],[4,1]]:a.update(x);b.update(x)
        r=gradient_comparison(a,b)
        self.assertEqual(r['mean_gradient_gap_norm'],0)
        self.assertEqual(r['full_to_candidate_covariance_ratio'],1)

    def test_zero_gradient_relative_suppressed(self):
        a=VectorMoments();b=VectorMoments()
        for x in [[0,0],[0,0]]:a.update(x);b.update(x)
        self.assertEqual(gradient_comparison(a,b)['gradient_gap_relative'],'')

    @unittest.skipIf(torch is None,'torch unavailable in local analysis runtime; run in training runtime')
    def test_clipped_objective_finite_difference(self):
        x=torch.tensor([.1,-.3,.7],dtype=torch.float64,requires_grad=True)
        old=torch.tensor([.5,.6,.4],dtype=torch.float64)
        actions=torch.tensor([1.,0.,1.],dtype=torch.float64)
        a=torch.tensor([.5,-.2,1.],dtype=torch.float64)
        f=torch.tensor([1.,1.7,.8],dtype=torch.float64,requires_grad=True)
        active=torch.tensor([1.,1.,0.],dtype=torch.float64)
        def objective(theta):
            p=torch.sigmoid(theta)
            rho=torch.where(actions>0,p,1-p)/old
            return clipped_objective(rho,a,f,active)
        value=objective(x)
        derivative=torch.autograd.grad(value,x)[0].detach().numpy()
        numerical=[]
        for j in range(3):
            hi=x.detach().clone();lo=hi.clone();hi[j]+=1e-6;lo[j]-=1e-6
            numerical.append(float((objective(hi)-objective(lo)).detach())/2e-6)
        np.testing.assert_allclose(derivative,numerical,atol=1e-9)
        self.assertEqual(derivative[2],0)

    @unittest.skipIf(torch is None,'torch unavailable locally')
    def test_predecessor_factor_is_detached(self):
        rho=torch.tensor([1.],requires_grad=True)
        factor=torch.tensor([2.],requires_grad=True)
        objective=clipped_objective(rho,torch.ones(1),factor,torch.ones(1))
        objective.backward()
        self.assertIsNone(factor.grad)
        self.assertEqual(float(rho.grad[0]),2)


if __name__=='__main__':unittest.main()
