"""Synthetic checks, no simulator or model data. Run python -B test_solver.py."""
import time
import unittest
import numpy as np
from numpy.testing import assert_allclose
if __package__:
    from .solver import (dictionary,interval,decompose,solve,rebuild,sample,audit,
                         OutsideSpan,InconsistentEvidence)
else:
    from solver import (dictionary,interval,decompose,solve,rebuild,sample,audit,
                        OutsideSpan,InconsistentEvidence)


class SolverChecks(unittest.TestCase):
    def test_support_and_keys(self):
        mask=np.array([[1,1,0],[1,1,1],[1,0,1]],bool)
        T,keys=dictionary(mask,pairs=[(1,0),(2,0)])
        self.assertEqual(keys,[(0,-1,1,0),(1,-1,1,0),(1,-1,2,0),(2,-1,2,0),
                               (0,1,1,0),(1,2,2,0)])
        self.assertEqual(T[:,~mask.ravel()].nnz,0)
        Q=np.arange(9.).reshape(3,3)**2
        for row,(i,h,a,b) in zip(T@Q.ravel(),keys):
            self.assertEqual(row,Q[i,a]-Q[i,b]-(0 if h<0 else Q[h,a]-Q[h,b]))
        S,k=dictionary(mask,swap_pairs=[(0,1)])
        self.assertEqual(sum(h>=0 for i,h,a,b in k),1)
        base=mask/mask.sum(1,keepdims=True)
        plan=solve(base,[.2,.4,.4],S,S@(Q/64).ravel(),0,S,0,None,10000)
        self.assertFalse(plan['abstain'])
        self.assertFalse(np.any(plan['pi'][~mask]))
        self.assertTrue(np.allclose(plan['pi'].sum(1),1))

    def test_evidence_and_inconsistent_bounds(self):
        T,_=dictionary(np.ones((2,2)))
        D=T[0].toarray()
        # Known H2 and H1-H2, so H1 lies in [0.18,0.46].
        assert_allclose(interval(D,T[1:],[.10,.22],[.02,.12]),[.18,.46])
        # Box tightens the naive upper endpoint of 1.20 to 1.
        assert_allclose(interval(D,T[1:],[.80,.20],[.10,.10]),[.80,1.])
        with self.assertRaises(InconsistentEvidence):
            interval(D,T[1:],[.90,.60],[.10,.10])
        base=np.full((2,2),.5)
        ans=solve(base,[.5,.5],T[1:],[.90,.60],[.10,.10],T,0,None,10000)
        self.assertTrue(ans['abstain'])
        self.assertEqual(ans['reason'],'empty_evidence')
        assert_allclose(ans['pi'],base)
        assert_allclose(ans['p'],0)
        self.assertTrue(solve(base,[.5,.5],T[:0],[],[],T,0,None,10000)['abstain'])

    def test_swap_decomposition_and_outside_span(self):
        T,_=dictionary(np.ones((2,2)))
        D=.03*T[2].toarray().reshape(2,2)
        assert_allclose(decompose(D,T,[1.,1.,.2]),[0.,0.,.03],atol=1e-11)
        assert_allclose(decompose(D,T,[1.,1.,3.]),[.03,-.03,0.],atol=1e-11)
        with self.assertRaises(OutsideSpan):
            decompose(T[0].toarray(),T[2:],1)
        base=np.full((2,2),.5)
        fit=rebuild([[.3,.7],[.5,.5]],base,[.5,.5],T[2:],0,None,512)
        self.assertTrue(fit['abstain'])
        self.assertEqual(fit['reason'],'outside_audit_span')

    def test_threshold(self):
        # Section 4.4. Neither adjacent gap individually has a known sign.
        base=np.full((1,3),1/3)
        T,_=dictionary(base,pairs=[(0,1),(1,2)])
        def proposal(N):
            return solve(base,[1.],[[1,0,-1]],[.6],[.4],T,0,None,N,tau=.05)
        no,yes=proposal(4620),proposal(4621)
        self.assertTrue(no['abstain'])
        self.assertEqual(no['reason'],'no_separation')
        self.assertFalse(yes['abstain'])
        self.assertGreater(yes['objective'],0)
        self.assertGreater(yes['margin'],0)
        assert_allclose(yes['p'],[.5,.5],atol=1e-10)
        assert_allclose(T.T@yes['v'],yes['D'].ravel(),atol=1e-11)

    def test_closed_form_and_rebuild(self):
        base=np.array([[.8,.2]])
        T,_=dictionary(base)
        N,tau=999,.2
        args=(base,[1.],T,[.5],[0.],T,0,None,N)
        sol=solve(*args,tau=tau,tol=1e-9)
        # Exact optimum for a single direct pair and known positive gap.
        ell=np.log(40.)
        eta=2*np.sqrt(2*ell/(N*.8))+8*ell/(3*N*.2)
        L=.5-eta
        normalizer=.8+.2*np.exp(L/tau)
        exact=tau*np.log(normalizer)-.2*L
        assert_allclose(sol['objective'],exact,atol=2.e-9,rtol=0)
        assert_allclose(sol['pi'][0,0],.8/normalizer,atol=7e-5)
        self.assertGreaterEqual(sol['upper_bound']+1e-9,exact)
        fit=rebuild([[.7,.3]],base,[1.],T,0,None,N,M=T,h=.5,r=0,tau=tau)
        self.assertFalse(fit['abstain'])
        assert_allclose(fit['v'],[.1])
        assert_allclose(fit['radius'],.05*eta)
        self.assertNotAlmostEqual(fit['v'][0],sol['v'][0])
        bad=rebuild([[.9,.1]],base,[1.],T,0,None,N,M=T,h=.5,r=0,tau=tau)
        self.assertTrue(bad['abstain'])
        self.assertTrue(rebuild(base,base,[1.],T,0,None,N)['abstain'])

    def test_sampling_and_empirical_bound(self):
        base=np.full((1,3),1/3)
        T,_=dictionary(base,pairs=[(1,0),(2,0)])
        D=np.array([[-.1,.2,-.1]])
        b=np.array([.5,-.6])
        plan=rebuild(base+D,base,[1.],T,b,[0,.25],512)
        self.assertFalse(plan['abstain'])
        guard=np.array([.2*1.5,.1*1.6])
        assert_allclose(plan['v'],[.2,-.1])
        assert_allclose(plan['p'],.8*np.array([0.,1.])+.2*guard/guard.sum())
        self.assertTrue((plan['p']>0).all())
        guard_only=rebuild(base+D,base,[1.],T,b,0,512)
        assert_allclose(guard_only['p'],guard/guard.sum())
        idx=sample(plan['p'],512,44)
        self.assertTrue(np.array_equal(idx,sample(plan['p'],512,44)))
        # Arbitrary incorrect centers. Check the mean by exact enumeration.
        Q=np.array([.2,.7,.1])
        z=T@Q
        trial=audit(plan['v'],plan['p'],b,T,[0,1],z,D=D)
        assert_allclose(plan['p']@trial['X'],D.ravel()@Q)
        actual=audit(plan['v'],plan['p'],b,T,idx,z[idx],D=D)
        x=trial['X'][idx]
        K=np.max(guard/plan['p'])
        radius=np.sqrt(2*x.var(ddof=1)*np.log(40.)/512)+14*K*np.log(40.)/(3*511)
        assert_allclose(actual['lcb'],x.mean()-radius)
        self.assertTrue(actual['passed'])
        with self.assertRaises(ValueError):
            audit(plan['v'],[0,1],b,T,[1,1],[.3,.3])
        with self.assertRaises(ValueError):
            audit(plan['v'],plan['p'],b,T,[0,1],[1.1,.3])

    def test_realistic_size(self):
        start=time.perf_counter()
        base=np.tile([.8,.1,.1],(19,1))
        mu=np.ones(19)/19
        T,_=dictionary(base)
        self.assertEqual(T.shape,(570,57))
        q=np.random.default_rng(4).uniform(0,1,57)
        h=T@q
        plan=solve(base,mu,T,h,.02,T,0,None,1024,tau=.05)
        self.assertFalse(plan['abstain'])
        self.assertGreater(plan['objective'],0)
        self.assertLess(plan['optimality_gap'],1e-6)
        assert_allclose(plan['D'],mu[:,None]*(plan['pi']-base),atol=1e-11)
        assert_allclose(T.T@plan['v'],plan['D'].ravel(),atol=1e-11)
        self.assertTrue(np.all(plan['p'][plan['v']!=0]>0))
        self.assertLessEqual(plan['lower'],plan['D'].ravel()@q+1.e-9)
        print("19x3, 570 atoms, objective %.8f gap %.3g iterations %d seconds %.3f" %
              (plan['objective'],plan['optimality_gap'],plan['iterations'],time.perf_counter()-start))


if __name__=='__main__':
    unittest.main(verbosity=2)
