import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'validation'))
from sdfc_math_validation import first_lag_secant,stabilize,shares,measures

def test_firstlag_affine_exact():
    rng=np.random.default_rng(7)
    A=rng.normal(scale=.09,size=(5,13))
    sd=np.exp(rng.normal(size=5))
    z=rng.normal(size=13)
    def f(x):return x @ A.T
    s=first_lag_secant(f,z,sd,h=.05)
    np.testing.assert_allclose(s,A[:,:5]/sd[None,:],atol=1e-12)

def test_generalized_fevd_normalization_and_conservation():
    rng=np.random.default_rng(8)
    A,lam=stabilize(rng.normal(scale=.09,size=(5,5)))
    B=rng.normal(size=(5,5));S=B@B.T+np.eye(5)
    theta=shares(A,S,12)
    np.testing.assert_allclose(theta.sum(axis=1),1,atol=1e-13)
    out=measures(theta)
    assert 0<=out['TCI']<=100 and abs(out['NET'].sum())<1e-12
    assert 0<lam<=1

def test_zero_operator_has_covariance_generalized_shares():
    S=np.array([[2,.4,0,0,0],[.4,3,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]],float)
    out=shares(np.zeros((5,5)),S,12)
    assert out[0,1]>0 and out[1,0]>0
    np.testing.assert_allclose(out.sum(axis=1),1,atol=1e-12)
