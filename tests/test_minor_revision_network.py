import pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from minor_revision_network import (finite_step_secants,companion,stabilize_companion,stats_for_one,
                                    from_arrays,NAMES)


def test_finite_step_affine_calibration():
    coefficient=np.arange(25,dtype=float).reshape(5,5)/10
    sd=np.array([1.2,2.1,3.2,4.3,5.4]);h=.05
    plus=coefficient*(h*sd)
    minus=-coefficient*(h*sd)
    np.testing.assert_allclose(finite_step_secants(plus,minus,sd,h),coefficient,rtol=1e-13)


def test_companion_spectral_cap_and_identity_block():
    A1=np.diag([1.9,1.8,1.7,1.6,1.5]); A2=np.diag([.3,.2,.25,.1,.4]);cap=.98
    C, tau, rho, final=stabilize_companion(A1,A2,cap)
    assert rho>cap and final<=cap+1e-9
    np.testing.assert_allclose(C[5:,:5],np.eye(5))
    np.testing.assert_allclose(C[:5,:5],tau*A1)
    np.testing.assert_allclose(C[:5,5:],tau*tau*A2)
    np.testing.assert_allclose(final,rho*tau,atol=1e-10)


def test_affine_first_lag_vs_companion_two_lag_difference():
    A1=np.diag([.4,.35,.3,.25,.2]);A2=np.diag([.3,.25,.2,.15,.1]);S=np.eye(5)
    one,_=stats_for_one(A1,S,mode='first_lag',horizon=12)
    two,_=stats_for_one(A1,S,mode='two_lag',A2=A2,horizon=12)
    # diagonal matrices have no cross-market edges; must be internally stable in both modes
    assert one[0] == 0 and two[0] == 0
    assert len(one)==len(two)==36


def test_draw_specific_noncommutation_and_network_accounting():
    a=np.array([[.5,.4,0,0,0],[0,.45,.3,0,0],[0,0,.3,.2,0],
                [0,0,0,.35,.4],[0,0,0,0,.2]])
    b=np.array([[.5,-.4,0,0,0],[0,.45,-.3,0,0],[0,0,.3,-.2,0],
                [0,0,0,.35,-.4],[0,0,0,0,.2]])
    S=np.eye(5)
    separately=np.stack([stats_for_one(v,S)[0] for v in [a,b]])
    posterior_mean_stat=separately.mean(axis=0)
    stat_of_posterior_mean=stats_for_one((a+b)/2,S)[0]
    assert posterior_mean_stat[0]>1.
    assert stat_of_posterior_mean[0]<1e-10
    np.testing.assert_allclose(separately[:,1:6].sum(axis=1),separately[:,0],atol=1e-10)
    np.testing.assert_allclose(separately[:,11:16].sum(axis=1),0,atol=1e-10)


def test_input_covariance_broadcast_and_shape():
    A=np.tile(np.eye(5)*.2,(4,2,3,1,1));S=np.eye(5)
    val,aux=from_arrays(A,S)
    assert val.shape==(4,2,3,len(NAMES)) and aux.shape==(4,2,3,3)
    assert np.allclose(val[...,0],0)
