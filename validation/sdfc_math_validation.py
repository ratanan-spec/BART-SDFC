"""Independent first-lag SDFC mathematical implementation for validation.

Added for the reproducibility package. NOT an alternative empirical estimator
and not code claimed to have been executed in the initial submission.
"""
from __future__ import annotations
import numpy as np

def first_lag_secant(predict_standardized, z_state, raw_sd_firstlag, h=0.05):
    z=np.asarray(z_state,float)
    sd=np.asarray(raw_sd_firstlag,float)
    if z.shape!=(13,) or sd.shape!=(5,) or np.min(sd)<=0 or h<=0:
        raise ValueError('Require 13 standardized predictors and 5 positive raw first-lag SDs')
    eval_x=np.repeat(z[None,:],10,axis=0)
    for j in range(5):
        eval_x[2*j,j]+=h
        eval_x[2*j+1,j]-=h
    values=np.asarray(predict_standardized(eval_x),float)
    if values.shape!=(10,5):raise ValueError('Prediction matrix must be (10,5)')
    return np.column_stack([(values[2*j]-values[2*j+1])/(2*h*sd[j]) for j in range(5)])

def stabilize(A,cap=0.98):
    A=np.asarray(A,float)
    if A.shape!=(5,5) or not (0<cap<1) or not np.isfinite(A).all():raise ValueError('Bad operator or cap')
    rho=float(np.max(np.abs(np.linalg.eigvals(A))))
    lam=min(1,cap/max(rho,1e-15))
    return A*lam,lam

def shares(A,Sigma,H=12):
    A=np.asarray(A,float);S=np.asarray(Sigma,float)
    if A.shape!=(5,5) or S.shape!=(5,5) or H<1:raise ValueError('Shapes or horizon')
    if np.linalg.eigvalsh((S+S.T)/2).min()<=0:raise ValueError('Sigma not PD')
    phi=np.eye(5); num=np.zeros((5,5)); den=np.zeros(5)
    for _ in range(H):
        ps=phi@S;num+=(ps**2)/np.diag(S)[None,:]
        den+=np.diag(ps@phi.T);phi=A@phi
    theta=num/den[:,None]
    return theta/theta.sum(axis=1,keepdims=True)

def measures(theta):
    th=np.asarray(theta,float)
    if th.shape!=(5,5) or not np.allclose(th.sum(axis=1),1,atol=1e-10):raise ValueError('Expected row-stochastic 5x5')
    diagonal=np.diag(th)
    frm=(th.sum(axis=1)-diagonal)*100/5
    to=(th.sum(axis=0)-diagonal)*100/5
    net=to-frm
    tci=frm.sum()
    if abs(net.sum())>1e-9 or not (0<=tci<=100):raise AssertionError('Conservation invalid')
    return {'TCI':float(tci),'FROM':frm,'TO':to,'NET':net}
