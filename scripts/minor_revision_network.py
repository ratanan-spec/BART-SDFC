#!/usr/bin/env python3
"""Posterior-draw finite-step frozen network engine for the BART-SDFC minor revision.

This is a new audit/extension script for RC2 (NOT the original archived fit).
Inputs are *draw-specific finite-step secant matrices* exported from saved fitted
BART posterior trees; it deliberately does not fabricate unavailable fitted trees.

Accepted array shapes:
  first_lag or lag1: (chains, draws, states, 5, 5)
  lag2 (two_lag mode):  (chains, draws, states, 5, 5)
  Sigma: (5, 5), (chains, draws, 5, 5), or (chains, draws, states, 5, 5)
  state_indices: optional (states,), e.g. [45,90,180,240].
All arrays must represent the SAME chain, draw, state, and response ordering.
Do not use this script to interpret mixed-index modular samples as a jointly
sampled multivariate covariance posterior.

Details: for each draw first stabilize D1 or 10x10 lag2 companion, then propagate
and compute GFEVD, then summarize the resulting nonlinear functionals.  Applying
GFEVD to posterior-mean secants would not reproduce the uncertainty analysis.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

K = 5
NAMES = ["TCI"] + [f"{x}_{i+1}" for x in ("FROM", "TO", "NET") for i in range(K)]
NAMES += [f"EDGE_{i+1}_{j+1}" for i in range(K) for j in range(K) if i != j]
assert len(NAMES) == 36


def finite_step_secants(plus, minus, raw_training_sd, step):
    """(f(x+h*s_j*e_j)-f(x-h*s_j*e_j))/(2*h*s_j).

    plus/minus: (..., 5 output, 5 input) in ORIGINAL response units.
    raw_training_sd: (5,) positive scales of each perturbed raw-return input.
    Returns draw-specific 5x5 matrices, NOT classical tree derivatives.
    """
    a, b = np.asarray(plus, float), np.asarray(minus, float)
    sd = np.asarray(raw_training_sd, float)
    if a.shape != b.shape or a.shape[-2:] != (K, K):
        raise ValueError("plus/minus must have equal shape ending in (5, 5)")
    if sd.shape != (K,) or np.any(sd <= 0) or step <= 0:
        raise ValueError("invalid step or positive raw-input standard deviations")
    return (a-b) / (2.*float(step)*sd)


def spectral_radius(mat):
    return float(np.abs(np.linalg.eigvals(mat)).max())


def stabilize_first_lag(D1, cap=0.98):
    """Capped first-lag 5x5 operator and its draw-specific cap factor."""
    if not 0 < cap < 1:
        raise ValueError("cap must be strictly between zero and one")
    r = spectral_radius(D1)
    tau = min(1., cap/max(r, 1e-15))
    return np.asarray(D1, float)*tau, tau, r


def companion(A1, A2):
    if np.shape(A1) != (K, K) or np.shape(A2) != (K, K):
        raise ValueError("each lag must be 5x5")
    return np.block([[A1, A2], [np.eye(K), np.zeros((K, K))]])


def stabilize_companion(A1, A2, cap=0.98):
    """Use rho(full 10x10 companion); D1*=tau*D1; D2*=tau^2*D2.

    Crucially do NOT scale the identity block of the companion.  The resulting
    companion has eigenvalues tau*lambda(original), within numerical precision.
    """
    if not 0 < cap < 1:
        raise ValueError("cap must be strictly between zero and one")
    C = companion(np.asarray(A1, float), np.asarray(A2, float))
    r = spectral_radius(C)
    tau = min(1., cap/max(r, 1e-15))
    Cstar = companion(tau*np.asarray(A1, float), tau*tau*np.asarray(A2, float))
    rstar = spectral_radius(Cstar)
    if rstar > cap + 1e-9:
        raise ArithmeticError(f"companion stability invariant failed: {rstar}")
    return Cstar, tau, r, rstar


def fevd(impulse_matrices, sigma):
    """Horizon-normalized generalized FEVD with receiver rows/source columns.

    impulse_matrices: (H, 5, 5), Phi_0=I; Sigma is positive definite 5x5.
    Raw GFEVD is normalized by receiver rows, as in the Mathematics manuscript.
    """
    P = np.asarray(impulse_matrices, float)
    S = np.asarray(sigma, float)
    if P.ndim != 3 or P.shape[1:] != (K, K) or P.shape[0] < 1:
        raise ValueError("impulse_matrices must have shape (H,5,5)")
    if S.shape != (K,K) or not np.allclose(S, S.T, atol=1e-10):
        raise ValueError("Sigma must be symmetric 5x5")
    if np.linalg.eigvalsh(S).min() <= 0:
        raise ValueError("Sigma must be positive definite")
    ps = P @ S
    numer = (ps*ps).sum(axis=0) / np.diag(S)[None,:]
    denom = np.einsum("hij,hij->i", ps, P)
    if np.min(denom) <= 0:
        raise ArithmeticError("nonpositive FEVD denominator")
    shares = numer/denom[:,None]
    total = shares.sum(axis=1, keepdims=True)
    if np.min(total) <= 0:
        raise ArithmeticError("nonpositive generalized row total")
    shares /= total
    if not np.allclose(shares.sum(axis=1),1,atol=1e-10):
        raise ArithmeticError("row-normalization failed")
    return shares


def stats_for_one(A1, S, *, mode="first_lag", A2=None, cap=.98, horizon=12):
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if mode == "first_lag":
        B,tau,r=stabilize_first_lag(A1,cap)
        phi = np.eye(K)
        P=[]
        for _ in range(horizon):
            P.append(phi)
            phi=B@phi
        final_rho = spectral_radius(B)
    elif mode == "two_lag":
        C,tau,r,final_rho=stabilize_companion(A1,A2,cap)
        top = np.concatenate([np.eye(K),np.zeros((K,K))],axis=1)
        inject = np.concatenate([np.eye(K),np.zeros((K,K))],axis=0)
        power = np.eye(2*K)
        P=[]
        for _ in range(horizon):
            P.append(top@power@inject)
            power=C@power
    else:
        raise ValueError("mode must be first_lag or two_lag")
    T=fevd(P,S)
    diagonal=np.diag(T)
    f=(1.-diagonal)*(100./K)
    to=(T.sum(axis=0)-diagonal)*(100./K)
    net=to-f
    tci=f.sum()
    if abs(net.sum()) > 1e-8 or not 0 <= tci <=100+1e-9:
        raise ArithmeticError("network accounting invariant failed")
    result=np.array([tci,*f,*to,*net,*(T[i,j] for i in range(K) for j in range(K) if i!=j)],float)
    return result,dict(tau=float(tau),rho_raw=float(r),rho_stabilized=float(final_rho))


def get_sigma(arr,c,d,s,chains,draws,states):
    if arr.shape==(K,K):return arr
    if arr.shape==(chains,draws,K,K):return arr[c,d]
    if arr.shape==(chains,draws,states,K,K):return arr[c,d,s]
    raise ValueError("Sigma shape must be (5,5), (C,D,5,5) or (C,D,S,5,5)")


def from_arrays(lag1, Sigma, *, mode="first_lag", lag2=None, cap=.98, horizon=12):
    A=np.asarray(lag1,float)
    S=np.asarray(Sigma,float)
    if A.ndim!=5 or A.shape[-2:]!=(K,K):
        raise ValueError("lag1 expected (chain,draw,state,5,5)")
    cmax,dmax,smax=A.shape[:3]
    if mode=="two_lag" and (lag2 is None or np.shape(lag2)!=A.shape):
        raise ValueError("two_lag requires lag2 with identical shape")
    results=np.empty((cmax,dmax,smax,len(NAMES)),float)
    aux=np.empty((cmax,dmax,smax,3),float)
    for c in range(cmax):
        for d in range(dmax):
            for s in range(smax):
                x,meta=stats_for_one(A[c,d,s],get_sigma(S,c,d,s,cmax,dmax,smax),mode=mode,
                      A2=None if lag2 is None else lag2[c,d,s],cap=cap,horizon=horizon)
                results[c,d,s]=x
                aux[c,d,s]=[meta[k] for k in ("tau","rho_raw","rho_stabilized")]
    return results,aux


def diagnostics(arr, state_names):
    """ArviZ diagnostics by state and functional, NEVER assert 429-date convergence."""
    from importlib.util import find_spec
    if find_spec("arviz") is None:
        return {"status":"not_run_arviz_unavailable"}
    import arviz as az
    if arr.shape[0]<4 or arr.shape[1]<100:
        return {"status":"not_run_short_input_not_valid_convergence_evidence",
                "n_chains":int(arr.shape[0]),"draws":int(arr.shape[1])}
    by_state={}
    for state in range(arr.shape[2]):
        A=arr[:,:,state,:]
        rh=np.asarray(az.rhat(A,method="rank"),float)
        bulk=np.asarray(az.ess(A,method="bulk"),float)
        tail=np.asarray(az.ess(A,method="tail",prob=(.05,.95)),float)
        assert rh.shape==(len(NAMES),)
        ok=(rh<=1.01)&(bulk>=400)&(tail>=400)
        by_state[str(state_names[state])] = {
            "n_pass":int(ok.sum()),"n_functionals":len(NAMES),
            "max_rank_Rhat":float(rh.max()),"min_bulk_ESS":float(bulk.min()),
            "min_tail_ESS":float(tail.min()),"all_pass":bool(ok.all()),
            "functionals":{n:{"rank_Rhat":float(rh[i]),"bulk_ESS":float(bulk[i]),
               "tail_ESS":float(tail[i]),"pass":bool(ok[i])} for i,n in enumerate(NAMES)}}
    return {"status":"computed_for_supplied_states_only","states":by_state,
            "warning":"Modular equation/covariance coupling is NOT a full joint multivariate posterior."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,help="NPZ with lag1, Sigma, optional lag2/state_indices")
    parser.add_argument("--mode",choices=["first_lag","two_lag"],required=True)
    parser.add_argument("--out",required=True,help="new output prefix; files must not exist")
    parser.add_argument("--cap",type=float,default=.98)
    parser.add_argument("--horizon",type=int,default=12)
    args=parser.parse_args()
    with np.load(args.input,allow_pickle=False) as obj:
        lag1=np.array(obj["lag1"],float)
        sigma=np.array(obj["Sigma"],float)
        lag2=np.array(obj["lag2"],float) if "lag2" in obj else None
        states=obj["state_indices"].astype(int).tolist() if "state_indices" in obj else list(range(lag1.shape[2]))
    if len(states)!=lag1.shape[2]:raise ValueError("bad state_indices length")
    out=Path(args.out)
    for suffix in (".npz",".json"):
        if out.with_suffix(suffix).exists():raise FileExistsError(str(out.with_suffix(suffix)))
    vals,meta=from_arrays(lag1,sigma,mode=args.mode,lag2=lag2,cap=args.cap,horizon=args.horizon)
    np.savez_compressed(out.with_suffix(".npz"),functionals=vals,labels=np.array(NAMES),
                        state_indices=np.array(states,dtype=int),tau_rho=meta)
    report={"mode":args.mode,"horizon":args.horizon,"cap":args.cap,
            "chains":int(vals.shape[0]),"draws_per_chain":int(vals.shape[1]),
            "selected_states":states,"n_selected_states":len(states),
            "TCI_mean_by_selected_state":vals[:,:,:,0].mean(axis=(0,1)).tolist(),
            "diagnostics":diagnostics(vals,states),
            "bounds":"selected posterior-evaluation states only, not all 429 monthly states",
            "covariance":"post-fit modular pairing or supplied Sigma; not necessarily full joint posterior",
            "scope":"frozen local surrogate, not state-updated stochastic nonlinear GIRF or causal FEVD"}
    out.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("WROTE",out.with_suffix(".npz"),out.with_suffix(".json"))

if __name__=="__main__":main()
