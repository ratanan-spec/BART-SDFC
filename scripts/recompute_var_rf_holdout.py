#!/usr/bin/env python3
"""Recompute original expanding-window VAR(2)/Random-Forest holdout forecasts.

Reconstructs the comparison columns of the original first-lag BART rerun kit.
This is a new standalone convenience script; it does NOT refit BART or modify
archived oos_monthly_forecasts_for_dm.csv.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from verify_package import ROOT,FOODS,STATES,make_design

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--max-months',type=int,default=129,help='For a quick smoke test, try 2; default full 129.')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--strict',action='store_true',help='Fail unless every archived VAR/RF prediction matches within 1e-7')
    ap.add_argument('--out',type=Path,default=ROOT/'generated_baselines/recomputed_VAR_RF_129.csv')
    a=ap.parse_args();assert 1<=a.max_months<=129 and a.jobs>=1
    data=pd.read_csv(ROOT/'reproducibility_code/foods_bart_outputs/model_data_1990_2025.csv')
    X,Y,dates=make_design(data)
    assert X.shape==(429,13) and Y.shape==(429,5)
    old=pd.read_csv(ROOT/'oos_monthly_forecasts_for_dm.csv')
    var,rf=[],[]
    for t in range(300,300+a.max_months):
        # VAR(2) food-only lag regressors; chronological refit on all earlier rows.
        A=np.column_stack([np.ones(t),X[:t,:10]])
        beta=np.linalg.lstsq(A,Y[:t],rcond=None)[0]
        var.append(np.r_[1,X[t,:10]]@beta)
        model=RandomForestRegressor(n_estimators=200,max_features=.7,min_samples_leaf=5,
              random_state=2026+t,n_jobs=a.jobs)
        model.fit(X[:t],Y[:t]);rf.append(model.predict(X[t:t+1])[0])
        if (t-299)%20==0 or t==299+a.max_months:
            print(f'computed {t-299}/{a.max_months} holdout dates',flush=True)
    var=np.asarray(var);rf=np.asarray(rf)
    pred=pd.DataFrame({'date':dates.iloc[300:300+a.max_months].to_numpy()})
    max_diffs={'VAR':0.,'RF':0.}
    for j,name in enumerate(FOODS):
        pred[f'{name}_VAR']=var[:,j];pred[f'{name}_RF']=rf[:,j]
        for kind,all_preds in [('VAR',var),('RF',rf)]:
            max_diffs[kind]=max(max_diffs[kind],float(np.max(abs(all_preds[:,j]-old[f'{name}_{kind}'].iloc[:a.max_months].to_numpy()))))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    pred.to_csv(a.out,index=False)
    print('Max absolute difference vs original archived benchmarks:',max_diffs)
    if max_diffs['VAR'] > 1e-7:raise RuntimeError('Archived VAR benchmark not reproduced')
    if max_diffs['RF'] > 1e-7:
        import sklearn
        print('WARN_RF_DIFFERENCE: Archived RF predictions are not exactly reproduced.',flush=True)
        print('Current scikit-learn version:',sklearn.__version__,flush=True)
        print('Archived environment used scikit-learn 1.9.1; version difference may matter. No results overwritten.',flush=True)
        if a.strict:raise RuntimeError('Strict RF exact-replay requirement failed')
    else:print('PASS_MATCHED_ARCHIVED_VAR_RF',a.max_months)

if __name__=='__main__':main()
