#!/usr/bin/env python3
"""Recreate the original full-sample/120-month linear VAR(1) connectedness tables.

This is a benchmark to the *first-lag* BART-SDFC, not a claim of a VAR(2)
comparison. Receiver rows and shock-source columns. The original manuscript's
Table 3/4 use H=12; external states enter Table 4 as grouping variables only.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from verify_package import ROOT, FOODS, STATES, linear_var1_gfevd


def get_groups(state: pd.Series):
    lo, hi = state.quantile([1/3, 2/3])
    # Distinct tied ONI quantiles: >=low and <=high assigned to middle in
    # accordance with the archived manuscript's ONI counts (104/106/102).
    return np.where(state < lo, 'Low', np.where(state > hi, 'High', 'Middle'))


def rolling_connectivity(df: pd.DataFrame, window: int = 120):
    Y = df[FOODS].to_numpy(dtype=float)
    out=[]
    for stop in range(window, len(df)+1):
        segment = Y[stop-window:stop]
        theta,tci = linear_var1_gfevd(segment)
        n = len(FOODS)
        off = theta.copy(); np.fill_diagonal(off,0)
        net = (off.sum(axis=0)-off.sum(axis=1))*100/n
        out.append({'date':df.iloc[stop-1]['date'],'TCI':tci,**{f'NET_{f}':float(net[i]) for i,f in enumerate(FOODS)}})
    return pd.DataFrame(out)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default=str(ROOT/'generated_baselines'))
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(ROOT/'reproducibility_code/foods_bart_outputs/model_data_1990_2025.csv')
    th,tci=linear_var1_gfevd(d[FOODS].to_numpy(float))
    out_tab=100*pd.DataFrame(th,index=FOODS,columns=FOODS)
    frm=(th.sum(axis=1)-np.diag(th))*100/len(FOODS)
    to=(th.sum(axis=0)-np.diag(th))*100/len(FOODS)
    out_tab['FROM']=frm
    out_tab.loc['TO']=list(to)+[np.nan]
    out_tab.loc['NET']=list(to-frm)+[np.nan]
    out_tab.to_csv(out/'table3_full_sample_VAR1.csv')
    r=rolling_connectivity(d)
    assert len(r)==312
    r.to_csv(out/'rolling_120month_VAR1.csv',index=False)
    joined=d.merge(r,on='date',how='inner')
    records=[]
    for state in STATES:
        grp=get_groups(joined[state])
        for label in ('Low','Middle','High'):
            mask=grp==label
            records.append({'State variable':state,'Regime':label,'Mean TCI (%)':float(joined.loc[mask,'TCI'].mean()),'N':int(mask.sum())})
    tab=pd.DataFrame(records)
    tab.to_csv(out/'table4_external_state_terciles.csv',index=False)
    assert abs(tci-33.43814966173529)<1e-8
    print('Linear VAR(1) H12 TCI:',tci)
    print(tab.to_string(index=False))

if __name__=='__main__':main()
