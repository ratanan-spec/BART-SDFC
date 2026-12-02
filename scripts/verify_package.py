#!/usr/bin/env python3
"""Offline verification of BART-SDFC *archived* first-round rerun results.

No fitted-tree NetCDF is needed. Verification is not a substitute for independent
MCMC refitting and is not an assertion that the archived environment is identical
to the initial unpublished/computational environment.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'reproducibility_code'
DATA = SRC / 'foods_bart_outputs' / 'model_data_1990_2025.csv'
RESULTS = SRC / 'bart_sdfc_rerun_outputs'
FOODS = ['Maize', 'Wheat, US HRW', 'Rice, Thai 5%', 'Soybeans', 'Soybean meal']
STATES = ['Crude oil, average', 'Fertilizers', 'ONI']


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    predictors = []
    for lag in (1, 2):
        shifted = df[FOODS].shift(lag).copy()
        shifted.columns = [f'{s}_L{lag}' for s in FOODS]
        predictors.append(shifted)
    shifted = df[STATES].shift(1).copy()
    shifted.columns = [f'{s}_L1' for s in STATES]
    predictors.append(shifted)
    Xdf = pd.concat(predictors, axis=1)
    merged = pd.concat([df[['date']], df[FOODS], Xdf], axis=1).dropna()
    return merged.iloc[:, 6:].to_numpy(float), merged[FOODS].to_numpy(float), merged['date']


def linear_var1_gfevd(data: np.ndarray, horizon: int = 12) -> tuple[np.ndarray, float]:
    n = len(data) - 1
    design = np.column_stack([np.ones(n), data[:-1]])
    target = data[1:]
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    res = target - design @ coeff
    covariance = res.T @ res / (n - design.shape[1])
    A = coeff[1:].T
    phi = np.eye(5)
    raw = np.zeros((5, 5))
    denom = np.zeros(5)
    for _ in range(horizon):
        ps = phi @ covariance
        raw += (ps ** 2) / np.diag(covariance)[None, :]
        denom += np.diag(ps @ phi.T)
        phi = A @ phi
    theta = raw / denom[:, None]
    theta /= theta.sum(axis=1, keepdims=True)
    return theta, 100.0 * (theta.sum() - np.trace(theta)) / 5


def nw_variance(d: np.ndarray, lag: int) -> float:
    u = d - d.mean()
    t = len(u)
    out = float(np.dot(u, u) / t)
    for k in range(1, lag + 1):
        out += 2 * (1 - k / (lag + 1)) * float(np.dot(u[k:], u[:-k]) / t)
    return max(out, 1e-15)


def dm_pvalue(err_bart: np.ndarray, err_ref: np.ndarray, lag: int = 4) -> tuple[float, float]:
    d = np.square(err_bart) - np.square(err_ref)
    T = len(d)
    dm = float(d.mean() / np.sqrt(nw_variance(d, lag) / T))
    hln = math.sqrt((T - 1) / T)
    return dm * hln, float(2 * student_t.sf(abs(dm * hln), df=T - 1))


def run_checks() -> dict:
    issues, verified = [], {}
    if not DATA.exists():
        raise FileNotFoundError(DATA)
    df = pd.read_csv(DATA)
    actual_columns = ['date'] + FOODS + STATES
    assert df.columns.tolist() == actual_columns, 'Unexpected input columns'
    assert df.shape == (431, 9), df.shape
    assert df['date'].iloc[0] == '1990-02-28'
    assert df['date'].iloc[-1] == '2025-12-31'
    assert df.isna().sum().sum() == 0
    X, Y, dates = make_design(df)
    assert X.shape == (429, 13) and Y.shape == (429, 5)
    train_n, test_n = 300, 129
    assert X[:train_n].shape == (300, 13)
    verified['data'] = {'rows':len(df),'lagged_design_rows':len(X), 'predictors':13,
                        'train_rows':train_n, 'holdout_rows':test_n, 'sha256':sha256(DATA)}
    theta, tci = linear_var1_gfevd(df[FOODS].to_numpy(float))
    assert np.allclose(theta.sum(axis=1), 1.0, atol=1e-12)
    assert abs(tci - 33.43814966173529) < 1e-8, tci
    verified['linear_VAR1_TCI_percent'] = tci
    all8 = pd.read_csv(RESULTS / 'connectedness_h_stability_summary.csv')
    assert len(all8) == 8
    assert set(all8['h']) == {0.025, 0.05, 0.10, 0.20}
    assert set(all8['stability_cap']) == {0.95, 0.98}
    b = all8.loc[np.isclose(all8['h'], .05) & np.isclose(all8['stability_cap'], .98)]
    assert len(b) == 1
    baseline = b.iloc[0]
    assert abs(baseline['mean_TCI'] - 39.21987533569336) < 1e-9
    assert abs(baseline['TCI_q025'] - 37.098121643066406) < 1e-9
    assert abs(baseline['TCI_q975'] - 41.55310821533203) < 1e-9
    verified['BART_firstlag_baseline'] = {'TCI_mean':float(baseline['mean_TCI']),
      'TCI_q025':float(baseline['TCI_q025']), 'TCI_q975':float(baseline['TCI_q975']),
      'h':0.05,'cap':0.98,'horizon':12,'grid_rows':len(all8)}
    monthly = pd.read_csv(RESULTS / 'statewise_connectedness_posterior_summary.csv')
    assert monthly.shape[0] == 429 * 8
    assert monthly['date'].nunique() == 429
    verified['statewise_rows'] = int(len(monthly))
    mcmc = pd.read_csv(RESULTS / 'mcmc_diagnostics_summary.csv')
    assert set(mcmc['response']) == set(FOODS)
    assert mcmc['max_rhat'].max() < 1.01 and mcmc['min_ess_bulk'].min() > 400
    verified['MCMC_summary'] = {'five_equations':len(mcmc),
      'max_rank_rhat':float(mcmc['max_rhat'].max()),
      'min_bulk_ESS':float(mcmc['min_ess_bulk'].min()),
      'min_tail_ESS':float(mcmc['min_ess_tail'].min())}
    nd = pd.read_csv(RESULTS / 'connectedness_posterior_diagnostics.csv')
    assert len(nd) == 48 and nd['rhat'].max() < 1.01
    verified['network_diagnostics'] = {'rows':len(nd),'max_rhat':float(nd['rhat'].max())}
    forecasts = pd.read_csv(RESULTS / 'oos_monthly_forecasts_updated.csv')
    oos = pd.read_csv(RESULTS / 'bart_oos_scores.csv')
    dm = pd.read_csv(RESULTS / 'dm_tests_updated_bart.csv')
    assert len(forecasts) == test_n and len(dm) == 10 and len(oos) == 5
    for j, name in enumerate(FOODS):
        e = forecasts[f'{name}_actual'].to_numpy() - forecasts[f'{name}_BART'].to_numpy()
        row = oos.loc[oos['series'] == name].iloc[0]
        assert abs(np.sqrt(np.mean(np.square(e))) - row['BART_RMSE']) < 1e-10
        assert abs(np.mean(np.abs(e)) - row['BART_MAE']) < 1e-10
        for ref_name in ('VAR', 'RF'):
            e_ref = forecasts[f'{name}_actual'].to_numpy() - forecasts[f'{name}_{ref_name}'].to_numpy()
            stat, pv = dm_pvalue(e, e_ref)
            k = dm.loc[(dm['series'] == name) & (dm['comparison'] == f'BART vs {ref_name}')]
            assert len(k) == 1
            assert abs(k.iloc[0]['dm_hln']-stat) < 1e-10
            assert abs(k.iloc[0]['p_value']-pv) < 1e-10
    # Original initial-submission Table 5 (rounded to three decimals) is
    # independently readable in the frozen original manuscript.
    initial_table5 = {
        'Maize': (5.672, 4.445, 5.716, 5.618),
        'Wheat, US HRW': (5.918, 4.519, 6.035, 6.025),
        'Rice, Thai 5%': (4.929, 3.830, 5.013, 4.918),
        'Soybeans': (4.538, 3.305, 4.690, 4.601),
        'Soybean meal': (5.203, 3.890, 5.262, 5.311),
    }
    for name,(bart_rmse,bart_mae,var_rmse,rf_rmse) in initial_table5.items():
        actual = forecasts[f'{name}_actual'].to_numpy()
        checks = [
            np.sqrt(np.mean((actual-forecasts[f'{name}_BART'].to_numpy())**2)),
            np.mean(np.abs(actual-forecasts[f'{name}_BART'].to_numpy())),
            np.sqrt(np.mean((actual-forecasts[f'{name}_VAR'].to_numpy())**2)),
            np.sqrt(np.mean((actual-forecasts[f'{name}_RF'].to_numpy())**2)),
        ]
        for v,target in zip(checks,(bart_rmse,bart_mae,var_rmse,rf_rmse)):
            assert abs(round(float(v),3)-target)<1e-12,(name,v,target)
    verified['forecast'] = {'n_test_dates':test_n,'DM_comparisons':10,'min_pvalue':float(dm['p_value'].min()),'all_p_ge_0.05':bool((dm['p_value'] >= .05).all()), 'initial_submission_Table5_all_five_market_rows_matched_to_3dp':True}
    meta = json.loads((RESULTS / 'run_metadata.json').read_text())
    assert meta['processed_data_sha256'] == sha256(DATA)
    assert meta['draws'] == 8000 and meta['tune'] == 8000
    assert meta['chains'] == 4 and meta['trees'] == 30
    verified['metadata'] = {'python':meta['python'], 'seed_base':meta['seed_base'],
      'posterior_draws_per_chain':meta['draws'], 'sensitivity_draws_per_chain':meta['sensitivity_draws_per_chain']}
    issues.append('Posterior fitted-tree NetCDF files are not included. Full independent MCMC fit was not re-executed during this verification.')
    issues.append('The 2026-11-03 rerun outputs were archived after the first manuscript submission; this is not a byte-identical snapshot of the initial computation.')
    return {'status':'PASS_ARCHIVED_OUTPUTS','checks':verified,'limitations':issues}


if __name__ == '__main__':
    report = run_checks()
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if len(sys.argv)>1 and sys.argv[1] == '--write-report':
        (ROOT / 'VERIFICATION_REPORT.json').write_text(json.dumps(report,indent=2))
