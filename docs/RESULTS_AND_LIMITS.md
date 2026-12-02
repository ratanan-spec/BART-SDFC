# Results map and limitations

| Article object / replication question | Source / command | Status in this bundle |
|---|---|---|
| Monthly return input 431 rows / lagged two-step design 429 | `reproducibility_code/foods_bart_outputs/model_data_1990_2025.csv`; `scripts/verify_package.py` | **Verified** |
| Full-sample VAR(1), generalized FEVD (H=12), TCI 33.43815% | `scripts/linear_benchmarks.py` | **Independently recomputed** |
| 120-month rolling VAR(1) and external-state terciles | `scripts/linear_benchmarks.py` | **Independently recomputed; matches reported rounded values** |
| Five BART equations, 30 trees, 4×8000 retained draws per equation | Original `reproducibility_code/bart_sdfc_rerun.py` / original `mcmc_diagnostics_summary.csv` | **Archived script/results; full MCMC not re-executed** |
| First-lag finite step (h=0.05) spectral cap 0.98, H=12, TCI 39.21988% | Original `connectedness_h_stability_summary.csv` | **Verified archived result, no new posterior refit** |
| Four h widths × two caps, statewise TCI/NET, firstlag 429 states | Original `statewise_connectedness_posterior_summary.csv` | **Verified row/date/grids only; matrices/posterior trees not included** |
| Network posterior diagnostics, 5 response diagnostic tables | Original CSV files | **Verified summary, conditional on post-fit Sigma** |
| Matched 129 holdout forecasts and 10 DM comparisons vs VAR, RF | Original `oos_monthly_forecasts_updated.csv`, `dm_tests_updated_bart.csv` | **Recomputed DM tests and RMSE/MAE from archived predictions** |
| Regenerating 129-month VAR(2)/RF benchmark forecasts | `scripts/recompute_var_rf_holdout.py` | **VAR exact to floating-point; RF differs on 8 holdout dates using scikit-learn 1.8.0 vs archived 1.9.1. Do not claim strict cross-version replay** |
| Original publication Figures 6/7/8 | Original `figure6.png`, `figure7.png`, `figure8.png` | **Image files archived; alternate CSV-based plots available** |
| Original exact posterior NetCDF / fitted trees | Not present in original compact archive | **Not available; needs original checkpoints or refitting** |
| Full joint tree+covariance MCMC, linear-to-nonlinear causal identification | Not the original estimator | **Not claimed / not supplied** |
| Later V240–V254 nonlinear recovery and comparison simulations | Other post-review work | **Explicitly excluded** |

**Scientific interpretation:** first-lag frozen local predictive connectedness; not full nonlinear state-updated GIRF or identified causality. Five conditional means were separately fitted; estimated cross-innovation Sigma is held fixed when propagating the BART posterior in this original rerun. Numerical convergence of monitored quantities does not prove that the estimator recovers the true economic network.
