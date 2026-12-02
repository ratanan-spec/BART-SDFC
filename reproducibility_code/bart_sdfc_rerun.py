"""Refit five BART equations and propagate posterior draws to SDFC networks.

This script is a new rerun, not a reproduction of the archived posterior. It uses
current, explicitly recorded PyMC/PyMC-BART versions and the archived processed
monthly data. Posterior connectedness intervals are conditional on a fixed
training-residual covariance matrix, as in the manuscript's stated operator.
"""
import os
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=,mode=FAST_COMPILE,linker=py")

from pathlib import Path
import hashlib
import json
import platform
import subprocess
import warnings

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pymc_bart as pmb
import pymc_bart.bart as bartmod
import xarray as xr
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "foods_bart_outputs" / "model_data_1990_2025.csv"
OLD_FORECASTS = ROOT.parent / "oos_monthly_forecasts_for_dm.csv"
OUT = ROOT / "bart_sdfc_rerun_outputs"
OUT.mkdir(parents=True, exist_ok=True)

FOODS = ["Maize", "Wheat, US HRW", "Rice, Thai 5%", "Soybeans", "Soybean meal"]
STATES = ["Crude oil, average", "Fertilizers", "ONI"]
H_GRID = [0.025, 0.05, 0.10, 0.20]
STABILITY_CAPS = [0.95, 0.98]
LAGS = 2
TREES = int(os.getenv("SDFC_TREES", "30"))
CHAINS = int(os.getenv("SDFC_CHAINS", "4"))
TUNE = int(os.getenv("SDFC_TUNE", "8000"))
DRAWS = int(os.getenv("SDFC_DRAWS", "8000"))
SENS_DRAWS_PER_CHAIN = int(os.getenv("SDFC_SENS_DRAWS_PER_CHAIN", "500"))
HORIZON = int(os.getenv("SDFC_HORIZON", "12"))
SEED_BASE = int(os.getenv("SDFC_SEED", "20261103"))


class LocalManager:
    """Socket-free manager shim used by the archived PyMC-BART workflow."""
    def list(self):
        return []


bartmod.Manager = lambda: LocalManager()


def make_design(df):
    parts, names = [], []
    for lag in range(1, LAGS + 1):
        parts.append(df[FOODS].shift(lag))
        names += [f"{c}_L{lag}" for c in FOODS]
    parts.append(df[STATES].shift(1))
    names += [f"{c}_L1" for c in STATES]
    X = pd.concat(parts, axis=1)
    X.columns = names
    joined = pd.concat([df[["date"]], df[FOODS], X], axis=1).dropna().reset_index(drop=True)
    return joined["date"], joined[FOODS], joined[names], names


def posterior_prediction_draws(model, idata, Xnew, seed):
    """Return BART conditional-mean draws with shape chain x draw x row."""
    with model:
        pm.set_data({"X": np.asarray(Xnew, dtype=float)})
        pp = pm.sample_posterior_predictive(
            idata,
            var_names=["mu"],
            predictions=True,
            sample_vars=["mu"],
            progressbar=False,
            random_seed=seed,
        )
    da = pp.predictions["mu"]
    other_dims = [d for d in da.dims if d not in ("chain", "draw")]
    return da.transpose("chain", "draw", *other_dims).values.reshape(
        da.sizes["chain"], da.sizes["draw"], -1
    )


def gfevd_batch(A, Sigma, horizon):
    """Normalized generalized FEVD for a batch of stable 5x5 operators."""
    nvar = A.shape[-1]
    batch = A.shape[:-2]
    phi = np.broadcast_to(np.eye(nvar), batch + (nvar, nvar)).copy()
    num = np.zeros(batch + (nvar, nvar), dtype=float)
    den = np.zeros(batch + (nvar,), dtype=float)
    sigdiag = np.maximum(np.diag(Sigma), 1e-12)
    for _ in range(horizon):
        ps = phi @ Sigma
        den += np.diagonal(ps @ phi.swapaxes(-1, -2), axis1=-2, axis2=-1)
        num += (ps ** 2) / sigdiag
        phi = A @ phi
    theta = num / np.maximum(den[..., :, None], 1e-12)
    theta = theta / np.maximum(theta.sum(axis=-1, keepdims=True), 1e-12)
    return theta


def network_from_draws(A_draws, Sigma, horizon, cap):
    """Compute TCI/NET for all posterior draws and states, in memory-safe chunks."""
    chains, draws, nobs, nvar, _ = A_draws.shape
    tci = np.empty((chains, draws, nobs), dtype=np.float32)
    net = np.empty((chains, draws, nobs, nvar), dtype=np.float32)
    for c in range(chains):
        for start in range(0, draws, 20):
            stop = min(start + 20, draws)
            A = A_draws[c, start:stop]
            rho = np.max(np.abs(np.linalg.eigvals(A)), axis=-1)
            scale = np.minimum(1.0, cap / np.maximum(rho, 1e-12))
            Astable = A * scale[..., None, None]
            theta = gfevd_batch(Astable, Sigma, horizon)
            diag = np.diagonal(theta, axis1=-2, axis2=-1)
            from_ = theta.sum(axis=-1) - diag
            to_ = theta.sum(axis=-2) - diag
            tci[c, start:stop] = ((theta.sum(axis=(-2, -1)) - diag.sum(axis=-1)) * 100.0 / nvar)
            net[c, start:stop] = (to_ - from_) * (100.0 / nvar)
    return tci, net


def nw_lrv(d, lag=4):
    d = np.asarray(d, dtype=float)
    u = d - d.mean()
    T = len(d)
    lrv = np.dot(u, u) / T
    for k in range(1, lag + 1):
        gamma = np.dot(u[k:], u[:-k]) / T
        weight = 1 - k / (lag + 1)
        lrv += 2 * weight * gamma
    return max(float(lrv), 1e-15)


def dm_test(e1, e2, lag=4):
    """Harvey-Leybourne-Newbold adjusted DM test; negative statistic favors e1."""
    d = np.asarray(e1, dtype=float) ** 2 - np.asarray(e2, dtype=float) ** 2
    T = len(d)
    dm = d.mean() / np.sqrt(nw_lrv(d, lag) / T)
    hln = np.sqrt((T - 1) / T)
    adjusted = dm * hln
    pvalue = 2 * stats.t.sf(abs(adjusted), df=T - 1)
    return float(adjusted), float(pvalue)


def diagnostics_for_idata(idata, target):
    summary = az.summary(idata, kind="diagnostics")
    summary.to_csv(OUT / f"diagnostics_{target.replace(' ', '_').replace(',', '')}.csv")
    rhat = pd.to_numeric(summary.get("r_hat"), errors="coerce")
    essb = pd.to_numeric(summary.get("ess_bulk"), errors="coerce")
    esst = pd.to_numeric(summary.get("ess_tail"), errors="coerce")
    return {
        "response": target,
        "max_rhat": float(rhat.max()) if rhat.notna().any() else np.nan,
        "min_ess_bulk": float(essb.min()) if essb.notna().any() else np.nan,
        "min_ess_tail": float(esst.min()) if esst.notna().any() else np.nan,
        "diagnostic_rows": len(summary),
    }


def metric_diagnostic(values, name, h, cap):
    da = xr.DataArray(values, dims=("chain", "draw"))
    return {
        "h": h,
        "stability_cap": cap,
        "quantity": name,
        "rhat": float(np.asarray(az.rhat(da)).squeeze()),
        "ess_bulk": float(np.asarray(az.ess(da, method="bulk")).squeeze()),
        "ess_tail": float(np.asarray(az.ess(da, method="tail")).squeeze()),
    }


def environment_record():
    import importlib.metadata as md
    packages = ["pymc", "pymc-bart", "arviz", "numpy", "pandas", "scipy", "pytensor", "bartrs"]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: md.version(p) for p in packages},
        "chains": CHAINS,
        "tune": TUNE,
        "draws": DRAWS,
        "trees": TREES,
        "sensitivity_draws_per_chain": SENS_DRAWS_PER_CHAIN,
        "h_grid": H_GRID,
        "stability_caps": STABILITY_CAPS,
        "horizon": HORIZON,
        "seed_base": SEED_BASE,
        "processed_data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "sigma_uncertainty": "conditional intervals; Sigma is fixed at the posterior-mean training-residual covariance",
    }


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing processed monthly input: {DATA}")
    df = pd.read_csv(DATA)
    dates, Y, Xdf, names = make_design(df)
    X = Xdf.to_numpy(dtype=float)
    Yv = Y.to_numpy(dtype=float)
    n = len(X)
    split = int(np.floor(0.70 * n))
    xm, xs = X[:split].mean(axis=0), X[:split].std(axis=0)
    xs[xs == 0] = 1.0
    Xz = (X - xm) / xs

    if len(X) != 429 or n - split != 129:
        warnings.warn(f"Unexpected design sizes: n={n}, split={split}, holdout={n-split}")
    if len(names) < 5:
        raise ValueError("At least five first-lag food predictors are required")

    posterior_fit_means = np.zeros((split, len(FOODS)))
    forecast_mean = np.zeros((n, len(FOODS)))
    diagnostics = []
    A_by_h = None
    sensitivity_draw_count = None

    for response, target in enumerate(FOODS):
        print(f"\n=== Fitting {target} ({response+1}/{len(FOODS)}) ===", flush=True)
        y = Yv[:, response]
        with pm.Model() as model:
            xdata = pm.Data("X", Xz[:split])
            sigma = pm.HalfNormal("sigma", sigma=max(float(y[:split].std()), 1.0))
            mu = pmb.BART("mu", X=xdata, Y=y[:split], m=TREES)
            pm.Normal("obs", mu=mu, sigma=sigma, observed=y[:split])
            idata = pm.sample(
                draws=DRAWS,
                tune=TUNE,
                chains=CHAINS,
                cores=1,
                random_seed=SEED_BASE + response,
                progressbar=True,
                compute_convergence_checks=True,
                target_accept=0.95,
            )
        idata.to_netcdf(OUT / f"posterior_{response+1}_{target.replace(' ', '_').replace(',', '')}.nc")
        diagnostics.append(diagnostics_for_idata(idata, target))

        mu_train = idata.posterior["mu"].mean(("chain", "draw")).values.reshape(-1)
        posterior_fit_means[:, response] = mu_train
        sens = idata.isel(draw=slice(max(0, DRAWS - SENS_DRAWS_PER_CHAIN), DRAWS))
        ccount = sens.posterior.sizes["chain"]
        dcount = sens.posterior.sizes["draw"]
        if A_by_h is None:
            sensitivity_draw_count = (ccount, dcount)
            A_by_h = {h: np.empty((ccount, dcount, n, len(FOODS), len(FOODS)), dtype=np.float32) for h in H_GRID}
        elif sensitivity_draw_count != (ccount, dcount):
            raise RuntimeError("Posterior draw dimensions differ across equations")

        pred_base = posterior_prediction_draws(model, sens, Xz, SEED_BASE + 1000 + response)
        forecast_mean[:, response] = pred_base.mean(axis=(0, 1))

        for h_idx, h in enumerate(H_GRID):
            blocks = [Xz]
            for k in range(5):
                xp = Xz.copy(); xp[:, k] += h
                xm_ = Xz.copy(); xm_[:, k] -= h
                blocks.extend([xp, xm_])
            Xeval = np.vstack(blocks)
            pred = posterior_prediction_draws(model, sens, Xeval, SEED_BASE + 2000 + response * 100 + h_idx)
            pred = pred.reshape(ccount, dcount, 1 + 10, n)
            for k in range(5):
                fplus = pred[:, :, 1 + 2*k, :]
                fminus = pred[:, :, 2 + 2*k, :]
                A_by_h[h][:, :, :, response, k] = ((fplus - fminus) / (2 * h * xs[k])).astype(np.float32)
            print(f"  response predictions complete for h={h:g}", flush=True)

        del model, idata, sens, pred_base

    residuals = Yv[:split] - posterior_fit_means
    Sigma = np.cov(residuals, rowvar=False, ddof=1)
    np.savetxt(OUT / "training_residual_covariance.csv", Sigma, delimiter=",")
    pd.DataFrame(diagnostics).to_csv(OUT / "mcmc_diagnostics_summary.csv", index=False)

    # Update only the BART columns in the archived common-holdout forecast file.
    dates_str = pd.to_datetime(dates.iloc[split:]).dt.strftime("%Y-%m-%d").to_numpy()
    old = pd.read_csv(OLD_FORECASTS)
    old_dates = pd.to_datetime(old["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    if not np.array_equal(dates_str, old_dates):
        raise ValueError("Archived forecast dates do not match the new chronological holdout")
    actual = Yv[split:]
    forecast_rows, dm_rows = [], []
    for j, target in enumerate(FOODS):
        bart_pred = forecast_mean[split:, j]
        old[f"{target}_BART"] = bart_pred
        forecast_rows.append({
            "series": target,
            "n_test": len(actual),
            "BART_RMSE": mean_squared_error(actual[:, j], bart_pred) ** 0.5,
            "BART_MAE": mean_absolute_error(actual[:, j], bart_pred),
        })
        for benchmark in ["VAR", "RF"]:
            benchmark_pred = old[f"{target}_{benchmark}"].to_numpy(dtype=float)
            dmstat, pvalue = dm_test(actual[:, j] - bart_pred, actual[:, j] - benchmark_pred, lag=4)
            dm_rows.append({"series": target, "comparison": f"BART vs {benchmark}", "n": len(actual), "dm_hln": dmstat, "p_value": pvalue, "nw_lag": 4})
    old.to_csv(OUT / "oos_monthly_forecasts_updated.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv(OUT / "bart_oos_scores.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(OUT / "dm_tests_updated_bart.csv", index=False)

    date_values = pd.to_datetime(dates).dt.strftime("%Y-%m-%d").to_numpy()
    statewise_rows, overall_rows, network_diags = [], [], []
    overall_posterior_draw_rows = []
    for h in H_GRID:
        for cap in STABILITY_CAPS:
            print(f"\n=== Connectedness: h={h:g}, cap={cap:g} ===", flush=True)
            tci_draw, net_draw = network_from_draws(A_by_h[h], Sigma, HORIZON, cap)
            tci_mean = tci_draw.mean(axis=(0, 1))
            tci_lo, tci_hi = np.quantile(tci_draw, [0.025, 0.975], axis=(0, 1))
            net_mean = net_draw.mean(axis=(0, 1))
            net_lo, net_hi = np.quantile(net_draw, [0.025, 0.975], axis=(0, 1))
            for t, dt in enumerate(date_values):
                row = {"date": dt, "h": h, "stability_cap": cap,
                       "TCI_mean": tci_mean[t], "TCI_q025": tci_lo[t], "TCI_q975": tci_hi[t]}
                for j, target in enumerate(FOODS):
                    row[f"NET_{target}_mean"] = net_mean[t, j]
                    row[f"NET_{target}_q025"] = net_lo[t, j]
                    row[f"NET_{target}_q975"] = net_hi[t, j]
                statewise_rows.append(row)

            tci_overall_draw = tci_draw.mean(axis=2)
            net_overall_draw = net_draw.mean(axis=2)
            for c in range(tci_overall_draw.shape[0]):
                for d in range(tci_overall_draw.shape[1]):
                    draw_row = {"h": h, "stability_cap": cap, "chain": c + 1, "draw": d + 1,
                                "mean_TCI": float(tci_overall_draw[c, d])}
                    for j, target in enumerate(FOODS):
                        draw_row[f"mean_NET_{target}"] = float(net_overall_draw[c, d, j])
                    overall_posterior_draw_rows.append(draw_row)
            overall_row = {"h": h, "stability_cap": cap,
                           "mean_TCI": float(tci_overall_draw.mean()),
                           "TCI_q025": float(np.quantile(tci_overall_draw, .025)),
                           "TCI_q975": float(np.quantile(tci_overall_draw, .975))}
            for j, target in enumerate(FOODS):
                arr = net_overall_draw[:, :, j]
                overall_row[f"mean_NET_{target}"] = float(arr.mean())
                overall_row[f"NET_{target}_q025"] = float(np.quantile(arr, .025))
                overall_row[f"NET_{target}_q975"] = float(np.quantile(arr, .975))
                network_diags.append(metric_diagnostic(arr, f"mean_NET_{target}", h, cap))
            overall_rows.append(overall_row)
            network_diags.append(metric_diagnostic(tci_overall_draw, "mean_TCI", h, cap))

    pd.DataFrame(statewise_rows).to_csv(OUT / "statewise_connectedness_posterior_summary.csv", index=False)
    pd.DataFrame(overall_rows).to_csv(OUT / "connectedness_h_stability_summary.csv", index=False)
    pd.DataFrame(network_diags).to_csv(OUT / "connectedness_posterior_diagnostics.csv", index=False)
    pd.DataFrame(overall_posterior_draw_rows).to_csv(OUT / "connectedness_overall_posterior_draws.csv", index=False)
    (OUT / "run_metadata.json").write_text(json.dumps(environment_record(), indent=2))
    print("\nRun complete. Review both MCMC and connectedness-draw diagnostics; do not treat warnings as resolved automatically.", flush=True)
    print(pd.DataFrame(diagnostics).to_string(index=False), flush=True)
    print(pd.DataFrame(overall_rows).to_string(index=False), flush=True)
    print(pd.DataFrame(dm_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
