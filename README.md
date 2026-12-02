# BART–SDFC — Source Code Release v1.0.0

**Article:** Bunnag, T. (2026). *BART–SDFC: A Finite-Step Framework for State-Conditional Connectedness in Agricultural Commodity Markets*. **Mathematics, 14**(23), Article 4428. https://doi.org/10.3390/math14234428

**Author:** Tanattrin Bunnag  
**Published:** 2 December 2026  
**Software version:** 1.0.0  
**Repository:** https://github.com/ratanan-spec/BART-SDFC  
**License:** MIT (original source code in this package only)

## Scope

This is a **code-only source release** for the BART–SDFC article. It contains the archived BART fitting/reanalysis source, finite-step network utilities, supporting scripts, mathematical tests, and documentation. The archived BART fitting script is supplied unchanged from the original-model rerun archive; its SHA-256 is recorded in `RELEASE_MANIFEST.json`.

The package deliberately excludes:

- raw or processed empirical datasets and benchmark forecast CSVs;
- fitted BART trees, posterior NetCDF files, posterior draws, serialized checkpoints, and other fitted-model objects;
- unpublished research experiments, private notebooks, logs, reviewer correspondence, manuscripts, and personal records.

**This is not a complete exact empirical replication package.** The full BART refit requires the appropriate lawfully obtained input data and the pinned PyMC-BART environment. The full four-chain MCMC refit was not run during preparation of this code release. The original fitted posterior objects are not included.

## Quick start: run the code-only checks

Use Python 3.12 or later for the mathematical tests. The original full BART refit environment is pinned separately in `requirements-pinned.txt`.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
python -m py_compile reproducibility_code/bart_sdfc_rerun.py scripts/*.py validation/*.py tests/*.py
```

Expected test result for this release: **9 passed, 1 skipped**. The skipped test, `tests/test_original_archived_results.py`, requires empirical input and archived result files that are intentionally not included. See `TEST_REPORT.md` for the exact environment and additional smoke tests.

## Synthetic network-engine smoke test

The following creates toy matrices solely to test the software. They are not fitted posterior draws and have no empirical or scientific interpretation.

```bash
python scripts/generate_toy_posterior_example.py --out toy_posterior.npz
python scripts/minor_revision_network.py --input toy_posterior.npz --mode first_lag --out toy_first_lag
python scripts/minor_revision_network.py --input toy_posterior.npz --mode two_lag --out toy_two_lag
```

The `minor_revision_network.py` engine expects **draw-specific finite-step secant matrices** exported from fitted BART posterior predictions. It does not reconstruct fitted trees or manufacture unavailable posterior draws. See `docs/INPUT_ARRAY_SCHEMA.md`.

## Main files

- `reproducibility_code/bart_sdfc_rerun.py` — unchanged original BART fitting/reanalysis script for the five-commodity, first-lag specification. It requires external data and the pinned environment.
- `scripts/minor_revision_network.py` — draw-level first-lag and two-lag frozen-network calculations.
- `scripts/linear_benchmarks.py` — linear VAR benchmark utilities; requires the corresponding input data.
- `scripts/prepare_inputs.py` — optional preparation from locally downloaded World Bank and NOAA source files.
- `scripts/run_refit_safely.py` — non-destructive refit wrapper; dry-run by default. Full MCMC requires the original input data and substantial compute.
- `scripts/verify_package.py` — archived empirical-output verifier. It cannot complete from this code-only archive because the empirical data and reference-output files are excluded.
- `tests/` and `validation/` — mathematical and network-accounting checks included in this release.
- `docs/RESULTS_AND_LIMITS.md` — evidence map and interpretation limits.

## Scientific interpretation

BART–SDFC constructs **local finite-step predictive connectedness** under a frozen state-conditional response operator. It is not structurally identified causality or a globally exact nonlinear generalized impulse response. The five BART response equations are estimated separately, and the residual covariance is post-estimated; uncertainty is therefore modular rather than a fully joint five-response BART–covariance posterior. The archived known-truth network-recovery pilot did not establish superiority to Ridge on the prespecified network errors.

## Citation

If you use this software, cite the article above and the metadata in `CITATION.cff`.

## License and third-party software

The source code in this repository is licensed under the MIT License; see `LICENSE`. This license does **not** relicense third-party Python packages, the journal article, or any third-party datasets. Dependencies remain subject to their own licenses. No empirical dataset is distributed here.
