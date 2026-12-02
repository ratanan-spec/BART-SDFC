# Test and validation report — BART–SDFC Code v1.0.0

## Automated tests

Final result: **9 passed, 1 skipped**. The skipped test is `tests/test_original_archived_results.py`; it is skipped by design because the empirical input data and archived result files are intentionally excluded from this code-only distribution. The skip is not a pass of the empirical replication.

Command:

```bash
python -m pytest -q -rs -p no:cacheprovider tests
```

## Environment used for package-preparation tests

- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- pandas 2.2.3
- pytest 9.0.2
- PyYAML (used to parse-check `CITATION.cff`)

The full original BART environment is separately pinned in `requirements-pinned.txt` (Python 3.12.14 was recorded for the archived rerun). The full pinned PyMC-BART MCMC environment was not reconstructed in this packaging session.

## Additional checks

- Original release-candidate manifest: all 23 recorded file sizes and SHA-256 hashes matched before release metadata changes.
- Original `reproducibility_code/bart_sdfc_rerun.py`: retained byte-for-byte; SHA-256 `97a6ec9f748d5ed7b50f372265843148d65aa9fbcd64f37b087b45bba09638f6`.
- Python compilation of all package `.py` files: passed.
- Release manifest verification: passed (27 files).
- `CITATION.cff` YAML parse and DOI/license metadata checks: passed.
- Synthetic toy input generation: passed.
- `minor_revision_network.py` first-lag smoke test: passed; NPZ and JSON outputs generated.
- `minor_revision_network.py` two-lag smoke test: passed; NPZ and JSON outputs generated.
- CLI help for `minor_revision_network.py`, `run_refit_safely.py`, and `prepare_inputs.py`: passed.

## Interpretation

These checks establish that the included Python files compile, the included mathematical/unit tests pass, the release manifest hashes match, and the draw-level network engine completes on synthetic test matrices. They do **not** establish a fresh empirical MCMC reproduction, exact reproduction of the article's posterior trees, or superiority of BART–SDFC to all competing network estimators.
