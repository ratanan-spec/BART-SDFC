# Release status — BART–SDFC Source Code v1.0.0

**Prepared:** 2 December 2026  
**Status:** Code-only v1.0.0 uploaded to the author's public GitHub repository.  
**Repository:** https://github.com/ratanan-spec/BART-SDFC

## Scope and authorization

The author supplied the public GitHub repository as the target for this code-only release. The release is limited to original source code, mathematical tests, synthetic software-test fixtures, and documentation under the MIT License. It excludes empirical data, personal information, posterior draws, fitted trees, NetCDF files, checkpoints, manuscripts, reviewer correspondence, private notebooks, private experiment logs, and other private research files.

The MIT License applies only to the author's original source code in this package. It does not grant rights to third-party software, the journal article, or third-party datasets.

## Validation

- Original release-candidate manifest: all 23 recorded file sizes and SHA-256 hashes matched before packaging changes.
- Original `reproducibility_code/bart_sdfc_rerun.py` retained byte-for-byte; SHA-256: `97a6ec9f748d5ed7b50f372265843148d65aa9fbcd64f37b087b45bba09638f6`.
- Automated tests: **9 passed, 1 skipped**. The empirical archive test is skipped because its input data and reference outputs are intentionally excluded.
- Python compilation check across all Python files: passed.
- Release-manifest hash verification: passed (27 files).
- Citation metadata YAML parse: passed.
- Synthetic toy example generation and first-lag/two-lag network-engine smoke tests: passed.
- ZIP integrity check: passed.

## Known limitations

1. The full four-chain PyMC-BART MCMC refit was not executed during this package preparation.
2. Exact fitted posterior trees and NetCDF files are not included; therefore this is not an exact end-to-end empirical replication archive.
3. `tests/test_original_archived_results.py` is skipped unless the author separately supplies the excluded empirical data and reference outputs.
4. The full pinned PyMC-BART environment is specified in `requirements-pinned.txt`; package-preparation tests ran in the environment documented in `TEST_REPORT.md`, not in a fresh installation of every pinned dependency.
5. Toy posterior matrices are software test fixtures only and must not be described as empirical or fitted BART results.

## Publication metadata

Bunnag, T. (2026). *BART–SDFC: A Finite-Step Framework for State-Conditional Connectedness in Agricultural Commodity Markets*. **Mathematics, 14**(23), Article 4428. https://doi.org/10.3390/math14234428

## Release note

The repository contains the source-code package and its reproducibility documentation. The code-only release does not include the empirical data or fitted posterior objects needed for an exact end-to-end rerun. The GitHub repository upload is separate from creating a GitHub Release/tag; a version tag should be created only after the public file listing and commit have been checked.
