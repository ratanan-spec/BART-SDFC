# Release status — BART–SDFC Source Code v1.0.1

**Prepared:** 2 December 2026  
**Status:** Code-only v1.0.1 metadata correction published to the author's public GitHub repository.  
**Repository:** https://github.com/ratanan-spec/BART-SDFC

## Scope and authorization

The author supplied the public GitHub repository as the target for this code-only release. The release is limited to original source code, mathematical tests, synthetic software-test fixtures, and documentation under the MIT License. It excludes empirical data, personal information, posterior draws, fitted trees, NetCDF files, checkpoints, manuscripts, reviewer correspondence, private notebooks, private experiment logs, and other private research files.

The MIT License applies only to the author's original source code in this package. It does not grant rights to third-party software, any journal article, or third-party datasets.

## Validation

- Original release-candidate manifest: all 23 recorded file sizes and SHA-256 hashes matched before packaging changes.
- Original `reproducibility_code/bart_sdfc_rerun.py` retained byte-for-byte; SHA-256: `97a6ec9f748d5ed7b50f372265843148d65aa9fbcd64f37b087b45bba09638f6`.
- Automated tests recorded for the package: **9 passed, 1 skipped**. The empirical archive test is skipped because its input data and reference outputs are intentionally excluded.
- Python compilation check across all Python files: passed.
- Release-manifest hash verification: passed for the original release candidate; metadata hashes are refreshed in this correction.
- Synthetic toy example generation and first-lag/two-lag network-engine smoke tests: passed.
- ZIP integrity check: passed.

## Associated manuscript metadata

This code release is associated with Mathematics submission ID `mathematics-4687968`. This repository does **not** assert acceptance or publication, and it does **not** assign a DOI, volume, issue, article number, or publication date. These fields must be added only after verification against the publisher's official article record and a resolving DOI.

## Release note

The repository contains the source-code package and its reproducibility documentation. The code-only release does not include the empirical data or fitted posterior objects needed for an exact end-to-end rerun. The GitHub repository upload is separate from creating a GitHub Release/tag.
