# Draw-level array input to the RC2 network engine

Use `numpy.savez_compressed` to create an NPZ file with these **exact** array keys and shape semantics:

- `lag1`: float shape `(chains, retained_draws, n_selected_states, 5, 5)`; first-lag **RAW-SCALE** secants (five receiving commodity outputs × five first-lag commodity inputs), **not posterior-mean coefficients**.
- `lag2`: same shape, required **only** for `--mode two_lag`; second-lag raw-scale secants computed from the *same matched* posterior response-equation draw and state.
- `Sigma`: float shape `(5,5)`, `(chains,draws,5,5)` or `(chains,draws,n_selected_states,5,5)`. Must be symmetric positive definite. Document which of these covariance protocols you provide. A draw-index matched residual covariance is a modular estimate, **not** full joint five-response inference.
- `state_indices`: optional int shape `(n_selected_states,)`, such as `[45,90,180,240]`. Index by the exact **training design** state sequence used in the original audit; do not silently substitute holdout states.

The engine computes all 36 standard selected-state functionals per draw: TCI, five FROM, five TO, five NET, and 20 directed offdiagonal edge shares. Its `.npz` output stores shape `(chains, draws, states, 36)` and labels. Its `.json` stores per-state summary and (when enough long-chain samples and ArviZ are available) rank-Rhat/ESS. It never labels the 429-date path as converged from four states alone.

To form secants from **posterior predictions** in original return units, use `finite_step_secants(plus,minus, raw_training_sd,step)`. The `plus` and `minus` arrays have last dimensions `(response=5,input=5)`. The standardized coordinate perturbed is `+/-h`, which is `+/-h*raw_training_sd[input]` on the raw scale; divide output differences by `2*h*raw_training_sd[input]`. The five lag-two coordinates must each be evaluated separately. Do not use derivatives from discrete tree leaf functions.

**No raw posterior NetCDF/forest files are supplied in RC2.** The toy example is for testing software only; it contains made-up small matrices and has no scientific interpretation.
