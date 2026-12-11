# Python API reference

<p align="center">

[Overview](../README.md) &nbsp;·&nbsp;
[Theory](theory.md) &nbsp;·&nbsp;
[Usage](usage.md) &nbsp;·&nbsp;
[**Python API**](api-python.md) &nbsp;·&nbsp;
[Rust API](api-rust.md)

</p>

Function-by-function reference for the `pikspy` package. For the algorithm this
implements, see [`docs/theory.md`](theory.md); for how it's invoked from
scripts/notebooks, see [`docs/usage.md`](usage.md).

Quick import (re-exported at the package root, see `src/pikspy/__init__.py`):

```python
from pikspy import (
    rbf_kernel,
    active_learning_simple,
    train_standard_krr_2d,
    train_pi_krr_2d,
    greedy_piks,
)
```

## `pikspy.kernel` — kernel functions

**Plain 1D RBF**

- `rbf_kernel(X, Y, ell=0.2)` — scalar Gaussian kernel $k(x,y)=\exp(-\|x-y\|^2/2\ell^2)$ for a single pair (or collapses arrays to one scalar — see `rbf_kernel_matrix` for the vectorised version).
- `rbf_d1(X, Y, ell)` / `rbf_d2(X, Y, ell)` — first derivative w.r.t. the first/second argument (`rbf_d2(X,Y,ell) == rbf_d1(Y,X,ell)`).
- `rbf_d12(X, Y, ell)` — mixed second derivative $\partial_x\partial_y k$, i.e. the physics/physics term for $\mathcal D = d/dx$.
- `rbf_kernel_matrix(X, Y, ell)`, `rbf_d1_matrix`, `rbf_d2_matrix`, `rbf_d12_matrix` — vectorised Gram-matrix versions of the above (shape `(len(X), len(Y))`), used by `pikspy.greedy`'s pool-wide kernel evaluation and by `gridsearch_convergence.py`.

**1D torus Matérn** (period `L`, half-integer `nu` only — see [`docs/theory.md` §6](theory.md#5-convergence-analysis)):

- `matern_torus_kernel_matrix(nu, X, Y, ell, L=2.0)` — value/value Gram matrix.
- `matern_torus_d2_matrix(nu, X, Z, ell, L=2.0)` — value/physics cross term, $D=d^2/dz^2$ on the second argument only.
- `matern_torus_d22_matrix(nu, Z1, Z2, ell, L=2.0)` — physics/physics term, $D$ on both arguments.
- (private) `_matern_torus_lambdified(nu)` — symbolically derives and caches (per `nu`) the three closed forms above via `sympy`, evaluated on the chordal distance.

**2D torus Matérn** (period `L` in each coordinate, partial or full Laplacian):

- `matern_torus2d_kernel_matrix(nu, P, Q, ell, L=2.0)` — value/value Gram matrix.
- `matern_torus2d_d2_matrix(nu, axis, P, Q, ell, L=2.0)` — value/physics cross term, single-axis Laplacian component on the second point (`axis=0` for $\partial_{x'}^2$, `1` for $\partial_{y'}^2$; sum both calls for the full Laplacian).
- `matern_torus2d_d22_matrix(nu, axis1, axis2, P, Q, ell, L=2.0)` — physics/physics term, one same/cross-axis component on both points (sum all four `(axis1,axis2)` combinations for the full Laplacian).
- (private) `_matern_torus2d_symbolic(nu)`, `_matern_torus2d_diag_consts(nu, ell, L)`, `_eval_torus2d_block(...)` — symbolic derivation/caching and the coincident-point (`p=q`) limit substitution needed because the raw 2D torus derivative expressions are singular there.

## `pikspy.synthetic` — ground-truth target functions

- `f(x)` — $\sin(2\pi x)$, default target for the simple-KRR notebooks.
- `u_star(x)` — same function, named for the physics-informed notebooks' $u^*$.
- `u_star_prime(x)` — $2\pi\cos(2\pi x)$, its derivative (the $\mathcal D=d/dx$ physics target).

## `pikspy.solver` — linear-system solving

- `solve_inversion_problem(M, b, jitter=1e-12, max_attempts=5)` — solves $Mx=b$ via Cholesky, retrying with increasing diagonal jitter on `LinAlgError`, falling back to a least-squares solve (`np.linalg.lstsq`) if all Cholesky attempts fail. Used everywhere a regularized Gram system needs inverting outside of `pikspy.greedy`'s own incremental update.

## `pikspy.uncertainty` — posterior uncertainty estimators

All four follow the push-through/RKHS-bound form described in
[`docs/theory.md` §2](theory.md#2-pointwise-uncertainty-certificates); "1" and "3" name
two different bound derivations from the paper, not a quality ranking.

- `uncertainty_estimate_1_simple(alpha, inverse_L_lambda, k_xX, lambda_reg)` — $\sigma_1(x)=\lambda\,|\langle\hat u,\, \tilde L^{-1} K_x\rangle|$, value-only KRR.
- `uncertainty_estimate_3_simple(norm_u_star, k_xx, k_xX, L_lambda_inv, n)` — $\sigma_3(x)=\sqrt\lambda\,\|u^*\|\,\|T^{-1/2}K_x\|_{\mathcal H}$, value-only KRR; this is the one used by `pikspy.selection`'s active-learning loop and both 2D training helpers.
- `uncertainty_estimate_1_physics_informed(alphabeta, inverse_L_lambda, k_xX, k_xDZ, lambda_reg, gamma)` — physics-informed analogue of `_1`, over the combined `[value; physics]` coefficient vector.
- `uncertainty_estimate_3_physics_informed(norm_u_star, k_xx, k_xX, k_xDZ, L_lambda_inv, n, m, gamma)` — physics-informed analogue of `_3`.

## `pikspy.model` — 1D training helpers (notebook workflows)

- `kernel_blocks_krr(x, X, ell)` — returns `(k_XX, k_xX, k_xx)` for value-only KRR.
- `kernel_blocks_pi(x, X, Z, ell)` — returns `(k_XX, k_XDZ, k_DZDZ, k_xX, k_xDZ, k_xx)` for physics-informed KRR (value points `X`, physics points `Z`).
- `perform_krr(x, y, X, Y, lamb, ell)` — fits value-only KRR for one `(lambda, ell)`; returns a dict with `alpha`, `y_pred`, `rmse`, `rkhs_norm`, `inverse_L_lambda`, and the kernel blocks.
- `perform_pi(x, y, X, Y, Z, W, lamb, gamma, ell)` — fits physics-informed KRR (`Y` = values at `X`, `W` = physics observations at `Z`) for one `(lambda, gamma, ell)`; returns the analogous dict plus `alpha`/`beta` split and `gamma`.
- `get_best_krr_fit(x, y, X, Y, lambdas, ells, norm_u_star=None)` — grid-searches `perform_krr` over `lambdas × ells`, keeps the lowest-RMSE fit, and attaches `sigma1`/`sigma3` (computed only for the winner).
- `get_best_pi_fit(x, y, X, Y, Z, W, lambdas, gammas, ells, norm_u_star=None)` — same, over `perform_pi` and `lambdas × gammas × ells`.

## `pikspy.selection` — uncertainty-driven point selection

- `global_top_b(x_eval, sigma, X_existing, b=1, min_distance=1e-6)` — picks the top-`b` highest-uncertainty points in `x_eval`, excluding any within `min_distance` of an existing point. Returns `(selected_x, indices)`.
- `interval_maxima_top_b(x_eval, sigma, X_existing, b=1)` — splits the domain into intervals by the sorted existing points, takes the uncertainty maximum in each interval, then keeps the top-`b` among those maxima (encourages spread rather than clustering). Falls back to `global_top_b` if `X_existing` is empty.
- `active_learning_simple(X_init, y_init, x_eval, f_true, ell=0.2, lamb=1e-3, b=1, n_steps=5, strategy='global')` — runs a simple active-learning loop: refit value-only KRR, compute `sigma3`, select `b` new points (via `strategy`), evaluate `f_true` there, append, repeat `n_steps` times. Returns a `history` dict with per-step `X`, `Y`, `y_pred`, `rmse`, `sigma`, `max_sigma`, `selected_points`. This is the *non-greedy* baseline active-learning loop the tutorial notebooks use before `pikspy.greedy` is introduced.

## `pikspy.twod` — 2D helpers

**Targets**

- `harmonic_solution(points)` — $\sinh(\pi x)\sin(\pi y)$.
- `sin_product_solution(points)` — $\sin(\pi x)\sin(\pi y)$.
- `laplacian_sin_product(points)` — $\Delta[\sin(\pi x)\sin(\pi y)] = -2\pi^2\sin(\pi x)\sin(\pi y)$.
- `boundary_condition` — alias for `harmonic_solution`.

**Grid/sampling**

- `make_evaluation_grid(n_side=80, domain=(-1,1))` — returns `(x, y, xx, yy, grid)`, a regular 2D evaluation grid.
- `sample_square_boundary(n_points, domain=(-1,1))` — approximately uniform points along the square boundary.
- `sample_square_boundary_values(n_points, domain=(-1,1), target_fn=None)` — boundary points, optionally paired with `target_fn` values.
- `sample_square_interior(n_points, domain=(-1,1), seed=None)` — uniform random interior points.
- `sample_square_interior_values(n_points, domain=(-1,1), seed=None, target_fn=None, target_lap_fn=None)` — interior points, optionally paired with function and/or Laplacian values.

**Kernels**

- `pairwise_rbf(X, Y, ell)` — exact 2D Gaussian Gram matrix.
- `pairwise_operator_kernel(X, Y, ell, dim=2)` — value/$D{=}-\Delta$ cross kernel, $((\text{dim}/\ell^2) - \|x-y\|^2/\ell^4)\,k(x,y)$.
- `pairwise_operator_operator_kernel(X, Y, ell, dim=2)` — $D{=}-\Delta$/$D{=}-\Delta$ kernel, closed form for $\Delta_x\Delta_y K$ on the isotropic Gaussian.

**Training + uncertainty**

- `train_standard_krr_2d(X_train, y_train, grid_points, ell, lambdas, target_fn=harmonic_solution)` — value-only KRR over a `lambdas` grid; returns `(models, kernel_blocks)`, each model dict including `sigma` (via `uncertainty_estimate_3_simple`).
- `train_pi_krr_2d(X_value, y_value, X_lap, y_lap, grid_points, ell, lambdas, gammas, target_fn=harmonic_solution)` — physics-informed 2D KRR over a `lambdas × gammas` grid; supports Laplacian-only (`X_value` empty) or hybrid boundary-value + interior-Laplacian setups. Returns `(models, kernel_blocks)`, each model including `sigma` (via `uncertainty_estimate_3_physics_informed`).

## `pikspy.vis` — plotting helpers

- `add_target_and_data(fig, ax, x, y, X, Y, Z, ZY, W, ...)` — draws the target curve, value observations, and derivative observations (as small double-arrows indicating slope) onto an existing axes.
- `plot_model(x, y, X, Y, Z, ZY, W, model, filename=None, ...)` — full single-model comparison plot: target + data + prediction ± `sigma3` band.
- `vis_comparison_krr_pi(x, y, X, Y, Z, ZY, W, krr_model, pi_model, filename=None, ...)` — side-by-side KRR vs. PI-KRR comparison plot plus a `pandas` summary table of lambda/gamma/ell/RKHS-norm/max-sigma for both models.

## `pikspy.greedy` — efficient two-phase greedy PIKS

See [`docs/theory.md` §3](theory.md#3-two-phase-greedy-piks)
for the algorithm this implements.

**Core lemmas**

- `bordered_inverse_update(G_prev, k_col, c, lam)` — appends one point to a Gram inverse via the Schur-complement rank-1 update. Returns `(G_new, w, s)`; `s = lam + sigma2_{t-1}(x_t)` is a useful byproduct. `O(t^2)`.
- `variance_downdate(sigma2, K_cross_prev, k_new_col, w, s)` — updates the *entire pool's* variance array after one point is appended, reusing `w, s` from the bordered update. Returns `(sigma2_new, g)`. `O(|X| t)`.
- `quadratic_form_sigma2(kernel_diag, K_cross, G)` — brute-force $\sigma_t^2(a)=k(a,a)-k_a^\top G k_a$ for the whole pool, `O(|X| t^2)`. Used as a ground-truth check for the two incremental updates above, and (in `gridsearch_convergence.py`) to compute the value-pool variance array from a physics-phase state — the $\sigma_{\mathcal D}$/$\sigma_V$ bridge, see [`docs/theory.md` §4](theory.md#2-pointwise-uncertainty-certificates).

**Kernel-pool wiring**

- `make_pool_kernel(pool, gram_fn, diag_value, **gram_kwargs)` — builds `(kernel_diag, kernel_col_fn)` for a homogeneous pool from a vectorised Gram function (e.g. `rbf_kernel_matrix`, `pairwise_rbf`); `kernel_col_fn(pool, idx)` returns the `O(|X|)` column `greedy_piks` needs per step.
- `make_cross_block(pool, other_selected, gram_fn, **gram_kwargs)` — builds the `(|X|, t0)` cross-Gram block between a pool and points already selected under a *different* kernel (e.g. Phase I's frozen physics points against the Phase II value pool) — used to build `cross_init` for warm-starting Phase II.

**The engine**

- `GreedyResult` (dataclass) — everything a caller needs after a run: `selected_idx`, `selected_points`, `G` (final Gram inverse), `K_cross`, `sigma2_final`, `bar_sigma2_trace` (the accepted-point uncertainty at each step), `sigma2_trace` (optional full pool snapshots), `step_times`, `stopped_reason` (`"threshold"`/`"max_steps"`/`"budget_exhausted"`), plus a `n_selected` property.
- `greedy_piks(pool, kernel_diag, kernel_col_fn, lam, eta=0.0, norm_u_star=1.0, max_steps=None, G_init=None, cross_init=None, sigma2_init=None, cost=None, tau=0.0, cost_budget=None, acquisition_fn=None, exclude_selected=True, record_sigma2_trace=True)` — the single routine underlying Phase I, Phase II, and the simultaneous baseline (see [`docs/theory.md` §3.2](theory.md#4-efficient-implementation-two-update-lemmas)):
  - **Phase I**: `pool`=physics candidates, physics kernel, `G_init=None`.
  - **Phase II**: `pool`=value candidates, value kernel, `G_init`/`cross_init` from Phase I's frozen state (`make_cross_block`); pass `sigma2_init` too when reusing the same warm start across several calls (e.g. one per log-spaced fork checkpoint) to skip recomputing `cross_init @ G_init`.
  - **Simultaneous baseline**: one call, one mixed pool, a `kernel_col_fn`/`kernel_diag` that dispatch on which side of the pool an index falls.
  - `eta`/`norm_u_star` control the early-stopping threshold $\bar\sigma_t \le \eta/(\|u^*\|\sqrt\lambda)$ (disabled when `eta=0`, the default in every current caller — sweeps run to `max_steps` instead).
  - `cost`/`tau`/`cost_budget`/`acquisition_fn` switch the selection criterion from plain uncertainty maximization to a cost-penalized or cost-budgeted one (used by `greedy_piks_cost.ipynb`, not by the gridsearch scripts).
  - Returns a `GreedyResult`.
