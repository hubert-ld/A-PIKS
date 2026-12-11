#!/usr/bin/env python3
"""Grid-search convergence study across (ell, lambda) for all 4 greedy-PIKS
notebook cases: 1D, 1D_torus, 2D, 2D_torus.

For each (case, ell, lambda) combination this script tracks two things,
mirroring the "forking view" sections in the notebooks (see
notebooks/greedy_piks_*.ipynb):

  - bar_sigma_D: physics-phase uncertainty decay (a free byproduct of point
    selection, independent of any target).
  - ||u_hat - u*||_inf: the *true* error against the real target, evaluated
    on the grid, for a handful of representative physics budgets ("forks").

Both trajectories are evaluated at a sparse set of log-spaced checkpoints,
not every single step: the true error needs an explicit fit at every
checkpoint (unlike sigma, which is free), and -- important for picking
T_PHYSICS_MAX / T_FORK_TOTAL sensibly -- `greedy_piks`'s bordered-inverse
update maintains a dense (t, t) system, so a single call of budget t costs
O(t^3), independent of grid/pool size. This script therefore does ONE
independent `greedy_piks(..., max_steps=checkpoint)` call per checkpoint
(never a chain of single-step warm starts, which would add an extra
O(pool_size * t^2) reallocation cost on top -- see the equivalent notebook
sections' comments for the timing story that motivated this).

Outputs, per (case, ell, lambda), under `<output-dir>/<case>/ell_..._lam_.../`:
  - `convergence.csv`: one row per (series, step) -- physics-only-prefix and
    each fork -- with sigma and true error. Log-spaced checkpoints only
    (N_CKPT per series), NOT the dense trajectory: enough for a log-log
    linear regression, not gigabytes of data.

No plotting is done here -- run `scripts/plot_from_csv.py <output-dir>`
afterward to generate convergence.png / phase1_sigma_D.png /
saturation_and_decay.png from the CSVs. That script is the single home for
all plotting code (Python-sweep-produced or Rust-produced CSVs alike, see
its own module docstring), so a colormap/styling change only ever needs
making in one place.

A single `gridsearch.log` at the output root traces every configuration
attempted, with wall-clock time and status (ok/failed) -- logged by the main
process only, in COMPLETION order (not submission order) when --n-jobs > 1.

Two independent levels of parallelism, for two different situations:

- `--n-jobs`: across the (case, ell, lambda) GRID -- each config is an
  independent `run_one_config` call, dispatched to a `ProcessPoolExecutor`.
  Useful when there are many configs to get through. Does nothing for a
  single huge config (a 1-item grid): all `--n-jobs` workers but one sit idle.
- `--fork-jobs`: WITHIN one config, across its forks -- once a fork's
  physics-phase snapshot (G, cross-Gram, physics targets) is frozen, its
  Phase-II value-phase run is independent of every other fork's, so forks are
  dispatched to their own `ProcessPoolExecutor` too. This is the one that
  matters for a single config pushed to a huge pool/budget: with the default
  small `n_forks`, the forks collectively cost roughly n_forks times a single
  full run (each fork's remaining budget t_fork_total - m is close to
  t_fork_total whenever m << t_fork_total), so parallelizing them is the
  highest-leverage speedup available for one config specifically.

Neither level touches `pikspy.greedy.greedy_piks` itself: its bordered-inverse
update is an inherently sequential recursion (step t+1 needs the point chosen
at step t), so there is nothing to parallelize *inside* one `greedy_piks`
call beyond BLAS's own internal threading of the O(|X| t) matvec in
`variance_downdate` -- which numpy/BLAS already does on its own, for free,
without any of this script's involvement. Both `--n-jobs` and `--fork-jobs`
pin each worker's BLAS calls to a single thread while running (via
`threadpoolctl`, same trick as `greedy_piks_efficiency.ipynb`) specifically
so that this automatic BLAS threading does not oversubscribe the machine on
top of the explicit process-level parallelism -- see `run_one_config` and
`_run_one_fork`.

The two levels can combine (N grid workers, each running F forks in
parallel = up to N*F processes at once) but usually shouldn't: pick whichever
matches the actual bottleneck (many configs -> --n-jobs; one huge config ->
--fork-jobs), not both, to avoid oversubscribing a shared machine.

Usage
-----
    python scripts/gridsearch_convergence.py                       # full 5x5 grid, all 4 cases, BIG sizes, sequential
    python scripts/gridsearch_convergence.py --size SMALL           # tiny smoke test (run this first)
    python scripts/gridsearch_convergence.py --size MEDIUM          # in-between sizes, still laptop-friendly
    python scripts/gridsearch_convergence.py --cases 1D 2D_torus    # subset of cases
    python scripts/gridsearch_convergence.py --n-jobs -1            # many configs: one worker process per config, all cores
    python scripts/gridsearch_convergence.py --n-jobs 8             # many configs: 8 configs in flight at once
    python scripts/gridsearch_convergence.py --cases 2D --ell-values 1.0 --lam-values 1e-3 --fork-jobs -1
        # ONE huge config: all its forks in flight at once, all cores
    python scripts/gridsearch_convergence.py --n-ckpt 20 --output-dir outputs/gridsearch_v2
    python scripts/gridsearch_convergence.py --t-values-max 500
        # every fork runs 500 of its OWN value steps instead of sharing a
        # global stopping point -- see physics_prefix_and_forks's docstring

--size BIG (the default) is not meant to be run on a laptop -- see the module
docstring's O(t^3)-per-checkpoint note above. Use --size SMALL to verify the
pipeline works, --size MEDIUM for a laptop-scale run, and --size BIG (with
--n-jobs and/or --fork-jobs) on a compute server. Both default to 1
(sequential, matching the pre-multiprocessing behaviour) rather than
defaulting to all cores, because each in-flight config/fork holds its own
O(pool_size * T) intermediate arrays -- running too many at once on a shared
machine can exhaust RAM before it exhausts CPU.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import threadpoolctl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
assert (PROJECT_ROOT / "pyproject.toml").exists(), PROJECT_ROOT

from pikspy.greedy import greedy_piks, make_pool_kernel, quadratic_form_sigma2
from pikspy.kernel import (
    rbf_kernel_matrix, rbf_d12_matrix, rbf_d2_matrix,
    matern_torus_kernel_matrix, matern_torus_d2_matrix, matern_torus_d22_matrix,
    matern_torus2d_kernel_matrix, matern_torus2d_d2_matrix, matern_torus2d_d22_matrix,
)
from pikspy.synthetic import u_star as _u_star_1d, u_star_prime as _u_star_prime_1d
from pikspy.twod import (
    make_evaluation_grid, pairwise_rbf, pairwise_operator_kernel, pairwise_operator_operator_kernel,
    sin_product_solution, harmonic_solution, laplacian_sin_product,
)

CASES = ["1D", "1D_torus", "2D", "2D_torus"]

# Per-case (ell, lambda) grid defaults and problem sizes. These are deliberately
# modest -- meant to be scaled up (larger pools / T_PHYSICS_MAX / T_FORK_TOTAL)
# on a compute server via the CLI flags below, not run at full scale here.
# ell ranges are centred on each notebook's own default lengthscale; lambda
# range is shared and log-spaced around the notebooks' common default 1e-3.
DEFAULT_ELL_VALUES = {
    "1D": [0.10, 0.30, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
    "1D_torus": [1,2,4,6],
    "2D": [0.10, 0.30, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
    "2D_torus": [1,2,4,6],
}
DEFAULT_LAM_VALUES = [1e-4, 1e-3, 1e-2, 1e-1]

# Problem sizes per case: pool/grid size, physics budget, fork total budget.
# T_FORK_TOTAL is capped well short of "as large as the notebooks go" for
# every case with n_side/pool > ~1000, precisely because of the O(t^3) cost
# noted above (this bit us directly in greedy_piks_2D.ipynb's equivalent
# section: T_FORK_TOTAL=5000 there costs ~30 minutes for 15 forks).
BIG_SIZES = {
    "1D": dict(n_pool=10_000, t_physics_max=3_000, t_fork_total=3_000),
    "1D_torus": dict(n_pool=10_000, t_physics_max=3_000, t_fork_total=3_000),
    "2D": dict(n_side=100, t_physics_max=10_000, t_fork_total=10_000),
    "2D_torus": dict(n_side=100, t_physics_max=10_000, t_fork_total=10_000),
}

MEDIUM_SIZES = {
    "1D": dict(n_pool=5_000, t_physics_max=1_000, t_fork_total=1_000),
    "1D_torus": dict(n_pool=10_000, t_physics_max=1_000, t_fork_total=1_000),
    "2D": dict(n_side=50, t_physics_max=2_000, t_fork_total=2_000),
    "2D_torus": dict(n_side=50, t_physics_max=2_000, t_fork_total=2_000),
}

SMALL_SIZES = {
    "1D": dict(n_pool=60, t_physics_max=8, t_fork_total=15),
    "1D_torus": dict(n_pool=80, t_physics_max=8, t_fork_total=15),
    "2D": dict(n_side=12, t_physics_max=8, t_fork_total=15),
    "2D_torus": dict(n_side=10, t_physics_max=8, t_fork_total=15),
}

# --size {SMALL,MEDIUM,BIG} selects one of these. SMALL doubles as the smoke
# test (tiny pools/budgets, also shrinks the ell/lambda grid -- see main()).
SIZE_PRESETS = {"SMALL": SMALL_SIZES, "MEDIUM": MEDIUM_SIZES, "BIG": BIG_SIZES}

NU_TORUS = 3.5          # Matern regularity for both torus cases (nu > 2 required)
L_TORUS = 2.0            # torus period, matches domain=(-1,1)
PHYSICS_DIAG_CONST = 16.0  # 2D_torus convention; 1D_torus derives its own from omega
ALPHA_2D = 0.3            # weight of the harmonic (physics-invisible) component in 2D's u*


# ============================================================
# Log-spaced checkpoints
# ============================================================

def log_checkpoints(t_max: int, n: int) -> np.ndarray:
    """n log-spaced integer checkpoints in [1, t_max] (deduplicated)."""
    if t_max < 1:
        return np.array([], dtype=int)
    n = min(n, t_max)
    cks = np.unique(np.round(np.logspace(0, np.log10(t_max), n)).astype(int))
    return cks[cks >= 1]


def pick_fork_ms(phys_ckpts: np.ndarray, n_forks: int) -> list[int]:
    """A small representative subset of the physics checkpoints (plus m=0)
    to use as "different trajectories" for the true-error forks -- kept
    small on purpose (data-volume constraint), not the full m_values list
    the notebooks use."""
    if len(phys_ckpts) == 0:
        return [0]
    idx = np.unique(np.round(np.linspace(0, len(phys_ckpts) - 1, n_forks - 1)).astype(int))
    return [0] + [int(phys_ckpts[i]) for i in idx]


# ============================================================
# Case setups: each returns everything needed to run the sweep for one
# (case, ell, lam) -- pool, kernel functions, target functions, eval grid.
# ============================================================

def setup_1D(ell: float, lam: float, n_pool: int):
    omega = 1.0
    domain = (-1.0, 1.0)
    value_gram = lambda A, B: rbf_kernel_matrix(A, B, ell)
    physics_gram = lambda A, B: omega * rbf_d12_matrix(A, B, ell)
    cross_gram = lambda A, B: np.sqrt(omega) * rbf_d2_matrix(A, B, ell)
    physics_diag = omega / ell**2
    value_diag = 1.0
    pool = np.linspace(*domain, n_pool)
    return dict(z_pool=pool, x_pool=pool, eval_grid=pool,
                physics_gram=physics_gram, cross_gram=cross_gram, value_gram=value_gram,
                physics_diag=physics_diag, value_diag=value_diag, omega=omega, lam=lam,
                target_val=_u_star_1d, target_phys=_u_star_prime_1d)


def setup_1D_torus(ell: float, lam: float, n_pool: int):
    domain = (-1.0, 1.0)
    target_val = lambda x: np.sin(2 * np.pi * x)
    target_phys = lambda x: -4 * np.pi**2 * np.sin(2 * np.pi * x)
    raw_diag = matern_torus_d22_matrix(NU_TORUS, np.array([0.0]), np.array([0.0]), ell, L_TORUS)[0, 0]
    omega = 16.0 / raw_diag
    value_gram = lambda A, B: matern_torus_kernel_matrix(NU_TORUS, A, B, ell, L_TORUS)
    physics_gram = lambda A, B: omega * matern_torus_d22_matrix(NU_TORUS, A, B, ell, L_TORUS)
    cross_gram = lambda A, B: np.sqrt(omega) * matern_torus_d2_matrix(NU_TORUS, A, B, ell, L_TORUS)
    physics_diag = omega * raw_diag  # = 16.0 by construction
    value_diag = 1.0
    pool = np.linspace(*domain, n_pool, endpoint=False)
    return dict(z_pool=pool, x_pool=pool, eval_grid=pool,
                physics_gram=physics_gram, cross_gram=cross_gram, value_gram=value_gram,
                physics_diag=physics_diag, value_diag=value_diag, omega=omega, lam=lam,
                target_val=target_val, target_phys=target_phys)


def setup_2D(ell: float, lam: float, n_side: int):
    omega = 1.0
    dim = 2
    domain = (-1.0, 1.0)
    value_gram = lambda A, B: pairwise_rbf(A, B, ell)
    physics_gram = lambda A, B: omega * pairwise_operator_operator_kernel(A, B, ell, dim=dim)
    cross_gram = lambda A, B: np.sqrt(omega) * pairwise_operator_kernel(A, B, ell, dim=dim)
    physics_diag = omega * dim * (dim + 2) / ell**4
    value_diag = 1.0
    target_val = lambda p: sin_product_solution(p) + ALPHA_2D * harmonic_solution(p)
    target_phys = lambda p: -laplacian_sin_product(p)
    _, _, _, _, grid = make_evaluation_grid(n_side=n_side, domain=domain)
    return dict(z_pool=grid, x_pool=grid, eval_grid=grid,
                physics_gram=physics_gram, cross_gram=cross_gram, value_gram=value_gram,
                physics_diag=physics_diag, value_diag=value_diag, omega=omega, lam=lam,
                target_val=target_val, target_phys=target_phys)


def setup_2D_torus(ell: float, lam: float, n_side: int, operator: str = "full"):
    domain = (-1.0, 1.0)
    xs = np.linspace(*domain, n_side, endpoint=False)
    xx, yy = np.meshgrid(xs, xs)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    def u_star_torus(P):
        x, y = P[:, 0], P[:, 1]
        return np.cos(np.pi * x) + 0.5 * np.sin(np.pi * y) + 0.3 * np.cos(np.pi * x) * np.sin(np.pi * y)

    def dxx_u_star_torus(P):
        x, y = P[:, 0], P[:, 1]
        return -np.pi**2 * np.cos(np.pi * x) - 0.3 * np.pi**2 * np.cos(np.pi * x) * np.sin(np.pi * y)

    def full_laplacian_u_star_torus(P):
        x, y = P[:, 0], P[:, 1]
        dyy = -0.5 * np.pi**2 * np.sin(np.pi * y) - 0.3 * np.pi**2 * np.cos(np.pi * x) * np.sin(np.pi * y)
        return dxx_u_star_torus(P) + dyy

    value_gram = lambda A, B: matern_torus2d_kernel_matrix(NU_TORUS, A, B, ell, L_TORUS)
    if operator == "partial":
        physics_gram_raw = lambda A, B: matern_torus2d_d22_matrix(NU_TORUS, 0, 0, A, B, ell, L_TORUS)
        cross_gram_raw = lambda A, B: matern_torus2d_d2_matrix(NU_TORUS, 0, A, B, ell, L_TORUS)
        target_phys = dxx_u_star_torus
    elif operator == "full":
        physics_gram_raw = lambda A, B: sum(
            matern_torus2d_d22_matrix(NU_TORUS, a1, a2, A, B, ell, L_TORUS) for a1 in (0, 1) for a2 in (0, 1))
        cross_gram_raw = lambda A, B: (
            matern_torus2d_d2_matrix(NU_TORUS, 0, A, B, ell, L_TORUS)
            + matern_torus2d_d2_matrix(NU_TORUS, 1, A, B, ell, L_TORUS))
        target_phys = full_laplacian_u_star_torus
    else:
        raise ValueError(f"unknown 2D_torus operator {operator!r}")

    origin = np.array([[0.0, 0.0]])
    raw_diag = physics_gram_raw(origin, origin)[0, 0]
    omega = PHYSICS_DIAG_CONST / raw_diag
    physics_gram = lambda A, B: omega * physics_gram_raw(A, B)
    cross_gram = lambda A, B: np.sqrt(omega) * cross_gram_raw(A, B)
    physics_diag = PHYSICS_DIAG_CONST
    value_diag = 1.0
    return dict(z_pool=grid, x_pool=grid, eval_grid=grid,
                physics_gram=physics_gram, cross_gram=cross_gram, value_gram=value_gram,
                physics_diag=physics_diag, value_diag=value_diag, omega=omega, lam=lam,
                target_val=u_star_torus, target_phys=target_phys)


# ============================================================
# Generic sweep: works for any case given its setup dict.
# ============================================================

def build_cfg(case: str, ell: float, lam: float, sizes: dict, operator_2d_torus: str) -> dict:
    """Dispatches to the right `setup_*` and builds the pools/kernel-closure
    dict a sweep needs. Deliberately called fresh in whichever process needs
    it (main, or a `--n-jobs`/`--fork-jobs` worker) rather than built once
    and passed across a process boundary: `cfg`'s kernel/target entries are
    closures (see `setup_1D` etc.), and closures are not picklable, so `cfg`
    itself can never cross a process boundary -- only this function's
    (case, ell, lam, sizes, operator) arguments can."""
    if case == "1D":
        return setup_1D(ell, lam, sizes["n_pool"])
    elif case == "1D_torus":
        return setup_1D_torus(ell, lam, sizes["n_pool"])
    elif case == "2D":
        return setup_2D(ell, lam, sizes["n_side"])
    elif case == "2D_torus":
        return setup_2D_torus(ell, lam, sizes["n_side"], operator=operator_2d_torus)
    else:
        raise ValueError(case)


def _run_one_fork(case: str, ell: float, lam: float, sizes: dict, operator_2d_torus: str,
                   m: int, G0: np.ndarray, cross0: np.ndarray, Y_phys_m: np.ndarray,
                   sigma2_init: "np.ndarray | None",
                   sigma_V_m: float, error_m: float, n_val_max: int, n_ckpt: int,
                   limit_blas_threads: bool):
    """One fork's Phase-II value-phase run, factored out as a standalone,
    picklable, module-level unit of work so it can be sent to a
    `ProcessPoolExecutor` by `physics_prefix_and_forks` when `fork_jobs > 1`.
    Rebuilds `cfg` locally via `build_cfg` (see its docstring for why) and
    receives only the picklable pieces of the fork's frozen physics-phase
    snapshot: `G0`/`cross0`/`Y_phys_m`/`sigma2_init` are plain numpy arrays,
    not closures.

    `sigma2_init` is the warm-started value-pool variance array for this fork
    (`quadratic_form_sigma2(val_diag, cross0, G0)`), already computed once in
    the caller's physics-prefix loop and passed straight through to every
    `greedy_piks` call below so that O(|X| m^2) `cross0 @ G0` recomputation is
    not repeated once per checkpoint (None for the m=0 fork, which has no warm
    start). `n_val_max` is this fork's own value-phase step budget -- already
    resolved by the caller from either `t_fork_total - m` (shared global
    stopping point) or `t_values_max` (fixed per-fork length), see
    `physics_prefix_and_forks`'s docstring for the two modes. Returns (m,
    steps, sigma_V, error) -- the same per-fork arrays `physics_prefix_and_forks`
    used to build in its main loop.
    """
    with threadpoolctl.threadpool_limits(limits=1 if limit_blas_threads else None):
        cfg = build_cfg(case, ell, lam, sizes, operator_2d_torus)
        eval_grid = cfg["eval_grid"]
        target_grid = cfg["target_val"](eval_grid)
        val_diag, val_col = make_pool_kernel(cfg["x_pool"], cfg["value_gram"], diag_value=cfg["value_diag"])

        n_phys = len(Y_phys_m)
        f_steps, f_sigmas, f_errors = [m], [sigma_V_m], [error_m]
        val_ckpts = log_checkpoints(n_val_max, n_ckpt)
        for t in val_ckpts:
            state = greedy_piks(cfg["x_pool"], val_diag, val_col, lam=lam, eta=0.0,
                                 max_steps=int(t), G_init=G0, cross_init=cross0,
                                 sigma2_init=sigma2_init, record_sigma2_trace=False)
            x_sel = state.selected_points
            sigma_V = float(np.sqrt(state.bar_sigma2_trace[-1]))
            cross_grid_val = cfg["value_gram"](eval_grid, x_sel)
            Y_val = cfg["target_val"](x_sel)
            Y_full = np.concatenate([Y_phys_m, Y_val])
            c = state.G @ Y_full
            c_phys, c_val = c[:n_phys], c[n_phys:]
            u_pred = (cross0 @ c_phys if n_phys else np.zeros(len(eval_grid))) + cross_grid_val @ c_val
            err = float(np.max(np.abs(u_pred - target_grid)))
            f_steps.append(m + int(t)); f_sigmas.append(sigma_V); f_errors.append(err)

    return m, np.array(f_steps), np.array(f_sigmas), np.array(f_errors)


def physics_prefix_and_forks(case: str, ell: float, lam: float, sizes: dict, operator_2d_torus: str,
                              n_ckpt: int, n_forks: int, fork_jobs: int = 1,
                              t_values_max: "int | None" = None):
    """Returns `series`: dict[name] -> dict(steps=..., sigma_D=... (physics
    prefix only), sigma_V=..., error=...). Two entries always: "physics_prefix"
    (physics-only, 0 value points) and one "fork_m<m>" per fork (value phase
    warm-started from that physics budget).

    Each fork's own value-phase step budget (`n_val_max`, passed to
    `_run_one_fork`) is resolved here from one of two mutually exclusive
    modes, selected by `t_values_max`:

    - `t_values_max=None` (default): the ORIGINAL behaviour -- every fork
      shares the same global stopping point `sizes["t_fork_total"]`, so a
      fork anchored at a larger physics budget `m` gets a *shorter*
      value-phase run (`t_fork_total - m` steps): all branches end at the
      same place.
    - `t_values_max=<int>`: every fork gets the SAME value-phase length
      regardless of its own `m`, so branches end at different global steps
      (`m + t_values_max`) instead -- useful for comparing forks' Phase-II
      decay curves on equal footing (same amount of value-phase work each),
      independent of how much physics budget they were anchored at. Overrides
      `sizes["t_fork_total"]` entirely when set.

    Two *different* uncertainty quantities matter here, and conflating them
    (an earlier version of this script did) makes forks look like they don't
    connect to the physics-only curve:
      - sigma_D: physics-pool uncertainty (bar_sigma2_trace from a physics-
        pool `greedy_piks` run) -- meaningful only during the physics phase,
        tracked here purely for the standalone Phase-I plot.
      - sigma_V: sup_a sigma_V(a) over the *value* pool, given the state so
        far -- this is what actually matches across the physics/value phase
        boundary (see the notebooks' "forking view" sections: the blue
        reference curve there tracks sigma_V throughout, physics steps
        included, which is exactly why forks connect to it with no spike).
        Computed here from the same `cross_grid`/`state.G` already needed for
        the error prediction, at no extra `greedy_piks` calls.

    Every trajectory is evaluated with ONE independent `greedy_piks` call per
    log-spaced checkpoint (see module docstring for why: avoids both the
    O(pool*T^2) cost of chaining single-step warm starts, and unnecessary
    dense-trajectory data volume) -- never a chain of single-step calls.

    The physics phase (this function's first half) runs sequentially in
    whichever process called this function -- checkpoints are cheap relative
    to the forks in the intended (t_fork_total ~ t_physics_max) regime (see
    module docstring), so it is not worth its own parallel dispatch. Once
    every fork's physics-phase snapshot is frozen, `fork_jobs > 1` runs the
    forks themselves concurrently via `_run_one_fork` -- see that function
    and the module docstring for why (and how oversubscription is avoided).
    """
    cfg = build_cfg(case, ell, lam, sizes, operator_2d_torus)
    t_physics_max = sizes["t_physics_max"]
    eval_grid = cfg["eval_grid"]  # == cfg["x_pool"] in every case setup above
    target_grid = cfg["target_val"](eval_grid)

    phys_diag, phys_col = make_pool_kernel(cfg["z_pool"], cfg["physics_gram"], diag_value=cfg["physics_diag"])
    val_diag, val_col = make_pool_kernel(cfg["x_pool"], cfg["value_gram"], diag_value=cfg["value_diag"])

    phys_ckpts = log_checkpoints(t_physics_max, n_ckpt)
    series = {}

    steps, sigma_Ds, sigma_Vs, errors = [], [], [], []
    fork_ms = pick_fork_ms(phys_ckpts, n_forks)
    snapshots = {}
    if 0 in fork_ms:
        # sigma2_init=None: the m=0 (plain KRR) fork has no warm start, so
        # greedy_piks starts from the prior diagonal, not a precomputed array.
        snapshots[0] = dict(G=np.zeros((0, 0)), cross=np.zeros((len(eval_grid), 0)), Y=np.zeros(0), sigma2_init=None)
        # k=0 (no data at all): sigma is exactly the prior diagonal, and the
        # "prediction" is 0 everywhere -- included so the physics-only-prefix
        # curve (and the standalone sigma_D plot) starts from the true prior,
        # not from whatever the first log-spaced checkpoint happens to be.
        steps.append(0); sigma_Ds.append(float(np.sqrt(cfg["physics_diag"])))
        sigma_Vs.append(float(np.sqrt(cfg["value_diag"]))); errors.append(float(np.max(np.abs(target_grid))))

    for k in phys_ckpts:
        state = greedy_piks(cfg["z_pool"], phys_diag, phys_col, lam=lam, eta=0.0,
                             max_steps=int(k), record_sigma2_trace=False)
        z_sel = state.selected_points
        sigma_D = float(np.sqrt(state.bar_sigma2_trace[-1]))
        cross_grid = cfg["cross_gram"](eval_grid, z_sel)
        # Full value-pool variance array (not just its max): its max is sigma_V
        # for the prefix curve, and the array itself is exactly the warm-started
        # sigma2 each fork off this checkpoint needs -- kept in the snapshot so
        # greedy_piks doesn't recompute cross_grid @ state.G once per checkpoint.
        sigma_V_arr = quadratic_form_sigma2(val_diag, cross_grid, state.G)
        sigma_V = float(np.sqrt(np.max(sigma_V_arr)))
        Y_phys = np.sqrt(cfg["omega"]) * cfg["target_phys"](z_sel)
        c_phys = state.G @ Y_phys
        u_pred = cross_grid @ c_phys
        err = float(np.max(np.abs(u_pred - target_grid)))
        steps.append(int(k)); sigma_Ds.append(sigma_D); sigma_Vs.append(sigma_V); errors.append(err)
        if int(k) in fork_ms:
            snapshots[int(k)] = dict(G=state.G, cross=cross_grid, Y=Y_phys, sigma2_init=sigma_V_arr)

    series["physics_prefix"] = dict(steps=np.array(steps), sigma_D=np.array(sigma_Ds),
                                     sigma_V=np.array(sigma_Vs), error=np.array(errors))
    # step -> (sigma_V, error) lookup, to anchor each fork exactly at its own
    # physics-only starting point below (fixes a real gap: log_checkpoints
    # starts at t=1 at the smallest, or more for a coarse n_ckpt, so a fork's
    # *plotted* first point was landing at global step m+t_min, not m --
    # visually a large jump on a log x-axis for small m, easily mistaken for
    # forks not connecting to the physics-prefix curve at all).
    prefix_at_step = {int(s): (sv, e) for s, sv, e in zip(steps, sigma_Vs, errors)}

    fork_tasks = []
    for m in fork_ms:
        snap = snapshots[m]
        # n_val_max: this fork's own value-phase step budget -- see the two
        # modes documented in this function's docstring.
        n_val_max = t_values_max if t_values_max is not None else sizes["t_fork_total"] - m
        if n_val_max < 1:
            continue
        sigma_V_m, error_m = prefix_at_step[m]
        fork_tasks.append((m, snap["G"], snap["cross"], snap["Y"], snap["sigma2_init"], sigma_V_m, error_m, n_val_max))

    if fork_jobs <= 1 or len(fork_tasks) <= 1:
        for m, G0, cross0, Y_phys_m, sigma2_init, sigma_V_m, error_m, n_val_max in fork_tasks:
            m, f_steps, f_sigmas, f_errors = _run_one_fork(
                case, ell, lam, sizes, operator_2d_torus, m, G0, cross0, Y_phys_m,
                sigma2_init, sigma_V_m, error_m, n_val_max, n_ckpt, limit_blas_threads=False)
            series[f"fork_m{m}"] = dict(steps=f_steps, sigma_V=f_sigmas, error=f_errors)
    else:
        with ProcessPoolExecutor(max_workers=min(fork_jobs, len(fork_tasks))) as executor:
            futures = [
                executor.submit(_run_one_fork, case, ell, lam, sizes, operator_2d_torus,
                                 m, G0, cross0, Y_phys_m, sigma2_init, sigma_V_m, error_m,
                                 n_val_max, n_ckpt, True)
                for m, G0, cross0, Y_phys_m, sigma2_init, sigma_V_m, error_m, n_val_max in fork_tasks
            ]
            # Collected via as_completed (so a fast fork isn't stuck waiting behind a
            # slow earlier one) but re-inserted in m-sorted order below, so convergence.csv's
            # row order is deterministic regardless of which fork happens to finish first.
            fork_results = {}
            for fut in as_completed(futures):
                m, f_steps, f_sigmas, f_errors = fut.result()
                fork_results[m] = dict(steps=f_steps, sigma_V=f_sigmas, error=f_errors)
            for m in sorted(fork_results):
                series[f"fork_m{m}"] = fork_results[m]

    return series


# ============================================================
# Per-config I/O: CSV + plot
# ============================================================

def save_csv(path: Path, series: dict):
    """Columns: series, step, sigma_D, sigma_V, error. sigma_D is only
    populated for the physics_prefix rows (forks are entirely in the value
    phase, where sigma_D does not apply) -- blank there, not 0, so it is not
    mistaken for an actual measured zero."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "step", "sigma_D", "sigma_V", "error"])
        for name, d in series.items():
            sigma_D_col = d.get("sigma_D")
            for i, s in enumerate(d["steps"]):
                sd = "" if sigma_D_col is None else sigma_D_col[i]
                w.writerow([name, s, sd, d["sigma_V"][i], d["error"][i]])


# ============================================================
# Driver
# ============================================================

def config_dir(output_root: Path, case_label: str, ell: float, lam: float) -> Path:
    return output_root / case_label / f"ell_{ell:.4g}_lam_{lam:.4g}"


def run_one_config(case: str, case_label: str, ell: float, lam: float, sizes: dict, n_ckpt: int, n_forks: int,
                    output_root: Path, operator_2d_torus: str, limit_blas_threads: bool = False,
                    fork_jobs: int = 1, t_values_max: "int | None" = None) -> dict:
    """`case` selects which setup function to call; `case_label` is the
    output subfolder name -- distinct because 2D_torus expands into two
    labels ("2D_torus_partial", "2D_torus_full") sharing the same setup
    function with different `operator_2d_torus`.

    Takes no logger and does not implement --resume's skip logic: both are
    handled by the caller (`main`) before dispatch, so this function is a
    plain, self-contained, picklable unit of work that can be sent as-is to
    a `ProcessPoolExecutor` -- a `logging.Logger` with an open `FileHandler`
    is not reliably picklable, and concurrent workers writing to the same
    log file directly would interleave lines.

    `limit_blas_threads=True` pins this call's own BLAS calls to a single
    thread while it runs (via `threadpoolctl`), for exactly the reason given
    in the module docstring: set True whenever this call is one of several
    running concurrently under --n-jobs, so BLAS's own automatic threading
    does not oversubscribe the machine on top of that process-level
    parallelism.     `fork_jobs` and `t_values_max` are passed straight through to
    `physics_prefix_and_forks` -- see its docstring and the module docstring
    for the --fork-jobs / single-huge-config case this is for, and
    `parse_args`'s --t-values-max help text for the two fork-budget modes."""
    t0 = time.time()
    cfg_dir = config_dir(output_root, case_label, ell, lam)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    try:
        with threadpoolctl.threadpool_limits(limits=1 if limit_blas_threads else None):
            series = physics_prefix_and_forks(case, ell, lam, sizes, operator_2d_torus, n_ckpt, n_forks, fork_jobs,
                                                t_values_max=t_values_max)
            save_csv(cfg_dir / "convergence.csv", series)
        elapsed = time.time() - t0
        return dict(case=case_label, ell=ell, lam=lam, status="ok", elapsed=elapsed, dir=str(cfg_dir))
    except Exception as exc:  # noqa: BLE001 -- one bad config must not kill the grid
        elapsed = time.time() - t0
        return dict(case=case_label, ell=ell, lam=lam, status="failed", elapsed=elapsed, error=str(exc),
                    traceback=traceback.format_exc())


def log_result(logger: logging.Logger, r: dict) -> None:
    if r["status"] == "skip":
        logger.info(f"SKIP    case={r['case']:16s} ell={r['ell']:8.4g} lam={r['lam']:10.4g}  "
                     f"(already done) -> {r['dir']}")
    elif r["status"] == "ok":
        logger.info(f"OK      case={r['case']:16s} ell={r['ell']:8.4g} lam={r['lam']:10.4g}  "
                     f"elapsed={r['elapsed']:7.2f}s  -> {r['dir']}")
    else:
        logger.info(f"FAILED  case={r['case']:16s} ell={r['ell']:8.4g} lam={r['lam']:10.4g}  "
                     f"elapsed={r['elapsed']:7.2f}s  error={r['error']}\n{r.get('traceback', '')}")


def make_logger(output_root: Path) -> logging.Logger:
    output_root.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("gridsearch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(output_root / "gridsearch.log", mode="a")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s"))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", default=CASES, choices=CASES,
                   help="Which cases to sweep. 2D_torus expands into two output labels, "
                        "2D_torus_partial and 2D_torus_full (partial vs. full Laplacian) -- both "
                        "always run together when 2D_torus is selected, there is no way to pick "
                        "just one.")
    p.add_argument("--ell-values", type=float, nargs="+", default=None,
                   help="Override ell grid for ALL selected cases (default: per-case DEFAULT_ELL_VALUES)")
    p.add_argument("--lam-values", type=float, nargs="+", default=DEFAULT_LAM_VALUES,
                   help="Override the lambda (ridge) grid for ALL selected cases (default: DEFAULT_LAM_VALUES)")
    p.add_argument("--n-ckpt", type=int, default=25,
                   help="Number of log-spaced checkpoints recorded per trajectory (physics prefix and "
                        "each fork) -- more gives a denser convergence.csv, not a more accurate one "
                        "(see log_checkpoints).")
    p.add_argument("--n-forks", type=int, default=4,
                   help="Number of physics-budget forks per config, including m=0 (plain KRR). Picked "
                        "evenly (log-spaced) across the physics checkpoints by pick_fork_ms.")
    p.add_argument("--t-physics-max", type=int, default=None,
                   help="Fix the physics-phase budget directly, taking priority over the size preset's "
                        "t_physics_max (--size) whenever set. Only this one value is overridden -- pool "
                        "size and the fork budget (t_fork_total / --t-values-max) still come from the "
                        "size preset unless separately overridden. Leave unset to use the preset as-is.")
    p.add_argument("--t-values-max", type=int, default=None,
                   help="Fix each fork's OWN value-phase length instead of a shared global stopping "
                        "point: when set, every fork runs exactly this many value-phase steps, "
                        "regardless of its own physics budget m, so forks end at different global "
                        "steps (m + t_values_max) rather than all stopping at the same place. "
                        "Overrides the size preset's t_fork_total (--size) when set; leave unset to "
                        "keep the original shared-stopping-point behaviour.")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "gridsearch")
    p.add_argument("--resume", action="store_true",
                   help="Skip a config if its convergence.csv already exists (e.g. resuming after a "
                        "kill), instead of recomputing and overwriting it. Off by default, so a stale "
                        "pre-fix run is never silently kept just because --resume happens to be set.")
    p.add_argument("--size", choices=list(SIZE_PRESETS), default="BIG",
                   help="Problem-size preset (pools/budgets, see SIZE_PRESETS). SMALL also shrinks the "
                        "ell/lambda grid to 2x2 and doubles as a smoke test -- run it before a full grid.")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Number of configs to run concurrently, one worker process per config (parallelism "
                        "is across the (case, ell, lambda) grid only, see module docstring). -1 = all CPU "
                        "cores. Default 1 (sequential, matches pre-multiprocessing behaviour) -- each "
                        "in-flight config holds its own O(pool_size * T) arrays, so raise this deliberately, "
                        "not by default, to avoid exhausting RAM on a shared machine.")
    p.add_argument("--fork-jobs", type=int, default=1,
                   help="Number of a SINGLE config's forks to run concurrently, one worker process per fork "
                        "(parallelism within one config, see module docstring) -- the flag to use for one "
                        "huge config, as opposed to --n-jobs for many configs. -1 = all CPU cores. Default 1 "
                        "(sequential). Combine with --n-jobs only deliberately: N*fork_jobs processes can run "
                        "at once, which can oversubscribe a shared machine.")
    return p.parse_args()


def main():
    args = parse_args()
    sizes_table = SIZE_PRESETS[args.size]
    if args.t_physics_max is not None:
        # Copy (not mutate) -- SIZE_PRESETS' dicts are shared module-level
        # state (BIG_SIZES etc.), reused across every ell/lam config in this
        # run; overriding in place would corrupt them for later configs (or
        # later runs, since --size just looks the preset dict up by name).
        sizes_table = {case: {**s, "t_physics_max": args.t_physics_max} for case, s in sizes_table.items()}
    is_small = args.size == "SMALL"
    n_ckpt = min(args.n_ckpt, 8) if is_small else args.n_ckpt
    n_forks = min(args.n_forks, 3) if is_small else args.n_forks
    n_jobs = (os.cpu_count() or 1) if args.n_jobs < 0 else max(1, args.n_jobs)
    fork_jobs = (os.cpu_count() or 1) if args.fork_jobs < 0 else max(1, args.fork_jobs)

    logger = make_logger(args.output_dir)
    logger.info("=" * 70)
    logger.info(f"Grid-search run starting -- size={args.size}  resume={args.resume}  "
                f"n_jobs={n_jobs}  fork_jobs={fork_jobs}")
    logger.info(f"cases={args.cases}  n_ckpt={n_ckpt}  n_forks={n_forks}")
    if args.t_values_max is not None:
        logger.info(f"fork budget: per-fork t_values_max={args.t_values_max} -- every fork runs "
                     f"{args.t_values_max} of its own value steps, forks end at different global steps")
    else:
        logger.info("fork budget: shared t_fork_total from --size -- every fork shares the same "
                     "global stopping point")
    if args.t_physics_max is not None:
        logger.info(f"physics budget: t_physics_max={args.t_physics_max} (overrides --size preset)")
    logger.info(f"output_dir={args.output_dir}")

    # Flatten the whole (case_label, ell, lam) grid up front -- across ALL
    # selected cases/labels, not case by case -- so a single pool of workers
    # stays busy for the entire run instead of idling between case blocks.
    all_configs = []
    for case in args.cases:
        ell_values = args.ell_values if args.ell_values is not None else DEFAULT_ELL_VALUES[case]
        lam_values = args.lam_values
        if is_small:
            ell_values = ell_values[:2]
            lam_values = lam_values[:2]
        # 2D_torus always covers both operators, into two separate output
        # subfolders sharing the same (ell, lambda) grid -- ker(D) is
        # genuinely different between them (d0=1 vs d0=0, see
        # greedy_piks_2D_torus.ipynb Section 1), so neither is a stand-in
        # for the other.
        case_variants = [("2D_torus_partial", "partial"), ("2D_torus_full", "full")] \
            if case == "2D_torus" else [(case, "full")]
        for case_label, operator in case_variants:
            logger.info(f"--- {case_label}: {len(ell_values)} ell x {len(lam_values)} lam = "
                        f"{len(ell_values) * len(lam_values)} configs, sizes={sizes_table[case]} ---")
            for ell in ell_values:
                for lam in lam_values:
                    all_configs.append((case, case_label, ell, lam, operator))

    # --resume's skip check is cheap (just a file-existence test) and done
    # synchronously here, before dispatch, so a skipped config never costs a
    # worker slot.
    results = []
    to_run = []
    for case, case_label, ell, lam, operator in all_configs:
        cfg_dir = config_dir(args.output_dir, case_label, ell, lam)
        if args.resume and (cfg_dir / "convergence.csv").exists():
            r = dict(case=case_label, ell=ell, lam=lam, status="skip", elapsed=0.0, dir=str(cfg_dir))
            results.append(r)
            log_result(logger, r)
        else:
            to_run.append((case, case_label, ell, lam, operator))

    run_t0 = time.time()
    if n_jobs <= 1:
        for case, case_label, ell, lam, operator in to_run:
            # limit_blas_threads=False: this config's physics phase runs alone in this
            # process (no --n-jobs sibling to contend with) -- if --fork-jobs later fans
            # its forks into their own worker processes, each of those pins itself to 1
            # BLAS thread independently (see physics_prefix_and_forks / _run_one_fork),
            # so nothing here needs to pre-emptively restrict the physics phase too.
            r = run_one_config(case, case_label, ell, lam, sizes_table[case], n_ckpt, n_forks,
                                args.output_dir, operator, limit_blas_threads=False, fork_jobs=fork_jobs,
                                t_values_max=args.t_values_max)
            results.append(r)
            log_result(logger, r)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = [
                # limit_blas_threads: avoid oversubscription from BLAS's own threading
                # on top of this process-level parallelism (see module docstring).
                executor.submit(run_one_config, case, case_label, ell, lam, sizes_table[case], n_ckpt, n_forks,
                                 args.output_dir, operator, True, fork_jobs, args.t_values_max)
                for case, case_label, ell, lam, operator in to_run
            ]
            # Logged in completion order, not submission order -- expected
            # with concurrent workers, and still gives an accurate live feed.
            for fut in as_completed(futures):
                r = fut.result()
                results.append(r)
                log_result(logger, r)

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_skipped = sum(1 for r in results if r["status"] == "skip")
    n_failed = len(results) - n_ok - n_skipped
    total_elapsed = time.time() - run_t0
    logger.info("=" * 70)
    logger.info(f"Grid-search run finished: {n_ok} ok, {n_skipped} skipped, {n_failed} failed, "
                f"total wall time {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    if n_failed:
        logger.info("Failed configs:")
        for r in results:
            if r["status"] == "failed":
                logger.info(f"  {r['case']} ell={r['ell']:g} lam={r['lam']:g}: {r['error']}")


if __name__ == "__main__":
    main()
