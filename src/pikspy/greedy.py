"""
Efficient greedy PIKS acquisition (appendix "Algorithms and efficient implementation" of the paper).

This module implements Algorithm `efficient-piks`: a single routine that
greedily selects points to append to an operator-sampling design, maintaining

- the regularised Gram inverse ``G_t = (K_t + lambda I)^{-1}`` via the
  *bordered inverse update* (Lemma "Bordered inverse update"), and
- the array of residual variances ``{sigma_t^2(a)}`` over a candidate pool
  via the *rank-one variance downdate* (Lemma "Rank-one variance downdate"),

so that selecting ``x_t = argmax_a sigma_{t-1}^2(a)`` never requires
recomputing a quadratic form from scratch: both updates are shared across the
whole candidate pool, which is what removes the extra factor of ``T`` from
the naive cost and gives the ``O(T^2|X|)`` time / ``O(T^2+|X|)`` memory
complexity of Proposition "Complexity".

Both phases of the two-phase algorithm (physics acquisition, then value
acquisition) reuse the *same* `greedy_piks` routine: Phase II is simply
Phase I continued on a different candidate pool, warm-started from the
frozen ``G_m`` and cross-kernel block returned by Phase I. Only the
candidate pool / kernel (hence the selection criterion) changes between
calls -- exactly the flexibility requested in Remark "Comparison with direct
solves". The one-phase "simultaneous" baseline (queries whichever of a
physics or a value candidate has larger uncertainty) also reuses this same
routine unchanged, by passing a pool that mixes both representer kinds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional
import time

import numpy as np


# ============================================================
# Lemmas: bordered inverse update / rank-one variance downdate
# ============================================================


def bordered_inverse_update(G_prev: np.ndarray, k_col: np.ndarray, c: float, lam: float):
    """
    Lemma (Bordered inverse update).

    Given ``G_prev = (K_{t-1} + lambda I)^{-1}`` and the point being
    appended, with cross-vector ``k_col = (k(x_i, x_t))_{i<t}`` against the
    ``t-1`` already-selected points and self-kernel ``c = k(x_t, x_t)``,
    returns the updated inverse

        G_t = [[G_prev + w w^T / s,  -w / s],
               [-w^T / s,              1/s ]],

    together with ``w = G_prev @ k_col`` and the Schur complement
    ``s = (c + lambda) - k_col @ w = lambda + sigma_{t-1}^2(x_t) > 0``.

    Cost: O(t^2) (one matvec to form w, one outer product), matching the
    per-step inverse-maintenance cost in Proposition "Complexity".
    """
    t_prev = G_prev.shape[0]
    if t_prev == 0:
        s = c + lam
        return np.array([[1.0 / s]]), np.zeros(0), s

    w = G_prev @ k_col
    s = (c + lam) - k_col @ w

    G_new = np.empty((t_prev + 1, t_prev + 1))
    G_new[:t_prev, :t_prev] = G_prev + np.outer(w, w) / s
    G_new[:t_prev, t_prev] = -w / s
    G_new[t_prev, :t_prev] = -w / s
    G_new[t_prev, t_prev] = 1.0 / s
    return G_new, w, s


def variance_downdate(sigma2: np.ndarray, K_cross_prev: np.ndarray, k_new_col: np.ndarray,
                       w: np.ndarray, s: float):
    """
    Lemma (Rank-one variance downdate).

    Given the current variance array ``sigma_{t-1}^2(a)`` for every
    candidate ``a`` in the pool, the pool's cross-Gram matrix against the
    ``t-1`` already-selected points ``K_cross_prev`` (shape ``(|X|, t-1)``),
    the new column ``k_new_col = (k(a, x_t))_a`` (shape ``(|X|,)``), and
    ``w, s`` from `bordered_inverse_update`, returns the downdated array

        sigma_t^2(a) = sigma_{t-1}^2(a) - g_t(a)^2 / s,
        g_t(a) = k(a, x_t) - k'_a^T w,

    together with ``g_t`` (used to grow the pivoted-Cholesky column, Remark
    "Cholesky variant", if desired).

    Cost: O(|X| t) total (one matvec K_cross_prev @ w), i.e. O(t) per
    candidate -- the key saving of Lemma "Rank-one variance downdate" over
    recomputing each sigma_t^2(a) as a fresh quadratic form.
    """
    if K_cross_prev.shape[1] == 0:
        g = k_new_col.copy()
    else:
        g = k_new_col - K_cross_prev @ w
    return sigma2 - g**2 / s, g


def quadratic_form_sigma2(kernel_diag: np.ndarray, K_cross: np.ndarray, G: np.ndarray) -> np.ndarray:
    """
    Brute-force sigma_t^2(a) = k(a,a) - k_a^T G k_a, O(|X| t^2).

    Provided only as a ground-truth reference to check the incremental
    bordered-update / rank-one-downdate recursion above (see the
    correctness check in Notebook 1): it is exactly the computation the
    lemmas are designed to avoid.
    """
    if G.shape[0] == 0:
        return kernel_diag.copy()
    # (K_cross @ G) then row-wise dot with K_cross: two BLAS-backed ops
    # instead of a single three-way einsum, which numpy does not dispatch
    # to BLAS and is markedly slower at the sizes used in Notebook 1.
    quad = np.einsum('ij,ij->i', K_cross @ G, K_cross)
    return kernel_diag - quad


# ============================================================
# Kernel-pool wiring helpers
# ============================================================


def make_pool_kernel(pool: np.ndarray, gram_fn: Callable, diag_value: float, **gram_kwargs):
    """
    Build ``(kernel_diag, kernel_col_fn)`` for a homogeneous candidate pool.

    ``gram_fn(A, B, **gram_kwargs) -> matrix`` must be a vectorised Gram
    function such as `pikspy.kernel.rbf_kernel_matrix` or
    `pikspy.twod.pairwise_rbf` (any kernel of the pool's representer type, in
    any dimension). ``diag_value`` is the (constant, by stationarity) value
    of ``k(a, a)`` -- passing it explicitly avoids ever forming the O(|X|^2)
    full Gram matrix just to read off its diagonal.

    ``kernel_col_fn(pool, idx)`` returns the O(|X|) column
    ``k(a, pool[idx])`` for every ``a`` in the pool: the only per-step kernel
    evaluation `greedy_piks` needs.
    """
    pool = np.asarray(pool, dtype=float)
    n = len(pool)
    kernel_diag = np.full(n, float(diag_value), dtype=float)

    def kernel_col_fn(pool_arr: np.ndarray, idx: int) -> np.ndarray:
        return gram_fn(pool_arr, pool_arr[idx:idx + 1], **gram_kwargs).ravel()

    return kernel_diag, kernel_col_fn


def make_cross_block(pool: np.ndarray, other_selected: np.ndarray, gram_fn: Callable, **gram_kwargs) -> np.ndarray:
    """
    Build the ``(|X|, t0)`` cross-Gram block between a pool and points
    already selected under a *different* kernel/representer (e.g. the
    physics points frozen at the end of Phase I, queried against the
    Phase II value pool). Used to warm-start `greedy_piks` via its
    ``cross_init`` argument.
    """
    pool = np.asarray(pool, dtype=float)
    other_selected = np.asarray(other_selected, dtype=float)
    if len(other_selected) == 0:
        return np.zeros((len(pool), 0))
    return gram_fn(pool, other_selected, **gram_kwargs)


# ============================================================
# The single flexible greedy engine (Phase I / Phase II / hybrids)
# ============================================================


@dataclass
class GreedyResult:
    """Everything a caller needs to inspect a greedy run or feed it forward
    as the warm start of a subsequent phase."""

    selected_idx: List[int]
    selected_points: np.ndarray
    G: np.ndarray                       # final (T, T) inverse (K_T + lambda I)^{-1}
    K_cross: np.ndarray                 # final (|X|, T) pool-vs-selected cross-Gram
    sigma2_final: np.ndarray            # final sigma_T^2(a) over the whole pool
    bar_sigma2_trace: np.ndarray        # sigma_{t-1}^2(x_t) at each accepted step (length T)
    sigma2_trace: List[np.ndarray]      # sigma_{t-1}^2(.) snapshots over the pool, one per step
    step_times: np.ndarray              # wall-clock seconds per step (bordering + downdate)
    stopped_reason: str                 # "threshold" | "max_steps" | "budget_exhausted"

    @property
    def n_selected(self) -> int:
        return len(self.selected_idx)


def greedy_piks(
    pool: np.ndarray,
    kernel_diag: np.ndarray,
    kernel_col_fn: Callable[[np.ndarray, int], np.ndarray],
    lam: float,
    eta: float = 0.0,
    norm_u_star: float = 1.0,
    max_steps: Optional[int] = None,
    G_init: Optional[np.ndarray] = None,
    cross_init: Optional[np.ndarray] = None,
    sigma2_init: Optional[np.ndarray] = None,
    cost: Optional[np.ndarray] = None,
    tau: float = 0.0,
    cost_budget: Optional[float] = None,
    acquisition_fn: Optional[Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]] = None,
    exclude_selected: bool = True,
    record_sigma2_trace: bool = True,
) -> GreedyResult:
    """
    Algorithm "Efficient greedy PIKS (one phase)", the implementation appendix.

    Runs greedy acquisition over ``pool`` until the stopping threshold
    ``eta / (norm_u_star * sqrt(lam))`` on the *selected* uncertainty
    ``bar_sigma_t`` is reached (as in the two-phase algorithm's "Until"
    clause) or ``max_steps`` points have been accepted.

    This single function covers both phases of the two-phase algorithm, and
    the one-phase "simultaneous" baseline:

    - **Phase I** (physics acquisition): call with ``pool`` = physics
      candidates, kernel built from ``psi(z) = sqrt(omega) * phi_D(z)``,
      ``G_init=None``.
    - **Phase II** (value acquisition): call with ``pool`` = value
      candidates, kernel built from ``phi(x)``, ``G_init`` = the ``G`` and
      ``cross_init`` built from Phase I's *frozen* selected physics points
      queried against the value pool (`make_cross_block`). Phase II simply
      continues the same running Gram inverse, bordering it with value
      representers instead of physics ones -- exactly Remark "Comparison
      with direct solves"'s point that ``G_T`` from Phase I *is* the Phase
      II preconditioner.
    - **Simultaneous baseline** (Notebook 3): call once with a single mixed
      pool (physics candidates concatenated with value candidates) and a
      ``kernel_col_fn``/``kernel_diag`` that dispatch on which side of the
      concatenation an index falls -- no change to this function at all.

    Only the *selection criterion* differs between calls, via ``cost``/
    ``tau``/``acquisition_fn`` (Section "Grid versus continuous
    optimisation"): the default is plain uncertainty maximisation
    ``argmax sigma_{t-1}^2(a)``; passing ``cost`` and ``tau`` switches to
    the additive-penalty acquisition ``sigma_{t-1}^2(a) - tau*cost(a)``;
    passing ``acquisition_fn`` allows an arbitrary functional (e.g. gain per
    unit cost ``sigma/cost``), and ``cost_budget`` enforces a hard
    ``cost(a) <= remaining budget`` mask.

    Parameters
    ----------
    pool : array, shape (|X|, ...)
        Candidate locations (any representer kind/dimension).
    kernel_diag : array, shape (|X|,)
        k(a, a) for every candidate (constant for the stationary kernels
        used throughout, see `make_pool_kernel`).
    kernel_col_fn : callable(pool, idx) -> array, shape (|X|,)
        Returns k(a, pool[idx]) for every candidate a. The only per-step
        kernel evaluation needed (O(|X|) cost).
    lam : float
        Ridge/regularisation parameter lambda.
    eta : float
        Stopping threshold numerator (eta_D or eta_V in the two-phase
        algorithm). eta=0 disables early stopping (runs to max_steps).
    norm_u_star : float
        ``||u*||_H`` (or an upper bound / plug-in estimate) entering the
        stopping rule ``bar_sigma_t <= eta/(norm_u_star*sqrt(lam))``.
    max_steps : int, optional
        Budget cap (m_max or n_max). Defaults to |X|.
    G_init, cross_init : arrays, optional
        Warm start from a previous phase: G_init is (t0, t0), cross_init is
        (|X|, t0) with cross_init[a, i] = k(pool[a], previously_selected[i]).
    sigma2_init : array, shape (|X|,), optional
        The warm-started variance array sigma_0^2(a) = k(a,a) - k'_a^T G_init k'_a
        (i.e. ``quadratic_form_sigma2(kernel_diag, cross_init, G_init)``). Only
        used together with G_init/cross_init. Pass it to *skip* recomputing
        ``cross_init @ G_init`` (O(|X| t0^2)) internally -- worth it when the
        same warm start is reused across several calls (e.g. one per log-spaced
        checkpoint of a single fork in the convergence sweep, where this array
        was already computed once in the physics-prefix loop). When omitted it
        is computed here, so behaviour is identical either way.
    cost : array, shape (|X|,), optional
        Acquisition cost c(a) (Notebook 4).
    tau : float
        Additive cost-penalty weight (used when cost is given and
        acquisition_fn is None): alpha(a) = sigma2(a) - tau*cost(a).
    cost_budget : float, optional
        Hard cumulative cost budget; candidates that would exceed the
        remaining budget are masked out.
    acquisition_fn : callable(sigma2, cost) -> alpha, optional
        Overrides the default/tau-penalised criterion entirely.
    exclude_selected : bool
        If True (default), already-selected pool indices are masked out of
        future argmax steps.
    record_sigma2_trace : bool
        If True (default), stores a copy of the full sigma2(.) array before
        each step (memory O(|X| T); disable for large sweeps).

    Returns
    -------
    GreedyResult
    """
    pool = np.asarray(pool)
    n = len(pool)
    if max_steps is None:
        max_steps = n

    sigma2 = np.asarray(kernel_diag, dtype=float).copy()

    # G is grown in a preallocated buffer and updated in place (+=), rather than
    # reallocating and copying the whole (t, t) block at every step as a naive
    # reading of the bordered-inverse lemma would: at the pool/step sizes used in
    # Notebook 1, that reallocation is the dominant cost, well above the
    # O(|X| t) downdate it is supposed to be dominated by.
    G_buf = np.zeros((max_steps + (G_init.shape[0] if G_init is not None else 0),) * 2)
    if G_init is not None and G_init.shape[0] > 0:
        t0 = G_init.shape[0]
        G_buf[:t0, :t0] = G_init
        K_cross = np.empty((n, t0 + max_steps))
        K_cross[:, :t0] = cross_init
        if sigma2_init is not None:
            # Caller supplied the warm-started variance -- avoids recomputing
            # cross_init @ G_init (O(|X| t0^2)) here; see the `sigma2_init` doc.
            sigma2 = np.asarray(sigma2_init, dtype=float).copy()
        else:
            sigma2 -= np.einsum('ij,ij->i', cross_init @ G_init, cross_init)
    else:
        t0 = 0
        K_cross = np.empty((n, max_steps))

    if cost is not None:
        cost = np.asarray(cost, dtype=float)
    remaining_budget = cost_budget

    threshold = eta / (norm_u_star * np.sqrt(lam)) if eta > 0 else 0.0
    threshold_sq = threshold**2

    available = np.ones(n, dtype=bool)
    selected_idx: List[int] = []
    bar_sigma2_trace: List[float] = []
    sigma2_trace: List[np.ndarray] = []
    step_times: List[float] = []
    stopped_reason = "max_steps"

    for t in range(max_steps):
        step_start = time.perf_counter()

        if cost is not None and remaining_budget is not None:
            available &= (cost <= remaining_budget)
        if not np.any(available):
            stopped_reason = "budget_exhausted"
            break

        if record_sigma2_trace:
            sigma2_trace.append(sigma2.copy())

        if acquisition_fn is not None:
            alpha = acquisition_fn(sigma2, cost)
        elif cost is not None and tau:
            alpha = sigma2 - tau * cost
        else:
            alpha = sigma2

        masked_alpha = np.where(available, alpha, -np.inf)
        idx_t = int(np.argmax(masked_alpha))
        bar_sigma2 = sigma2[idx_t]
        bar_sigma2_trace.append(bar_sigma2)

        t_prev = t0 + t
        c_val = float(kernel_diag[idx_t])
        k_col_prev = K_cross[idx_t, :t_prev]

        if t_prev == 0:
            s = c_val + lam
            w = np.zeros(0)
        else:
            G_prev = G_buf[:t_prev, :t_prev]
            w = G_prev @ k_col_prev
            s = (c_val + lam) - k_col_prev @ w
            G_prev += np.outer(w, w) / s
            G_buf[:t_prev, t_prev] = -w / s
            G_buf[t_prev, :t_prev] = -w / s
        G_buf[t_prev, t_prev] = 1.0 / s

        k_new_col = kernel_col_fn(pool, idx_t)
        sigma2, _ = variance_downdate(sigma2, K_cross[:, :t_prev], k_new_col, w, s)
        K_cross[:, t_prev] = k_new_col

        selected_idx.append(idx_t)
        if exclude_selected:
            available[idx_t] = False
        if cost is not None and remaining_budget is not None:
            remaining_budget -= cost[idx_t]

        step_times.append(time.perf_counter() - step_start)

        if eta > 0 and bar_sigma2 <= threshold_sq:
            stopped_reason = "threshold"
            break
    else:
        stopped_reason = "max_steps"

    T = len(selected_idx)
    return GreedyResult(
        selected_idx=selected_idx,
        selected_points=pool[selected_idx],
        G=G_buf[:t0 + T, :t0 + T].copy(),
        K_cross=K_cross[:, :t0 + T],
        sigma2_final=sigma2,
        bar_sigma2_trace=np.array(bar_sigma2_trace),
        sigma2_trace=sigma2_trace,
        step_times=np.array(step_times),
        stopped_reason=stopped_reason,
    )
