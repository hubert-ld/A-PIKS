//! Efficient greedy PIKS acquisition -- Rust port of `src/pikspy/greedy.py`.
//!
//! Mirrors the Python module's two lemmas (bordered-inverse update, rank-one
//! variance downdate) and the single flexible `greedy_piks` engine that reuses
//! them for both phases of the two-phase algorithm. Scoped to exactly what
//! `scripts/gridsearch_convergence.py` exercises (see that script's own
//! `run_one_config`/`physics_prefix_and_forks`): `eta=0` (no early stopping),
//! `exclude_selected=true` always, and no cost-penalised acquisition
//! (`cost`/`tau`/`acquisition_fn`/`cost_budget` from the Python API are used
//! only by `greedy_piks_cost.ipynb`/`greedy_piks_optimization.ipynb`, not by
//! gridsearch, so they are not ported here). `kernel_diag` is a per-candidate
//! `Array1<f64>` (`k(a,a)` for every `a` in the pool); most cases are
//! stationary (`k(a,a)` constant over the pool -- see
//! `pikspy.greedy.make_pool_kernel`'s own docstring for the same assumption)
//! and just broadcast a scalar into it (`cases::Case::physics_diag_col`'s
//! default implementation), but `cases::Case2DDisk`'s orthoradial operator is
//! not stationary and needs the array genuinely per-candidate.

use ndarray::{s, Array1, Array2, Axis};

/// Lemma (Bordered inverse update). Standalone allocating version, matching
/// `pikspy.greedy.bordered_inverse_update` -- the reusable public function, as
/// opposed to the in-place-buffer variant inlined in `greedy_piks` below for
/// speed (see that function's comment on why: reallocating the whole (t,t)
/// block every step is the dominant cost at the sizes this crate targets).
///
/// Given `g_prev = (K_{t-1} + lam*I)^{-1}` and the point being appended, with
/// cross-vector `k_col = (k(x_i, x_t))_{i<t}` and self-kernel `c = k(x_t,x_t)`,
/// returns the updated inverse `g_t`, together with `w = g_prev @ k_col` and
/// the Schur complement `s = (c+lam) - k_col @ w = lam + sigma_{t-1}^2(x_t) > 0`.
/// Cost: O(t^2).
pub fn bordered_inverse_update(
    g_prev: &Array2<f64>,
    k_col: &Array1<f64>,
    c: f64,
    lam: f64,
) -> (Array2<f64>, Array1<f64>, f64) {
    let t_prev = g_prev.nrows();
    if t_prev == 0 {
        let s = c + lam;
        return (Array2::from_elem((1, 1), 1.0 / s), Array1::zeros(0), s);
    }
    let w = g_prev.dot(k_col);
    let s = (c + lam) - k_col.dot(&w);

    let mut g_new = Array2::<f64>::zeros((t_prev + 1, t_prev + 1));
    for i in 0..t_prev {
        for j in 0..t_prev {
            g_new[[i, j]] = g_prev[[i, j]] + w[i] * w[j] / s;
        }
        g_new[[i, t_prev]] = -w[i] / s;
        g_new[[t_prev, i]] = -w[i] / s;
    }
    g_new[[t_prev, t_prev]] = 1.0 / s;
    (g_new, w, s)
}

/// Lemma (Rank-one variance downdate), matching `pikspy.greedy.variance_downdate`.
///
/// Given the current variance array `sigma_{t-1}^2(a)` over the whole
/// candidate pool, the pool's cross-Gram block against the `t-1` already-
/// selected points `k_cross_prev` (shape `(|X|, t-1)`), the new column
/// `k_new_col = (k(a, x_t))_a`, and `w, s` from `bordered_inverse_update`,
/// returns the downdated array `sigma_t^2(a) = sigma_{t-1}^2(a) - g_t(a)^2/s`,
/// `g_t(a) = k(a,x_t) - k'_a^T w`. Cost: O(|X| t).
pub fn variance_downdate(
    sigma2: &Array1<f64>,
    k_cross_prev: &Array2<f64>,
    k_new_col: &Array1<f64>,
    w: &Array1<f64>,
    s: f64,
) -> (Array1<f64>, Array1<f64>) {
    let g = if k_cross_prev.ncols() == 0 {
        k_new_col.clone()
    } else {
        k_new_col - &k_cross_prev.dot(w)
    };
    let sigma2_new = sigma2 - &(&g * &g / s);
    (sigma2_new, g)
}

/// Brute-force `sigma_t^2(a) = k(a,a) - k_a^T G k_a`, O(|X| t^2). Ground-truth
/// reference only (matches `pikspy.greedy.quadratic_form_sigma2`), used by
/// `physics_prefix_and_forks`-equivalent sweep code to read `sigma_V` off an
/// already-computed physics-phase `G` without an extra `greedy_piks` call --
/// exactly its role in the Python script.
pub fn quadratic_form_sigma2(kernel_diag: f64, k_cross: &Array2<f64>, g: &Array2<f64>) -> Array1<f64> {
    let n = k_cross.nrows();
    if g.nrows() == 0 {
        return Array1::from_elem(n, kernel_diag);
    }
    let kg = k_cross.dot(g); // (|X|, t)
    let quad = (&kg * k_cross).sum_axis(Axis(1));
    Array1::from_elem(n, kernel_diag) - &quad
}

/// Result of one `greedy_piks` run: everything a caller needs to inspect it
/// or feed it forward as the warm start of a subsequent phase. Trimmed to
/// the fields `scripts/gridsearch_convergence.py` actually reads (see module
/// doc): no `sigma2_trace`/`step_times`/`stopped_reason` (the Python
/// `GreedyResult` has all three, but gridsearch always passes
/// `record_sigma2_trace=False` and never inspects timing or the stop reason
/// since `eta=0` makes it always "max_steps").
pub struct GreedyResult {
    pub selected_idx: Vec<usize>,
    /// Final `(T, T)` inverse `(K_T + lam*I)^{-1}`, `T = t0 + selected_idx.len()`.
    pub g: Array2<f64>,
    /// Final `(|X|, T)` pool-vs-selected cross-Gram.
    pub k_cross: Array2<f64>,
    pub sigma2_final: Array1<f64>,
    /// `sigma_{t-1}^2(x_t)` at each accepted step, length `selected_idx.len()`.
    pub bar_sigma2_trace: Vec<f64>,
}

/// Algorithm "Efficient greedy PIKS (one phase)" -- matches `pikspy.greedy.greedy_piks`.
///
/// Runs greedy acquisition over a size-`n` candidate pool for exactly
/// `max_steps` steps (or until the `eta`-threshold triggers, if `eta > 0`).
/// Both phases of the two-phase algorithm reuse this same routine: Phase I
/// (physics) calls with `warm_start = None`; Phase II (value) calls with
/// `warm_start = Some((g_from_phase_i, cross_gram_of_phase_i_points_against_this_pool))`,
/// exactly Remark "Comparison with direct solves"'s point that `G_T` from
/// Phase I *is* the Phase II preconditioner.
///
/// `kernel_col(idx)` must return `k(a, pool[idx])` for every `a` in the pool
/// (shape `(n,)`) -- the only per-step kernel evaluation needed, O(n). Unlike
/// the Python version's `kernel_col_fn(pool, idx)`, this closes over the pool
/// itself rather than taking it as an argument, which is the more natural
/// shape for a Rust closure and behaviourally identical.
///
/// `kernel_diag` is `k(a,a)` per candidate `a` in the pool. Every case but one
/// is stationary (`k(a,a)` constant over the pool, see module doc), so most
/// callers pass a broadcast `Array1::from_elem(n, diag)` -- the one exception
/// is `cases::Case2DDisk`'s `DiskOperator::Orthoradial`, whose raw
/// (un-normalised) `d^2/dtheta^2` operator is position-dependent.
///
/// `sigma2_init` (only meaningful with `warm_start`): the warm-started variance
/// array `sigma_0^2(a) = k(a,a) - k'_a^T G_init k'_a` for the value pool, i.e.
/// `quadratic_form_sigma2(kernel_diag, cross_init, g_init)`. Pass `Some(..)` to
/// skip recomputing `cross_init.dot(g_init)` (O(|X| t0^2)) internally -- worth
/// it when the same warm start is reused across several calls (one per
/// log-spaced checkpoint of a single fork in the sweep, where this array was
/// already computed once in the physics-prefix loop). `None` recomputes it, so
/// behaviour is identical either way. Matches `pikspy.greedy.greedy_piks`'s
/// `sigma2_init` parameter.
///
/// `first_idx` overrides the argmax for the VERY FIRST step of a COLD start
/// only (`t0 == 0`, `t == 0`; inert on warm starts and every later step).
/// There, the pool's variances all equal the constant prior diagonal
/// (stationary kernel -- see the module doc on why `kernel_diag` is a scalar),
/// so every candidate is an equally optimal maximiser and the strict-`>`
/// argmax's "always index 0" is pure tie-breaking, not information. Forcing a
/// different index therefore selects another *equally valid* trajectory --
/// the basis of the driver's `--n-runs` randomised-restart averaging.
/// `None` reproduces the historical index-0 pick exactly. Callers running
/// several independent checkpoint calls of one logical trajectory must pass
/// the SAME `first_idx` to every call, or the checkpoints stop being nested
/// prefixes of one another (see `sweep`'s module doc).
#[allow(clippy::too_many_arguments)] // matches pikspy.greedy.greedy_piks's own signature shape
pub fn greedy_piks(
    n: usize,
    kernel_diag: &Array1<f64>,
    mut kernel_col: impl FnMut(usize) -> Array1<f64>,
    lam: f64,
    eta: f64,
    norm_u_star: f64,
    max_steps: usize,
    warm_start: Option<(&Array2<f64>, &Array2<f64>)>,
    sigma2_init: Option<&Array1<f64>>,
    first_idx: Option<usize>,
    record_sigma2_trace: bool,
) -> (GreedyResult, Vec<Array1<f64>>) {
    let mut sigma2 = kernel_diag.to_owned();

    let (t0, mut g_buf, mut k_cross) = if let Some((g_init, cross_init)) = warm_start {
        let t0 = g_init.nrows();
        let mut g_buf = Array2::<f64>::zeros((t0 + max_steps, t0 + max_steps));
        g_buf.slice_mut(s![..t0, ..t0]).assign(g_init);
        let mut k_cross = Array2::<f64>::zeros((n, t0 + max_steps));
        k_cross.slice_mut(s![.., ..t0]).assign(cross_init);
        // Warm-started variance: use the caller's precomputed array when given
        // (the sweep's physics-prefix loop already computed this exact array via
        // quadratic_form_sigma2 to read off its max, so recomputing
        // cross_init @ g_init here -- O(|X| t0^2) -- once per checkpoint of the
        // same fork would be pure redundant work); otherwise compute it here.
        match sigma2_init {
            Some(s2) => sigma2.assign(s2),
            None => {
                // sigma2 -= einsum('ij,ij->i', cross_init @ g_init, cross_init)
                let tmp = cross_init.dot(g_init); // (n, t0)
                let quad = (&tmp * cross_init).sum_axis(Axis(1));
                sigma2 -= &quad;
            }
        }
        (t0, g_buf, k_cross)
    } else {
        (
            0usize,
            Array2::<f64>::zeros((max_steps, max_steps)),
            Array2::<f64>::zeros((n, max_steps)),
        )
    };

    let threshold_sq = if eta > 0.0 {
        (eta / (norm_u_star * lam.sqrt())).powi(2)
    } else {
        0.0
    };

    let mut available = vec![true; n];
    let mut selected_idx: Vec<usize> = Vec::with_capacity(max_steps);
    let mut bar_sigma2_trace: Vec<f64> = Vec::with_capacity(max_steps);
    let mut sigma2_trace: Vec<Array1<f64>> = Vec::new();

    for t in 0..max_steps {
        if record_sigma2_trace {
            sigma2_trace.push(sigma2.clone());
        }

        // argmax over available candidates (masked_alpha = where(available, sigma2, -inf)),
        // except the cold-start first step when the caller forced a (tied,
        // equally optimal) index -- see `first_idx`'s doc above.
        let idx_t = match first_idx {
            Some(k) if t == 0 && t0 == 0 => {
                assert!(k < n, "first_idx {k} out of range for pool of size {n}");
                k
            }
            _ => {
                let mut idx_t = usize::MAX;
                let mut best = f64::NEG_INFINITY;
                for a in 0..n {
                    if available[a] && sigma2[a] > best {
                        best = sigma2[a];
                        idx_t = a;
                    }
                }
                idx_t
            }
        };
        let bar_sigma2 = sigma2[idx_t];
        bar_sigma2_trace.push(bar_sigma2);

        let t_prev = t0 + t;
        let c_val = kernel_diag[idx_t];

        let w = if t_prev == 0 {
            let s_val = c_val + lam;
            g_buf[[0, 0]] = 1.0 / s_val;
            Array1::<f64>::zeros(0)
        } else {
            let k_col_prev = k_cross.slice(s![idx_t, ..t_prev]).to_owned();
            let g_prev = g_buf.slice(s![..t_prev, ..t_prev]);
            let w = g_prev.dot(&k_col_prev);
            let s_val = (c_val + lam) - k_col_prev.dot(&w);
            let w_over_s = &w / s_val;
            // Rank-one update G_prev += outer(w, w) / s_val, row-wise via
            // `scaled_add` (a vectorised Zip under the hood) rather than a
            // manual double-indexed loop: this O(t^2) block runs once per
            // step, O(T) times total, so bounds-checked scalar `[[i, j]]`
            // indexing here turns into an O(T^3) cost with a much worse
            // constant than the numpy equivalent it replaces
            // (`G_prev += np.outer(w, w) / s`, a single vectorised call).
            {
                let mut g_top_left = g_buf.slice_mut(s![..t_prev, ..t_prev]);
                for (mut row, &wi) in g_top_left.outer_iter_mut().zip(w.iter()) {
                    row.scaled_add(wi, &w_over_s);
                }
            }
            g_buf.slice_mut(s![..t_prev, t_prev]).assign(&(-&w_over_s));
            g_buf.slice_mut(s![t_prev, ..t_prev]).assign(&(-&w_over_s));
            g_buf[[t_prev, t_prev]] = 1.0 / s_val;
            w
        };
        // s_val is folded back out of g_buf[[t_prev, t_prev]] (== 1/s_val) rather
        // than threaded through the two branches above as a separate binding,
        // to keep the borrow checker happy about g_buf's mutable slices.
        let s_val = 1.0 / g_buf[[t_prev, t_prev]];

        let k_new_col = kernel_col(idx_t);
        let g_vec = if t_prev == 0 {
            k_new_col.clone()
        } else {
            let k_cross_prev = k_cross.slice(s![.., ..t_prev]);
            &k_new_col - &k_cross_prev.dot(&w)
        };
        sigma2 = &sigma2 - &(&g_vec * &g_vec / s_val);
        k_cross.slice_mut(s![.., t_prev]).assign(&k_new_col);

        selected_idx.push(idx_t);
        available[idx_t] = false;

        if eta > 0.0 && bar_sigma2 <= threshold_sq {
            break;
        }
    }

    let t_final = t0 + selected_idx.len();
    let result = GreedyResult {
        selected_idx,
        g: g_buf.slice(s![..t_final, ..t_final]).to_owned(),
        k_cross: k_cross.slice(s![.., ..t_final]).to_owned(),
        sigma2_final: sigma2,
        bar_sigma2_trace,
    };
    (result, sigma2_trace)
}
