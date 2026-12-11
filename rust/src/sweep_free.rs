//! Grid-free analog of `sweep::physics_prefix_and_forks`, for the 2D flat case
//! only (`Case2D`, `D = -Δ`). Same two-phase forking construction and same
//! `SweepResult`/`convergence.csv` output as the pool sweep -- the ONLY
//! difference is that each greedy step's point is chosen by continuous Newton
//! maximisation (`greedy_free::GreedyFree2D`) instead of a pool argmax.
//!
//! `Case2D` is still reused wholesale for everything that isn't the selection:
//! the target functions (`target_val`/`target_phys_scaled`) and the kernel
//! blocks (`cross_gram`/`value_gram`) used to evaluate the *true error* of the
//! fitted estimator on an evaluation grid. That eval grid (`Case2D::eval_grid`,
//! sized by `n_side_eval`) is a pure diagnostic here -- it plays no part in the
//! selection, unlike in the pool sweep where it *is* the candidate pool.
//!
//! sigma_D / sigma_V are exactly the quantities of `sweep.rs` (see its doc):
//! sigma_D is the physics-pool selection uncertainty (here, the max returned by
//! the physics Newton step); sigma_V is the value-pool sup uncertainty, which
//! grid-free reads off as a *second* Newton maximisation (over value
//! representers) of the current state -- the continuous analog of `sup_a` over
//! the value pool. Both remain a free by-product of selection; only the true
//! error needs the eval grid and an explicit fit.

use std::collections::{HashMap, HashSet};

use ndarray::{Array1, Array2};

use crate::cases::{Case, Case2D};
use crate::greedy_free::{GreedyFree2D, Rep};
use crate::kernel::Point2;
use crate::sweep::{log_checkpoints, pick_fork_ms, ForkBudget, ForkSeries, PhysicsPrefix, SweepResult};

fn max_abs(a: &Array1<f64>) -> f64 {
    a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

/// Frozen physics-phase state a fork branches from (grid-free counterpart of
/// `sweep::Snapshot`): the `(m,m)` inverse, the `m` selected physics points,
/// and their scaled physics targets.
struct Snapshot {
    g: Array2<f64>,
    phys_points: Vec<Point2>,
    y_phys: Array1<f64>,
}

/// Newton-optimiser budget for the grid-free sweep (how hard each continuous
/// argmax tries). Bundled so the sweep and its CLI pass one value around.
#[derive(Clone, Copy)]
pub struct NewtonOpts {
    pub restarts: usize,
    pub newton_iters: usize,
    pub seed: u64,
}

/// Grid-free port of `physics_prefix_and_forks` for `Case2D`. Runs the physics
/// phase once (Newton, sequential), snapshotting at each fork budget, then each
/// value-phase fork (Newton, warm-started from its snapshot). Produces the same
/// `SweepResult` shape the pool sweep does, so `cli::write_csv` /
/// `scripts/plot_from_csv.py` handle it identically.
#[allow(clippy::too_many_arguments)]
pub fn physics_prefix_and_forks_2d_free(
    ell: f64,
    lam: f64,
    n_side_eval: usize,
    t_physics_max: usize,
    fork_budget: ForkBudget,
    n_ckpt: usize,
    n_forks: usize,
    opts: NewtonOpts,
) -> SweepResult {
    let case = Case2D::new(ell, lam, n_side_eval);
    let omega = case.omega();
    let physics_diag = case.physics_diag();
    let value_diag = case.value_diag();
    let eval_grid: Vec<Point2> = case.eval_grid().to_vec();
    let target_grid = case.target_val(&eval_grid);

    let phys_ckpts = log_checkpoints(t_physics_max, n_ckpt);
    let phys_ckpt_set: HashSet<usize> = phys_ckpts.iter().copied().collect();
    let fork_ms = pick_fork_ms(&phys_ckpts, n_forks);
    let fork_ms_set: HashSet<usize> = fork_ms.iter().copied().collect();

    let mut steps: Vec<i64> = vec![];
    let mut sigma_ds: Vec<f64> = vec![];
    let mut sigma_vs: Vec<f64> = vec![];
    let mut errors: Vec<f64> = vec![];
    let mut snapshots: HashMap<usize, Snapshot> = HashMap::new();

    // m=0 point (no data): prior uncertainties, zero prediction. Mirrors the
    // pool sweep's explicit step-0 push.
    if fork_ms_set.contains(&0) {
        steps.push(0);
        sigma_ds.push(physics_diag.sqrt());
        sigma_vs.push(value_diag.sqrt());
        errors.push(max_abs(&target_grid));
    }

    // ---- Phase I: one incremental physics run, recorded at checkpoints ----
    let mut greedy = GreedyFree2D::new(ell, lam, omega, -1.0, 1.0, opts.restarts, opts.newton_iters, opts.seed);
    for j in 1..=t_physics_max {
        let (_pt, bar_sigma2) = greedy.select_next(Rep::Physics, physics_diag, j as u64);
        if !phys_ckpt_set.contains(&j) {
            continue;
        }
        let z_sel = greedy.anchors().to_vec();
        let sigma_d = bar_sigma2.sqrt();
        // sigma_V: continuous sup of the VALUE-pool uncertainty given the
        // physics-only state so far (a second Newton maximisation).
        let (_pv, sv_max) = greedy.max_sigma2(Rep::Value, value_diag, (j as u64) ^ 0x5555_5555_5555_5555);
        let sigma_v = sv_max.sqrt();
        // True error of the physics-only fit on the eval grid.
        let y_phys = case.target_phys_scaled(&z_sel);
        let c_phys = greedy.gram_inverse().dot(&y_phys);
        let u_pred = case.cross_gram(&eval_grid, &z_sel).dot(&c_phys);
        let err = max_abs(&(&u_pred - &target_grid));

        steps.push(j as i64);
        sigma_ds.push(sigma_d);
        sigma_vs.push(sigma_v);
        errors.push(err);

        if fork_ms_set.contains(&j) {
            snapshots.insert(j, Snapshot { g: greedy.gram_inverse().clone(), phys_points: z_sel, y_phys });
        }
    }

    // step -> (sigma_V, error), to anchor each fork exactly at its own
    // physics-only starting point (same fix as the pool sweep).
    let prefix_at_step: HashMap<usize, (f64, f64)> =
        steps.iter().zip(sigma_vs.iter()).zip(errors.iter()).map(|((&s, &sv), &e)| (s as usize, (sv, e))).collect();

    // ---- Phase II: one value fork per budget m ----
    let mut forks: Vec<ForkSeries> = vec![];
    for &m in &fork_ms {
        let n_val_max = fork_budget.n_val_max(m);
        if n_val_max < 1 {
            continue;
        }
        let &(sigma_v_m, error_m) = prefix_at_step.get(&m).expect("prefix must exist for every fork m");

        // Warm start (m>0) from the frozen physics snapshot, or a fresh value
        // phase (m=0, plain KRR). `y_phys` carries the physics targets used in
        // the joint fit below.
        let (mut fork_greedy, y_phys): (GreedyFree2D, Array1<f64>) = if m == 0 {
            (
                GreedyFree2D::new(ell, lam, omega, -1.0, 1.0, opts.restarts, opts.newton_iters, opts.seed ^ 0xF0F0),
                Array1::zeros(0),
            )
        } else {
            let snap = snapshots.get(&m).expect("snapshot must exist for every fork m>0");
            (
                GreedyFree2D::warm_from_physics(
                    ell,
                    lam,
                    omega,
                    -1.0,
                    1.0,
                    opts.restarts,
                    opts.newton_iters,
                    opts.seed ^ ((m as u64) << 20),
                    snap.g.clone(),
                    snap.phys_points.clone(),
                ),
                snap.y_phys.clone(),
            )
        };
        let z_sel: Vec<Point2> = if m == 0 { vec![] } else { snapshots[&m].phys_points.clone() };
        let n_phys = m; // number of physics anchors carried into this fork

        let val_ckpts = log_checkpoints(n_val_max, n_ckpt);
        let val_ckpt_set: HashSet<usize> = val_ckpts.iter().copied().collect();

        let mut f_steps: Vec<i64> = vec![m as i64];
        let mut f_sigmas: Vec<f64> = vec![sigma_v_m];
        let mut f_errors: Vec<f64> = vec![error_m];

        for t in 1..=n_val_max {
            let (_pt, bar_sigma2) = fork_greedy.select_next(Rep::Value, value_diag, ((m as u64) << 24) ^ (t as u64));
            if !val_ckpt_set.contains(&t) {
                continue;
            }
            let sigma_v = bar_sigma2.sqrt();
            // Joint (physics + value) fit, evaluated on the eval grid.
            let x_sel: Vec<Point2> = fork_greedy.anchors()[n_phys..].to_vec();
            let y_val = case.target_val(&x_sel);
            let mut y_full = Array1::<f64>::zeros(n_phys + y_val.len());
            y_full.slice_mut(ndarray::s![..n_phys]).assign(&y_phys);
            y_full.slice_mut(ndarray::s![n_phys..]).assign(&y_val);
            let c = fork_greedy.gram_inverse().dot(&y_full);
            let c_phys = c.slice(ndarray::s![..n_phys]).to_owned();
            let c_val = c.slice(ndarray::s![n_phys..]).to_owned();
            let u_pred_phys = if n_phys > 0 {
                case.cross_gram(&eval_grid, &z_sel).dot(&c_phys)
            } else {
                Array1::zeros(eval_grid.len())
            };
            let u_pred = &u_pred_phys + &case.value_gram(&eval_grid, &x_sel).dot(&c_val);
            let err = max_abs(&(&u_pred - &target_grid));

            f_steps.push((m + t) as i64);
            f_sigmas.push(sigma_v);
            f_errors.push(err);
        }

        forks.push(ForkSeries { m: m as i64, steps: f_steps, sigma_v: f_sigmas, error: f_errors });
    }
    forks.sort_by_key(|f| f.m);

    SweepResult {
        physics_prefix: PhysicsPrefix { steps, sigma_d: sigma_ds, sigma_v: sigma_vs, error: errors },
        forks,
    }
}
