//! The generic sweep -- Rust port of `physics_prefix_and_forks`,
//! `log_checkpoints`, and `pick_fork_ms` in `scripts/gridsearch_convergence.py`.
//! Written once, generic over `Case` (see `cases.rs`'s doc for why), so it
//! runs unchanged for all four cases -- exactly mirroring how
//! `pikspy.greedy.greedy_piks` itself never assumed a dimension.
//!
//! # Pipelined forks (differs from the Python original)
//!
//! The Python script runs the WHOLE physics phase, keeping one frozen snapshot
//! (`G`, cross-Gram, physics targets, warm-started variance) per fork budget
//! alive in a dict, and only then dispatches the forks. That has two costs at
//! the sizes this crate targets:
//!
//! - **Memory**: every fork's snapshot is alive simultaneously. A snapshot at
//!   physics budget `m` costs `O(m^2 + |X| m)` doubles, so with many forks and
//!   a large `t_physics_max` the *sum* dominates the run (tens of GB for a
//!   `--size EXTRA` config with ~30 forks).
//! - **Time**: a long opening stretch where only the (sequential) physics phase
//!   works and every other core idles, followed by a burst of fork work.
//!
//! Here a fork is instead dispatched **as soon as its own physics checkpoint is
//! reached**, with its snapshot *moved into* the task -- so the snapshot is
//! dropped the moment that branch finishes, and the branch's work overlaps the
//! remaining physics checkpoints instead of waiting for them. Results stream out
//! through a [`SweepSink`] as they are produced, so a driver can append each
//! branch to its CSV immediately (see `cli::CsvSink`) rather than buffering the
//! whole run.
//!
//! Peak memory therefore drops from "every snapshot at once" to "snapshots of
//! the branches still in flight":
//! - `fork_jobs <= 1`: each fork runs inline, right after its checkpoint, so at
//!   most **one** snapshot is alive at a time -- the strictest bound available.
//! - `fork_jobs > 1`: snapshots of dispatched-but-unfinished branches are alive.
//!   In practice this stays small: physics checkpoints cost `O(k^3)` and so grow
//!   rapidly, while the branches (bounded by `t_fork_total`/`t_values_max`) are a
//!   fraction of the total work -- and the *largest* snapshots are created last,
//!   with the longest, most expensive physics checkpoints still to come for them
//!   to finish under. This is paced, not hard-bounded; `--fork-jobs 1` is the
//!   fallback if a machine is truly memory-starved.
//!
//! Every trajectory is still evaluated with ONE independent `greedy_piks` call
//! per log-spaced checkpoint (see `gridsearch_convergence.py`'s module docstring
//! for why), never a chain of single-step warm starts.

use ndarray::{s, Array1, Array2};
use rayon::Scope;

use crate::cases::Case;
use crate::greedy::{greedy_piks, quadratic_form_sigma2};
use crate::rng::Rng;

/// n log-spaced integer checkpoints in `[1, t_max]` (deduplicated), matches
/// `log_checkpoints`.
pub fn log_checkpoints(t_max: usize, n: usize) -> Vec<usize> {
    if t_max < 1 {
        return vec![];
    }
    let n = n.min(t_max);
    if n == 0 {
        return vec![];
    }
    let log_max = (t_max as f64).log10();
    let mut cks: Vec<usize> = (0..n)
        .map(|i| {
            let frac = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
            (10f64.powf(frac * log_max)).round() as usize
        })
        .collect();
    cks.sort_unstable();
    cks.dedup();
    cks.into_iter().filter(|&c| c >= 1).collect()
}

/// A small representative subset of the physics checkpoints (plus `m=0`) to
/// use as fork trajectories, matches `pick_fork_ms`.
pub fn pick_fork_ms(phys_ckpts: &[usize], n_forks: usize) -> Vec<usize> {
    if phys_ckpts.is_empty() {
        return vec![0];
    }
    let last = (phys_ckpts.len() - 1) as f64;
    let num = n_forks.saturating_sub(1);
    let mut idx: Vec<usize> = if num == 0 {
        vec![]
    } else if num == 1 {
        vec![0]
    } else {
        (0..num).map(|i| ((i as f64 / (num - 1) as f64) * last).round() as usize).collect()
    };
    idx.sort_unstable();
    idx.dedup();
    let mut out = vec![0usize];
    out.extend(idx.iter().map(|&i| phys_ckpts[i]));
    out
}

fn max_abs(a: &Array1<f64>) -> f64 {
    a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

/// How long each fork's own Phase-II (value) run gets to go, in one of two
/// mutually exclusive modes:
///
/// - `Total(t_fork_total)`: the ORIGINAL behaviour -- every fork shares the
///   same global stopping point `t_fork_total`, so a fork anchored at a
///   larger physics budget `m` gets a *shorter* value-phase run
///   (`t_fork_total - m` steps): all branches end at the same place.
/// - `PerFork(t_values_max)`: every fork gets the SAME value-phase length
///   `t_values_max` regardless of its own `m`, so branches end at different
///   global steps (`m + t_values_max`) -- useful for comparing forks'
///   Phase-II decay curves on equal footing (same amount of value-phase
///   work each), independent of how much physics budget they were anchored
///   at.
#[derive(Clone, Copy, Debug)]
pub enum ForkBudget {
    Total(usize),
    PerFork(usize),
}

impl ForkBudget {
    /// Number of value-phase steps available to a fork anchored at physics
    /// budget `m` (0 if the fork should be skipped entirely). Public so the
    /// grid-free sweep (`sweep_free`) resolves fork budgets the same way.
    pub fn n_val_max(&self, m: usize) -> usize {
        match *self {
            ForkBudget::Total(t_fork_total) => t_fork_total.saturating_sub(m),
            ForkBudget::PerFork(t_values_max) => t_values_max,
        }
    }
}

pub struct PhysicsPrefix {
    pub steps: Vec<i64>,
    pub sigma_d: Vec<f64>,
    pub sigma_v: Vec<f64>,
    pub error: Vec<f64>,
}

pub struct ForkSeries {
    pub m: i64,
    pub steps: Vec<i64>,
    pub sigma_v: Vec<f64>,
    pub error: Vec<f64>,
}

pub struct SweepResult {
    pub physics_prefix: PhysicsPrefix,
    /// Sorted by `m`, ascending (see `physics_prefix_and_forks`'s doc on why --
    /// forks may complete out of order under `fork_jobs > 1`).
    pub forks: Vec<ForkSeries>,
}

/// Where the sweep streams its results as they are produced.
///
/// The sweep calls `prefix_point` for each physics checkpoint the moment it is
/// computed, and `fork` for each branch the moment it finishes. Two guarantees
/// a sink can rely on:
///
/// - **Prefix-before-branch**: a fork anchored at budget `m` is only dispatched
///   *after* `prefix_point` has been called for `m`, so by the time its `fork`
///   arrives, the physics prefix is already present up to its anchor.
/// - **Branch atomicity**: each `fork` call carries one complete branch.
///
/// Branches arrive in *completion* order (not `m` order) when `fork_jobs > 1`,
/// and interleave with prefix points. Implementations must therefore not assume
/// a global ordering -- see `cli::CsvSink` (which just appends, since the CSV
/// keys every row by its series) and `CollectSink` (which sorts at the end).
/// `Sync` because branches are reported from rayon worker threads.
pub trait SweepSink: Sync {
    fn prefix_point(&self, step: i64, sigma_d: f64, sigma_v: f64, error: f64);
    fn fork(&self, fork: ForkSeries);
}

/// Run `f` on the rayon scope when `parallel`, else inline on the caller.
///
/// Inline is not merely "parallelism off": it is what makes `fork_jobs <= 1`
/// hold only ONE snapshot at a time, since the branch (and the drop of the
/// snapshot it owns) completes before the physics loop advances.
fn dispatch<'scope, F>(scope: &Scope<'scope>, parallel: bool, f: F)
where
    F: FnOnce() + Send + 'scope,
{
    if parallel {
        scope.spawn(move |_| f());
    } else {
        f();
    }
}

/// Streaming core of the sweep: Phase I sequentially, dispatching each fork's
/// Phase II the moment its anchor checkpoint is reached (see the module doc for
/// the memory/latency reasoning), reporting everything through `sink`.
///
/// Two *different* uncertainty quantities matter here, and conflating them
/// (an earlier version of the Python script did) makes forks look like they
/// don't connect to the physics-only curve:
///   - `sigma_D`: physics-pool uncertainty -- meaningful only during Phase I,
///     tracked for the standalone Phase-I plot.
///   - `sigma_V`: `sup_a sigma_V(a)` over the *value* pool given the state so
///     far -- this is what matches across the phase boundary, which is why
///     forks connect to the prefix curve with no spike.
///
/// `run_seed` (for `--n-runs` averaging): when `Some`, two random pool indices
/// are drawn from it ONCE, up front -- one over the physics pool, one over the
/// value pool -- and passed as `first_idx` to every `greedy_piks` call of this
/// sweep. The draw must live HERE and not inside `greedy_piks`: each checkpoint
/// is an independent re-run from step 1 (module doc), and the `k=10` curve is a
/// prefix of the `k=100` curve only because every call selects identically.
/// A per-call draw would make each checkpoint start somewhere else, turning the
/// plotted "trajectory" into a zig-zag mixture of distinct runs. The value-pool
/// index only ever bites in the m=0 (cold-start) fork -- `first_idx` is inert on
/// warm starts, so passing it to the m>0 forks is harmless (their first pick is
/// a genuine argmax over a physics-shaped variance, which must not be forced).
/// `None` reproduces the historical deterministic index-0 behaviour exactly.
#[allow(clippy::too_many_arguments)]
pub fn physics_prefix_and_forks_streaming<C: Case + Sync, S: SweepSink>(
    case: &C,
    t_physics_max: usize,
    fork_budget: ForkBudget,
    n_ckpt: usize,
    n_forks: usize,
    fork_jobs: usize,
    run_seed: Option<u64>,
    sink: &S,
) where
    C::Point: Send + Sync,
{
    let eval_grid: Vec<C::Point> = case.eval_grid().to_vec();
    let target_grid = case.target_val(&eval_grid);
    let n_phys_pool = case.z_pool().len();
    let n_val_pool = case.x_pool().len();

    // Both first indices come from the SAME seed, drawn once (see the doc
    // above): consecutive SplitMix64 outputs are decorrelated by design.
    let (first_phys_idx, first_val_idx) = match run_seed {
        Some(seed) => {
            let mut rng = Rng::new(seed);
            (Some(rng.next_below(n_phys_pool)), Some(rng.next_below(n_val_pool)))
        }
        None => (None, None),
    };

    let phys_ckpts = log_checkpoints(t_physics_max, n_ckpt);
    let fork_ms = pick_fork_ms(&phys_ckpts, n_forks);
    let parallel = fork_jobs > 1;
    // Computed once: O(n) and identical across every checkpoint below (the
    // pool/operator never change mid-sweep), so hoisting out of the loop
    // avoids recomputing it once per checkpoint on top of each checkpoint's
    // own O(k^2)-O(k^3) cost.
    let physics_diag_col = case.physics_diag_col();

    rayon::scope(|scope| {
        // ---- m=0: needs nothing from Phase I, so it is reported and dispatched
        // up front (its branch runs while the physics phase gets going).
        if fork_ms.contains(&0) {
            // k=0 (no data at all): sigma is exactly the prior diagonal and the
            // "prediction" is 0 everywhere -- included so the physics-only-prefix
            // curve (and the standalone sigma_D plot) starts from the true prior,
            // not from whatever the first log-spaced checkpoint happens to be.
            let sigma_v_0 = case.value_diag().sqrt();
            let error_0 = max_abs(&target_grid);
            let sigma_d_0 = physics_diag_col.iter().cloned().fold(f64::NEG_INFINITY, f64::max).sqrt();
            sink.prefix_point(0, sigma_d_0, sigma_v_0, error_0);

            let n_val_max = fork_budget.n_val_max(0);
            if n_val_max >= 1 {
                let eval_grid = &eval_grid;
                let target_grid = &target_grid;
                dispatch(scope, parallel, move || {
                    // The m=0 (plain KRR) fork has no warm start: empty G/cross,
                    // and `sigma2_init=None` so greedy_piks starts from the prior
                    // diagonal rather than a precomputed array -- which also makes
                    // it the one fork whose first value pick is a cold-start tie,
                    // i.e. where `first_val_idx` actually bites.
                    let g0 = Array2::<f64>::zeros((0, 0));
                    let cross0 = Array2::<f64>::zeros((eval_grid.len(), 0));
                    let y0 = Array1::<f64>::zeros(0);
                    let fk = run_one_fork(
                        case, 0, &g0, &cross0, &y0, None, first_val_idx, sigma_v_0, error_0,
                        n_val_max, n_ckpt, n_val_pool, eval_grid, target_grid,
                    );
                    sink.fork(fk);
                });
            }
        }

        // ---- Phase I, checkpoint by checkpoint ----
        for &k in &phys_ckpts {
            // Same `first_phys_idx` for EVERY checkpoint call, so the
            // checkpoints stay nested prefixes of one trajectory (fn doc).
            let (result, _trace) = greedy_piks(
                n_phys_pool,
                &physics_diag_col,
                |idx| case.physics_col(idx),
                case.lam(),
                0.0,
                1.0,
                k,
                None,
                None,
                first_phys_idx,
                false,
            );
            let z_sel: Vec<C::Point> = result.selected_idx.iter().map(|&i| case.z_pool()[i]).collect();
            let sigma_d = result.bar_sigma2_trace.last().copied().unwrap_or(0.0).sqrt();
            let cross_grid = case.cross_gram(&eval_grid, &z_sel);
            // Full value-pool variance array (not just its max): max -> prefix
            // sigma_V, and the array itself is the warm-started sigma2 a fork off
            // this checkpoint needs -- handed to the branch below to avoid
            // recomputing cross_grid @ result.g once per fork checkpoint.
            let sigma_v_arr = quadratic_form_sigma2(case.value_diag(), &cross_grid, &result.g);
            let sigma_v = sigma_v_arr.iter().cloned().fold(f64::NEG_INFINITY, f64::max).sqrt();
            let y_phys = case.target_phys_scaled(&z_sel);
            let c_phys = result.g.dot(&y_phys);
            let u_pred = cross_grid.dot(&c_phys);
            let err = max_abs(&(&u_pred - &target_grid));

            // Reported BEFORE the branch is dispatched, so the prefix is always
            // on record up to this fork's anchor (see `SweepSink`'s contract).
            sink.prefix_point(k as i64, sigma_d, sigma_v, err);

            if !fork_ms.contains(&k) {
                continue; // not an anchor: G/cross/... drop here, as before
            }
            let n_val_max = fork_budget.n_val_max(k);
            if n_val_max < 1 {
                continue;
            }
            // The snapshot is MOVED into the branch: nothing outside this task
            // holds it, so it is freed as soon as the branch is done -- the whole
            // point of dispatching here rather than after the loop.
            let g0 = result.g;
            let cross0 = cross_grid;
            let sigma2_init = sigma_v_arr;
            let eval_grid = &eval_grid;
            let target_grid = &target_grid;
            dispatch(scope, parallel, move || {
                let fk = run_one_fork(
                    case,
                    k,
                    &g0,
                    &cross0,
                    &y_phys,
                    Some(&sigma2_init),
                    first_val_idx, // inert here (warm start) -- see fn doc
                    sigma_v,
                    err,
                    n_val_max,
                    n_ckpt,
                    n_val_pool,
                    eval_grid,
                    target_grid,
                );
                sink.fork(fk);
                // g0 / cross0 / sigma2_init / y_phys dropped here.
            });
        }
    });
}

/// Buffers a streamed sweep back into a `SweepResult` (the batch API below).
struct CollectSink {
    prefix: std::sync::Mutex<PhysicsPrefix>,
    forks: std::sync::Mutex<Vec<ForkSeries>>,
}

impl SweepSink for CollectSink {
    fn prefix_point(&self, step: i64, sigma_d: f64, sigma_v: f64, error: f64) {
        let mut p = self.prefix.lock().unwrap();
        p.steps.push(step);
        p.sigma_d.push(sigma_d);
        p.sigma_v.push(sigma_v);
        p.error.push(error);
    }
    fn fork(&self, fork: ForkSeries) {
        self.forks.lock().unwrap().push(fork);
    }
}

/// Batch API: run the sweep and return the whole `SweepResult` at once.
///
/// Thin wrapper over `physics_prefix_and_forks_streaming` that buffers
/// everything, for callers that want the result in memory rather than streamed
/// (the fixture tests, and anything comparing against the Python reference).
/// Forks are re-sorted by `m` so the output is deterministic regardless of which
/// branch happens to finish first under `fork_jobs > 1`. A long/large run should
/// prefer the streaming form -- buffering forfeits the incremental CSV and, since
/// nothing is written until the end, the early release of finished branches'
/// memory is the streaming path's own doing (this wrapper keeps only the small
/// result series, not the snapshots).
pub fn physics_prefix_and_forks<C: Case + Sync>(
    case: &C,
    t_physics_max: usize,
    fork_budget: ForkBudget,
    n_ckpt: usize,
    n_forks: usize,
    fork_jobs: usize,
) -> SweepResult
where
    C::Point: Send + Sync,
{
    let sink = CollectSink {
        prefix: std::sync::Mutex::new(PhysicsPrefix { steps: vec![], sigma_d: vec![], sigma_v: vec![], error: vec![] }),
        forks: std::sync::Mutex::new(vec![]),
    };
    // run_seed=None: the batch API keeps the historical deterministic start
    // (index 0), which is what the fixture tests pin against the Python
    // reference.
    physics_prefix_and_forks_streaming(case, t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, None, &sink);
    let mut forks = sink.forks.into_inner().unwrap();
    forks.sort_by_key(|f| f.m);
    SweepResult { physics_prefix: sink.prefix.into_inner().unwrap(), forks }
}

#[allow(clippy::too_many_arguments)]
fn run_one_fork<C: Case>(
    case: &C,
    m: usize,
    g0: &Array2<f64>,
    cross0: &Array2<f64>,
    y_phys_m: &Array1<f64>,
    sigma2_init: Option<&Array1<f64>>,
    first_idx: Option<usize>,
    sigma_v_m: f64,
    error_m: f64,
    n_val_max: usize,
    n_ckpt: usize,
    n_val_pool: usize,
    eval_grid: &[C::Point],
    target_grid: &Array1<f64>,
) -> ForkSeries {
    let n_phys = y_phys_m.len();
    let val_ckpts = log_checkpoints(n_val_max, n_ckpt);

    // Anchored at the fork's own physics-only starting point (fixes a real gap:
    // log_checkpoints starts at t=1 at the smallest, so a fork's *plotted* first
    // point would land at global step m+t_min, not m -- visually a large jump on
    // a log x-axis for small m, easily mistaken for forks not connecting).
    let mut f_steps = vec![m as i64];
    let mut f_sigmas = vec![sigma_v_m];
    let mut f_errors = vec![error_m];

    // value_diag is always a true scalar (the value/KRR kernel is never
    // differentiated, so it never varies by physics operator), unlike
    // physics_diag_col above -- broadcast once, outside the checkpoint loop.
    let value_diag_col = Array1::from_elem(n_val_pool, case.value_diag());
    for &t in &val_ckpts {
        // Same `first_idx` for every checkpoint call of this fork (only bites
        // when the warm start is empty, i.e. the m=0 fork) -- see the
        // prefix-invariant note on `physics_prefix_and_forks_streaming`.
        let (result, _trace) = greedy_piks(
            n_val_pool,
            &value_diag_col,
            |idx| case.value_col(idx),
            case.lam(),
            0.0,
            1.0,
            t,
            Some((g0, cross0)),
            sigma2_init,
            first_idx,
            false,
        );
        let x_sel: Vec<C::Point> = result.selected_idx.iter().map(|&i| case.x_pool()[i]).collect();
        let sigma_v = result.bar_sigma2_trace.last().copied().unwrap_or(0.0).sqrt();
        let cross_grid_val = case.value_gram(eval_grid, &x_sel);
        let y_val = case.target_val(&x_sel);
        let mut y_full = Array1::<f64>::zeros(n_phys + y_val.len());
        y_full.slice_mut(s![..n_phys]).assign(y_phys_m);
        y_full.slice_mut(s![n_phys..]).assign(&y_val);
        let c = result.g.dot(&y_full);
        let c_phys = c.slice(s![..n_phys]).to_owned();
        let c_val = c.slice(s![n_phys..]).to_owned();
        let u_pred_phys = if n_phys > 0 { cross0.dot(&c_phys) } else { Array1::zeros(eval_grid.len()) };
        let u_pred = &u_pred_phys + &cross_grid_val.dot(&c_val);
        let err = max_abs(&(&u_pred - target_grid));

        f_steps.push((m + t) as i64);
        f_sigmas.push(sigma_v);
        f_errors.push(err);
    }

    ForkSeries { m: m as i64, steps: f_steps, sigma_v: f_sigmas, error: f_errors }
}
