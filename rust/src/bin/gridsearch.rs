//! Rust port of `scripts/gridsearch_convergence.py`'s CLI driver -- same grid
//! sweep, same 4 cases (2D_torus expands into `2D_torus_partial`/`_full`,
//! each of which can also be selected on its own -- see `--cases`'s doc),
//! same `convergence.csv` format, using the `piks` crate under `rust/` for
//! the actual computation (see that crate's module docs for what's ported
//! and how each piece was verified against the Python source).
//!
//! Deliberately NOT ported: PNG plotting (`save_plot`/`phase1_sigma_D.png`/
//! `saturation_and_decay.png`) -- the compute-heavy part worth porting for
//! speed is the greedy sweep, not matplotlib; `convergence.csv` has
//! everything needed to reproduce those plots from Python or any other tool
//! against this script's own output.
//!
//! Unlike the Python original, the sweep here is **pipelined and streamed**
//! (see `piks::sweep`'s module doc for the full reasoning): a fork is
//! dispatched as soon as its own physics checkpoint is reached rather than
//! after the whole physics phase, and each finished branch is appended to
//! `convergence.csv` immediately (via `piks::cli::CsvSink`) instead of the run
//! being buffered and written once at the end. Two consequences worth knowing:
//!
//! - Each branch's frozen physics snapshot (`G`, cross-Gram, ..., `O(m^2+|X|m)`
//!   doubles) is dropped the moment that branch finishes, instead of every
//!   snapshot living until the end -- the difference between tens of GB and a
//!   few for a large `--size EXTRA` config with many forks.
//! - The CSV's rows come out interleaved, with branches in completion order.
//!   That is expected: every row carries its `series` key, and
//!   `scripts/plot_from_csv.py` groups by series (and sorts by step), so a
//!   streamed file plots exactly like a batch one. A run in progress writes to
//!   `convergence.csv.partial`, promoted to `convergence.csv` on completion, so
//!   `--resume` never mistakes a truncated file for a finished config.
//!
//! Parallelism is simpler here than in the Python version, and deliberately
//! collapsed into a single `--jobs` flag rather than Python's separate
//! `--n-jobs` (grid level) / `--fork-jobs` (single-config level): Rust has no
//! GIL and `cases::Case` values aren't the unpicklable closures Python's
//! `cfg` dicts are, so both the grid dispatch below and the fork dispatch
//! inside `piks::sweep::physics_prefix_and_forks` use the SAME rayon global
//! thread pool (`rayon::ThreadPoolBuilder::build_global`, sized once here)
//! via ordinary shared-memory work-stealing. Nested `par_iter` calls don't
//! spawn new OS threads or compete for cores the way N independent Python
//! process pools (each with its own BLAS thread count to pin) would -- ndarray
//! is also not linked against a BLAS backend here (see rust/Cargo.toml), so
//! there is no second, hidden layer of threading to worry about oversubscribing
//! in the first place. Fork-level splitting is still only enabled when the
//! grid alone has fewer ready configs than `jobs` (see the `fork_jobs`
//! computation in `main` below) -- ready configs already keep every thread
//! busy via work-stealing on their own, so splitting their forks too would
//! just add task-management overhead for no gain.
//!
//! Usage
//! -----
//!     cargo run --release --bin gridsearch -- --size SMALL             # smoke test
//!     cargo run --release --bin gridsearch -- --size MEDIUM --jobs -1  # laptop-scale, all cores
//!     cargo run --release --bin gridsearch -- --size EXTRA --jobs -1   # ~2x BIG, dedicated machine only
//!     cargo run --release --bin gridsearch -- --cases 2D --ell-values 1.0 --lam-values 1e-3 --jobs -1
//!         # one huge config, all cores across BOTH the (trivial, 1-item) grid and its forks

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;

use piks::cases::{Case1D, Case1DTorus, Case2D, Case2DDisk, Case2DTorus, DiskOperator, Operator2D};
use piks::cli::{
    case_family, case_variants, case_variants_disk, config_dir, default_ell_values, log_outcome,
    num_cpus_fallback, run_stem, sizes_for, AverageMode, AvgCoordinator, CsvSink, RunOutcome, Size,
    Sizes, TeeSink, DEFAULT_LAM_VALUES,
};
use piks::sweep::{physics_prefix_and_forks_streaming, ForkBudget};

/// Golden-ratio mixing constant, same one `rng`/`greedy_free` use to
/// decorrelate related seed streams.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Parser)]
#[command(about = "Rust port of scripts/gridsearch_convergence.py")]
struct Args {
    /// Which cases to sweep. `2D_torus` expands into two output labels,
    /// `2D_torus_partial` and `2D_torus_full` (partial vs. full Laplacian,
    /// see `cases::Case2DTorus`), run together. Unlike the Python driver,
    /// each operator can also be selected on its own -- pass
    /// `--cases 2D_torus_partial` (or `_full`) to run only that one, e.g. to
    /// halve the cost of a `--size EXTRA` run when only one operator is
    /// needed.
    #[arg(long, num_args = 1.., default_values = ["1D", "1D_torus", "2D", "2D_torus"])]
    cases: Vec<String>,
    /// Override ell grid for ALL selected cases (default: per-case DEFAULT_ELL_VALUES).
    #[arg(long, num_args = 1..)]
    ell_values: Option<Vec<f64>>,
    /// Override the lambda (ridge) grid for ALL selected cases (default: DEFAULT_LAM_VALUES).
    #[arg(long, num_args = 1..)]
    lam_values: Option<Vec<f64>>,
    /// Number of log-spaced checkpoints recorded per trajectory (physics
    /// prefix and each fork) -- more gives a denser convergence.csv, not a
    /// more accurate one (see log_checkpoints).
    #[arg(long, default_value_t = 25)]
    n_ckpt: usize,
    /// Number of physics-budget forks per config, including m=0 (plain
    /// KRR). Picked evenly (log-spaced) across the physics checkpoints by
    /// pick_fork_ms.
    #[arg(long, default_value_t = 4)]
    n_forks: usize,
    /// Fix the physics-phase budget directly, taking priority over the
    /// size preset's `t_physics_max` (--size) whenever set. Only this one
    /// value is overridden -- pool size (`n`) and the fork budget
    /// (t_fork_total / --t-values-max) still come from the size preset
    /// unless separately overridden. Leave unset to use the preset as-is.
    #[arg(long)]
    t_physics_max: Option<usize>,
    /// Fix each fork's OWN value-phase length instead of a shared global
    /// stopping point: when set, every fork runs exactly this many
    /// value-phase steps, regardless of its own physics budget `m`, so
    /// forks end at different global steps (`m + t_values_max`) rather than
    /// all stopping at the same place. Overrides the size preset's
    /// `t_fork_total` (--size) when set; leave unset to keep the original
    /// shared-stopping-point behaviour.
    #[arg(long)]
    t_values_max: Option<usize>,
    /// Number of independent runs of EACH config. The first greedy pick of a
    /// cold start is an exact tie (stationary kernel: every pool point has the
    /// same prior sigma^2 -- see `greedy_piks`'s `first_idx` doc), so each run
    /// draws a different, equally optimal first index and the L trajectories
    /// are averaged per (series, step) into `convergence.csv` (rebuilt
    /// incrementally from the on-disk files as runs progress), with the
    /// individual runs kept as `convergence-<l>.csv`. 1 (the default) keeps
    /// the historical deterministic single run and plain file layout, with no
    /// randomisation at all.
    #[arg(long, default_value_t = 1)]
    n_runs: usize,
    /// Base PRNG seed for --n-runs' randomised first indices (run `l` draws
    /// from `seed ^ l*golden`); a whole batch is reproducible from it.
    /// Unused when --n-runs is 1.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Averaging mode(s) for the --n-runs aggregate: geometric (exp of the
    /// mean log -- faithful for power-law decays on log-log plots, where the
    /// average curve's fitted slope should equal the average of the runs'
    /// slopes) and/or arithmetic (plain sum/L). The FIRST listed gets the
    /// canonical `convergence.csv` name (what plot_from_csv.py picks up);
    /// each additional one is written as `convergence-<mode>.csv`. Both come
    /// from the same single pass over the run files, so asking for both is
    /// free. Ignored when --n-runs is 1.
    #[arg(long, value_enum, num_args = 1.., default_values = ["geometric"])]
    average_mode: Vec<AverageMode>,
    /// Root directory configs are written under, as
    /// <output-dir>/<case_label>/ell_..._lam_.../convergence.csv.
    #[arg(long, default_value = "outputs/gridsearch_rs")]
    output_dir: PathBuf,
    /// Skip a config if its convergence.csv already exists (with --n-runs > 1:
    /// skip run `l` if its own convergence-<l>.csv exists; skipped runs still
    /// count toward the rebuilt average).
    #[arg(long)]
    resume: bool,
    #[arg(long, value_enum, default_value_t = Size::Big)]
    size: Size,
    /// Rayon global thread-pool size. -1 = all CPU cores. Default 1
    /// (sequential) for the same reason as the Python script's --n-jobs:
    /// raise this deliberately on a machine you can dedicate to the run.
    #[arg(long, default_value_t = 1)]
    jobs: i64,
}

/// One unit of work: a `(case, ell, lam)` config, or -- under `--n-runs L > 1`
/// -- one of that config's L runs (`run_index = Some(l)`), all L sharing one
/// `AvgCoordinator` via `Arc`. Fanning runs out as ordinary tasks means the
/// existing global rayon pool, `fork_jobs` heuristic and `par_iter` dispatch
/// absorb them with no new budget concept -- and since a fuller grid drives
/// `fork_jobs` to 1, each in-flight run holds exactly one frozen physics
/// snapshot, so L does NOT multiply peak memory.
struct ConfigTask {
    case_label: String,
    case_name: String,
    ell: f64,
    lam: f64,
    operator: Option<Operator2D>,
    disk_operator: Option<DiskOperator>,
    run_index: Option<usize>,
    coord: Option<Arc<AvgCoordinator>>,
}

/// Runs one config (or one `--n-runs` run of it), streaming its rows to its
/// CSV as they are produced (see `cli::CsvSink`) rather than buffering the
/// whole sweep: each branch is appended the moment it finishes, and its frozen
/// physics snapshot is dropped right there (see `piks::sweep`'s module doc on
/// the pipelining). Under `--n-runs`, every sink event also pokes the shared
/// averager, which rebuilds the aggregate CSV from the on-disk run files.
fn run_one_config(
    task: &ConfigTask,
    sizes: Sizes,
    fork_budget: ForkBudget,
    n_ckpt: usize,
    n_forks: usize,
    fork_jobs: usize,
    base_seed: u64,
    output_dir: &Path,
) -> RunOutcome {
    let t0 = Instant::now();
    let cfg_dir = config_dir(output_dir, &task.case_label, task.ell, task.lam);
    let outcome = |status: &'static str, error: Option<String>| RunOutcome {
        case_label: task.case_label.clone(),
        ell: task.ell,
        lam: task.lam,
        run_index: task.run_index,
        status,
        elapsed: t0.elapsed().as_secs_f64(),
        dir: cfg_dir.clone(),
        error,
    };

    if let Err(e) = fs::create_dir_all(&cfg_dir) {
        return outcome("failed", Some(format!("mkdir failed: {e}")));
    }
    let stem = match task.run_index {
        Some(l) => run_stem(l),
        None => "convergence".to_string(),
    };
    let csv = match CsvSink::create(&cfg_dir, &stem) {
        Ok(s) => s,
        Err(e) => return outcome("failed", Some(format!("csv create failed: {e}"))),
    };
    let sink = TeeSink::new(csv, task.coord.as_deref());
    // One seed per run, mixed golden-ratio style so adjacent l's decorrelate;
    // the sweep draws its two first indices from it ONCE (see
    // physics_prefix_and_forks_streaming's doc on why the draw must not happen
    // per checkpoint). None (single-run mode) keeps the deterministic
    // index-0 start bit-identical to the historical behaviour.
    let run_seed = task.run_index.map(|l| base_seed ^ (l as u64).wrapping_mul(GOLDEN));

    match task.case_name.as_str() {
        "1D" => {
            let case = Case1D::new(task.ell, task.lam, sizes.n);
            physics_prefix_and_forks_streaming(&case, sizes.t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, run_seed, &sink)
        }
        "1D_torus" => {
            let case = Case1DTorus::new(task.ell, task.lam, sizes.n);
            physics_prefix_and_forks_streaming(&case, sizes.t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, run_seed, &sink)
        }
        "2D" => {
            let case = Case2D::new(task.ell, task.lam, sizes.n);
            physics_prefix_and_forks_streaming(&case, sizes.t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, run_seed, &sink)
        }
        "2D_disk" => {
            let case = Case2DDisk::new(task.ell, task.lam, sizes.n, task.disk_operator.expect("2D_disk needs an operator"));
            physics_prefix_and_forks_streaming(&case, sizes.t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, run_seed, &sink)
        }
        "2D_torus" => {
            let case = Case2DTorus::new(task.ell, task.lam, sizes.n, task.operator.expect("2D_torus needs an operator"));
            physics_prefix_and_forks_streaming(&case, sizes.t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, run_seed, &sink)
        }
        other => panic!("unknown case {other:?}"),
    };

    // Promotes this run's .csv.partial -> .csv, then (under --n-runs) lets the
    // coordinator rebuild the average -- and, if this was the last outstanding
    // run, promote it too. Surfaces any write error deferred during streaming.
    match sink.finish() {
        Ok(()) => outcome("ok", None),
        Err(e) => outcome("failed", Some(format!("csv write failed: {e}"))),
    }
}

fn main() {
    let args = Args::parse();
    let is_small = args.size == Size::Small;
    let n_ckpt = if is_small { args.n_ckpt.min(8) } else { args.n_ckpt };
    let n_forks = if is_small { args.n_forks.min(3) } else { args.n_forks };
    let jobs: usize = if args.jobs < 0 { num_cpus_fallback() } else { args.jobs.max(1) as usize };
    let n_runs = args.n_runs.max(1);

    rayon::ThreadPoolBuilder::new().num_threads(jobs).build_global().expect("failed to build rayon thread pool");

    println!("{}", "=".repeat(70));
    println!("Grid-search run starting (Rust) -- size={:?}  resume={}  jobs={}", args.size, args.resume, jobs);
    println!("cases={:?}  n_ckpt={}  n_forks={}", args.cases, n_ckpt, n_forks);
    match args.t_values_max {
        Some(t) => println!("fork budget: PerFork(t_values_max={t}) -- every fork runs {t} of its own value steps, forks end at different global steps"),
        None => println!("fork budget: Total(t_fork_total from --size) -- every fork shares the same global stopping point"),
    }
    if let Some(t) = args.t_physics_max {
        println!("physics budget: t_physics_max={t} (overrides --size preset)");
    }
    if n_runs > 1 {
        let modes: Vec<&str> = args.average_mode.iter().map(|m| m.suffix()).collect();
        println!(
            "n_runs={n_runs} (randomised cold-start index, seed={}) -- per-run convergence-<l>.csv, \
             averaged convergence.csv rebuilt as runs land (modes: {})",
            args.seed,
            modes.join(", ")
        );
    }
    println!("output_dir={}", args.output_dir.display());

    let mut all_configs: Vec<ConfigTask> = vec![];
    for case in &args.cases {
        let mut ell_values = args.ell_values.clone().unwrap_or_else(|| default_ell_values(case));
        let mut lam_values = args.lam_values.clone().unwrap_or_else(|| DEFAULT_LAM_VALUES.to_vec());
        if is_small {
            ell_values.truncate(2);
            lam_values.truncate(2);
        }
        let case_name = case_family(case).to_string();
        // 2D_disk's three operators are a distinct enum from 2D_torus's --
        // route to the matching *_variants helper and normalise into one
        // (label, operator, disk_operator) shape for the loop below.
        let variants: Vec<(String, Option<Operator2D>, Option<DiskOperator>)> = if case.starts_with("2D_disk") {
            case_variants_disk(case).into_iter().map(|(label, op)| (label, None, op)).collect()
        } else {
            case_variants(case).into_iter().map(|(label, op)| (label, op, None)).collect()
        };
        for (label, operator, disk_operator) in variants {
            println!(
                "--- {}: {} ell x {} lam = {} configs{} ---",
                label,
                ell_values.len(),
                lam_values.len(),
                ell_values.len() * lam_values.len(),
                if n_runs > 1 { format!(" x {n_runs} runs") } else { String::new() }
            );
            for &ell in &ell_values {
                for &lam in &lam_values {
                    // One shared coordinator per (config), cloned into its L
                    // run-tasks -- it owns the averaged CSVs' lifecycle.
                    let coord = if n_runs > 1 {
                        let cfg_dir = config_dir(&args.output_dir, &label, ell, lam);
                        Some(Arc::new(AvgCoordinator::new(cfg_dir, n_runs, &args.average_mode)))
                    } else {
                        None
                    };
                    for l in 0..n_runs {
                        all_configs.push(ConfigTask {
                            case_label: label.clone(),
                            case_name: case_name.clone(),
                            ell,
                            lam,
                            operator,
                            disk_operator,
                            run_index: if n_runs > 1 { Some(l) } else { None },
                            coord: coord.clone(),
                        });
                    }
                }
            }
        }
    }

    let mut results: Vec<RunOutcome> = vec![];
    let mut to_run: Vec<ConfigTask> = vec![];
    for task in all_configs {
        let cfg_dir = config_dir(&args.output_dir, &task.case_label, task.ell, task.lam);
        // Per-RUN resume: under --n-runs each run has its own final file, so a
        // killed batch resumes exactly the runs it lost.
        let done_name = match task.run_index {
            Some(l) => format!("{}.csv", run_stem(l)),
            None => "convergence.csv".to_string(),
        };
        if args.resume && cfg_dir.join(&done_name).exists() {
            // The skipped run's on-disk data must still count toward (and can
            // complete) the average -- run_complete re-reads everything from
            // disk, so this is idempotent.
            if let Some(c) = &task.coord {
                if let Err(e) = c.run_complete() {
                    eprintln!("WARN  average rebuild failed for {}: {e}", cfg_dir.display());
                }
            }
            let o = RunOutcome {
                case_label: task.case_label,
                ell: task.ell,
                lam: task.lam,
                run_index: task.run_index,
                status: "skip",
                elapsed: 0.0,
                dir: cfg_dir,
                error: None,
            };
            log_outcome(&o);
            results.push(o);
        } else {
            to_run.push(task);
        }
    }

    let run_t0 = Instant::now();
    // fork_jobs shares the same global pool as the grid dispatch (see module
    // doc), so there's no oversubscription risk either way -- but when the
    // grid alone already has at least as many ready configs as worker
    // threads, rayon's work-stealing keeps every thread busy from the grid
    // level alone, and also letting each config's own forks fan out into the
    // same pool only adds pointless task-split bookkeeping for zero gain.
    // Only enable fork-level splitting when the grid can't keep the pool busy
    // by itself (few configs relative to jobs -- e.g. the single-huge-config
    // case), so idle threads can instead help finish those configs' forks.
    //
    // Since the sweep is pipelined (piks::sweep), this flag now also picks the
    // memory profile: fork_jobs=1 runs each branch inline right after its own
    // physics checkpoint, so exactly ONE frozen snapshot is alive at a time;
    // fork_jobs>1 overlaps branches with the remaining physics checkpoints (the
    // point of the single-huge-config case: it stops the long physics-only
    // stretch from leaving every other core idle) at the cost of keeping the
    // in-flight branches' snapshots alive.
    let fork_jobs = if to_run.len() >= jobs { 1 } else { jobs };
    // t_values_max (when set) overrides the per-case t_fork_total from the
    // size preset with a fixed per-fork length instead -- see ForkBudget's
    // doc and the --t-values-max help text above.
    let fork_budget_for = |sizes: Sizes| match args.t_values_max {
        Some(t) => ForkBudget::PerFork(t),
        None => ForkBudget::Total(sizes.t_fork_total),
    };
    // t_physics_max (when set) takes priority over the size preset's own
    // value for this one field -- see its help text above. Pool size (`n`)
    // and t_fork_total are untouched here, still whatever the preset says.
    let sizes_for_args = |case: &str| {
        let mut sizes = sizes_for(case, args.size);
        if let Some(t) = args.t_physics_max {
            sizes.t_physics_max = t;
        }
        sizes
    };
    let new_results: Vec<RunOutcome> = if jobs <= 1 {
        to_run
            .iter()
            .map(|t| {
                let sizes = sizes_for_args(&t.case_name);
                run_one_config(t, sizes, fork_budget_for(sizes), n_ckpt, n_forks, fork_jobs, args.seed, &args.output_dir)
            })
            .collect()
    } else {
        to_run
            .par_iter()
            .map(|t| {
                let sizes = sizes_for_args(&t.case_name);
                run_one_config(t, sizes, fork_budget_for(sizes), n_ckpt, n_forks, fork_jobs, args.seed, &args.output_dir)
            })
            .collect()
    };
    for o in &new_results {
        log_outcome(o);
    }
    results.extend(new_results);

    let n_ok = results.iter().filter(|r| r.status == "ok").count();
    let n_skipped = results.iter().filter(|r| r.status == "skip").count();
    let n_failed = results.len() - n_ok - n_skipped;
    let total_elapsed = run_t0.elapsed().as_secs_f64();
    println!("{}", "=".repeat(70));
    println!(
        "Grid-search run finished: {} ok, {} skipped, {} failed, total wall time {:.1}s ({:.1} min)",
        n_ok,
        n_skipped,
        n_failed,
        total_elapsed,
        total_elapsed / 60.0
    );
    if n_failed > 0 {
        println!("Failed configs:");
        for r in &results {
            if r.status == "failed" {
                let run = r.run_index.map_or(String::new(), |l| format!(" run={l}"));
                println!("  {} ell={} lam={}{}: {}", r.case_label, r.ell, r.lam, run, r.error.as_deref().unwrap_or("?"));
            }
        }
    }
}
