//! Grid-FREE driver: the same two-phase greedy PIKS convergence sweep as
//! `gridsearch.rs`, but each greedy step's point is chosen by
//! continuous Newton maximisation of the uncertainty over the box `[-1,1]^2`
//! instead of an argmax over a fixed candidate pool -- the continuous
//! optimisation alternative of the implementation appendix of the A-PIKS paper.
//!
//! Scope: the **2D flat** case (`D = -Δ`, RBF kernel) ONLY -- see
//! `piks::greedy_free`'s module doc for why (there the value, physics and
//! cross kernels are all radial in `||a-b||^2`, so their point-gradients and
//! Hessians -- what Newton needs -- are clean closed forms; the torus/Matern
//! kernels are not). There is therefore no `--cases` flag: every run is 2D.
//!
//! Everything that ISN'T the grid-vs-continuous selection is shared verbatim
//! with the pool driver via `piks::cli` (size enum, config-directory naming,
//! the `convergence.csv` writer, the run-outcome logging), exactly as
//! requested. The output is the identical `convergence.csv` schema, so
//! `scripts/plot_from_csv.py` plots a grid-free run the same way it plots a
//! pool run.
//!
//! Cost note: a Newton step is far pricier than a pool argmax -- roughly
//! `O(restarts * newton_iters * t^2)` per accepted point, i.e.
//! `O(restarts * newton_iters * T^3)` for a `T`-point phase, with no `|X|`
//! (there is no pool). The `--size` budgets here are therefore MUCH smaller
//! than the pool driver's (a separate, grid-free-specific table below), and
//! parallelism is across the `(ell, lambda)` grid only (`--jobs`); a single
//! config's physics phase is inherently sequential and its forks run
//! sequentially within the config.
//!
//! Usage
//! -----
//!     cargo run --release --bin gridsearch_grid_free -- --size SMALL                 # smoke test
//!     cargo run --release --bin gridsearch_grid_free -- --size MEDIUM --jobs -1       # laptop-scale, all cores
//!     cargo run --release --bin gridsearch_grid_free -- --ell-values 1.0 --lam-values 1e-3 --size BIG
//!     cargo run --release --bin gridsearch_grid_free -- --size SMALL --restarts 24 --newton-iters 60

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;

use piks::cli::{
    config_dir, default_ell_values, log_outcome, num_cpus_fallback, write_csv, RunOutcome, Size,
    DEFAULT_LAM_VALUES,
};
use piks::sweep::ForkBudget;
use piks::sweep_free::{physics_prefix_and_forks_2d_free, NewtonOpts};

#[derive(Parser)]
#[command(about = "Grid-free (Newton) 2D-flat variant of the greedy PIKS convergence sweep")]
struct Args {
    /// ell (RBF lengthscale) grid (default: the 2D defaults from piks::cli).
    #[arg(long, num_args = 1..)]
    ell_values: Option<Vec<f64>>,
    /// lambda (ridge) grid (default: DEFAULT_LAM_VALUES).
    #[arg(long, num_args = 1..)]
    lam_values: Option<Vec<f64>>,
    /// Number of log-spaced checkpoints recorded per trajectory.
    #[arg(long, default_value_t = 25)]
    n_ckpt: usize,
    /// Number of physics-budget forks per config, including m=0 (plain KRR).
    #[arg(long, default_value_t = 4)]
    n_forks: usize,
    /// Fix the physics-phase budget directly, overriding the --size preset's
    /// t_physics_max (the eval-grid resolution and fork budget still come from
    /// the preset).
    #[arg(long)]
    t_physics_max: Option<usize>,
    /// Fix each fork's OWN value-phase length instead of a shared global
    /// stopping point (ForkBudget::PerFork); overrides the preset's
    /// t_fork_total when set.
    #[arg(long)]
    t_values_max: Option<usize>,
    /// Newton restarts per continuous argmax. sigma^2 is generically
    /// multimodal (implementation appendix of the paper), so several restarts are needed to target the
    /// global max, not a local one.
    #[arg(long, default_value_t = 12)]
    restarts: usize,
    /// Max Newton/gradient-ascent iterations per restart.
    #[arg(long, default_value_t = 50)]
    newton_iters: usize,
    /// PRNG seed for the restart points (a whole run is reproducible from it).
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Root directory configs are written under, as
    /// <output-dir>/2D/ell_..._lam_.../convergence.csv.
    #[arg(long, default_value = "outputs/gridsearch_grid_free_rs")]
    output_dir: PathBuf,
    /// Skip a config if its convergence.csv already exists.
    #[arg(long)]
    resume: bool,
    #[arg(long, value_enum, default_value_t = Size::Medium)]
    size: Size,
    /// Rayon global thread-pool size (parallelism is across the (ell, lambda)
    /// grid only). -1 = all CPU cores. Default 1 (sequential).
    #[arg(long, default_value_t = 1)]
    jobs: i64,
}

/// Grid-free problem sizes: the eval-grid side (a diagnostic only -- the true
/// error is read on `n_eval x n_eval` points, it is NOT a candidate pool) and
/// the two budgets. These are DELIBERATELY far smaller than the pool driver's
/// `cli::sizes_for` table: a Newton step costs `O(restarts * iters * t^2)`,
/// so a few hundred points is already a heavy run (hence BIG/EXTRA here are
/// small `T` by pool-driver standards).
#[derive(Clone, Copy)]
struct SizesFree {
    n_eval: usize,
    t_physics_max: usize,
    t_fork_total: usize,
}

fn sizes_free(size: Size) -> SizesFree {
    match size {
        Size::Small => SizesFree { n_eval: 15, t_physics_max: 8, t_fork_total: 15 },
        Size::Medium => SizesFree { n_eval: 40, t_physics_max: 40, t_fork_total: 40 },
        Size::Big => SizesFree { n_eval: 60, t_physics_max: 120, t_fork_total: 120 },
        Size::Extra => SizesFree { n_eval: 80, t_physics_max: 250, t_fork_total: 250 },
    }
}

struct ConfigTask {
    ell: f64,
    lam: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_one_config(
    task: &ConfigTask,
    sizes: SizesFree,
    fork_budget: ForkBudget,
    n_ckpt: usize,
    n_forks: usize,
    opts: NewtonOpts,
    output_dir: &Path,
) -> RunOutcome {
    let t0 = Instant::now();
    let cfg_dir = config_dir(output_dir, "2D", task.ell, task.lam);
    if let Err(e) = fs::create_dir_all(&cfg_dir) {
        return RunOutcome {
            case_label: "2D".to_string(),
            ell: task.ell,
            lam: task.lam,
            run_index: None,
            status: "failed",
            elapsed: t0.elapsed().as_secs_f64(),
            dir: cfg_dir,
            error: Some(format!("mkdir failed: {e}")),
        };
    }

    let result = physics_prefix_and_forks_2d_free(
        task.ell,
        task.lam,
        sizes.n_eval,
        sizes.t_physics_max,
        fork_budget,
        n_ckpt,
        n_forks,
        opts,
    );

    match write_csv(&cfg_dir.join("convergence.csv"), &result) {
        Ok(()) => RunOutcome {
            case_label: "2D".to_string(),
            ell: task.ell,
            lam: task.lam,
            run_index: None,
            status: "ok",
            elapsed: t0.elapsed().as_secs_f64(),
            dir: cfg_dir,
            error: None,
        },
        Err(e) => RunOutcome {
            case_label: "2D".to_string(),
            ell: task.ell,
            lam: task.lam,
            run_index: None,
            status: "failed",
            elapsed: t0.elapsed().as_secs_f64(),
            dir: cfg_dir,
            error: Some(format!("csv write failed: {e}")),
        },
    }
}

fn main() {
    let args = Args::parse();
    let is_small = args.size == Size::Small;
    let n_ckpt = if is_small { args.n_ckpt.min(8) } else { args.n_ckpt };
    let n_forks = if is_small { args.n_forks.min(3) } else { args.n_forks };
    let jobs: usize = if args.jobs < 0 { num_cpus_fallback() } else { args.jobs.max(1) as usize };

    rayon::ThreadPoolBuilder::new().num_threads(jobs).build_global().expect("failed to build rayon thread pool");

    let mut sizes = sizes_free(args.size);
    if let Some(t) = args.t_physics_max {
        sizes.t_physics_max = t;
    }
    let fork_budget = match args.t_values_max {
        Some(t) => ForkBudget::PerFork(t),
        None => ForkBudget::Total(sizes.t_fork_total),
    };
    let opts = NewtonOpts { restarts: args.restarts, newton_iters: args.newton_iters, seed: args.seed };

    println!("{}", "=".repeat(70));
    println!("Grid-FREE run starting (Rust, 2D flat, Newton) -- size={:?}  resume={}  jobs={}", args.size, args.resume, jobs);
    println!("n_ckpt={}  n_forks={}  restarts={}  newton_iters={}  seed={}", n_ckpt, n_forks, args.restarts, args.newton_iters, args.seed);
    match args.t_values_max {
        Some(t) => println!("fork budget: PerFork(t_values_max={t})"),
        None => println!("fork budget: Total(t_fork_total={} from --size)", sizes.t_fork_total),
    }
    println!("sizes: n_eval={} t_physics_max={} t_fork_total={}", sizes.n_eval, sizes.t_physics_max, sizes.t_fork_total);
    println!("output_dir={}", args.output_dir.display());

    let mut ell_values = args.ell_values.clone().unwrap_or_else(|| default_ell_values("2D"));
    let mut lam_values = args.lam_values.clone().unwrap_or_else(|| DEFAULT_LAM_VALUES.to_vec());
    if is_small {
        ell_values.truncate(2);
        lam_values.truncate(2);
    }
    println!("--- 2D: {} ell x {} lam = {} configs ---", ell_values.len(), lam_values.len(), ell_values.len() * lam_values.len());

    let mut all_configs: Vec<ConfigTask> = vec![];
    for &ell in &ell_values {
        for &lam in &lam_values {
            all_configs.push(ConfigTask { ell, lam });
        }
    }

    let mut results: Vec<RunOutcome> = vec![];
    let mut to_run: Vec<ConfigTask> = vec![];
    for task in all_configs {
        let cfg_dir = config_dir(&args.output_dir, "2D", task.ell, task.lam);
        if args.resume && cfg_dir.join("convergence.csv").exists() {
            let o = RunOutcome { case_label: "2D".to_string(), ell: task.ell, lam: task.lam, run_index: None, status: "skip", elapsed: 0.0, dir: cfg_dir, error: None };
            log_outcome(&o);
            results.push(o);
        } else {
            to_run.push(task);
        }
    }

    let run_t0 = Instant::now();
    let new_results: Vec<RunOutcome> = if jobs <= 1 {
        to_run.iter().map(|t| run_one_config(t, sizes, fork_budget, n_ckpt, n_forks, opts, &args.output_dir)).collect()
    } else {
        to_run.par_iter().map(|t| run_one_config(t, sizes, fork_budget, n_ckpt, n_forks, opts, &args.output_dir)).collect()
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
        "Grid-FREE run finished: {} ok, {} skipped, {} failed, total wall time {:.1}s ({:.1} min)",
        n_ok, n_skipped, n_failed, total_elapsed, total_elapsed / 60.0
    );
    if n_failed > 0 {
        println!("Failed configs:");
        for r in &results {
            if r.status == "failed" {
                println!("  2D ell={} lam={}: {}", r.ell, r.lam, r.error.as_deref().unwrap_or("?"));
            }
        }
    }
}
