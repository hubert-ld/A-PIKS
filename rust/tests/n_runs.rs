//! Tests for the `--n-runs` machinery: the `first_idx` cold-start override in
//! `greedy_piks` (piks::greedy) and the disk-derived averaging
//! (piks::cli::AvgCoordinator).
//!
//! The load-bearing property is the PREFIX INVARIANT: the sweep evaluates each
//! checkpoint with an independent `greedy_piks` re-run from step 1, so the
//! k=10 curve is a prefix of the k=100 curve only if every call selects
//! identically. `first_idx` must therefore leave `greedy_piks` a pure function
//! of its arguments -- forced-start runs must still be nested prefixes.

use std::fs;
use std::path::PathBuf;

use ndarray::Array1;

use piks::cli::{AverageMode, AvgCoordinator};
use piks::greedy::greedy_piks;
use piks::kernel::rbf_col;

fn pool_1d(n: usize) -> Vec<f64> {
    (0..n).map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64).collect()
}

const ELL: f64 = 0.3;
const LAM: f64 = 1e-3;

/// Every greedy_piks call in this file uses the same stationary pool
/// (k(a,a)=1 for the RBF kernel), broadcast into an array per
/// greedy_piks's per-candidate kernel_diag signature.
fn diag_1(n: usize) -> Array1<f64> {
    Array1::from_elem(n, 1.0)
}

#[test]
fn first_idx_bites_and_none_reproduces_index_0() {
    let pool = pool_1d(50);
    // None: the historical strict-> argmax tie-break -- always index 0 on the
    // homogeneous cold-start pool.
    let (r_none, _) =
        greedy_piks(50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 5, None, None, None, false);
    assert_eq!(r_none.selected_idx[0], 0, "None must reproduce the historical index-0 start");
    // Some(k): k is selected first, and the run proceeds greedily from there.
    let (r_forced, _) =
        greedy_piks(50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 5, None, None, Some(17), false);
    assert_eq!(r_forced.selected_idx[0], 17);
    // A different start is a genuinely different (but equally valid) trajectory.
    assert_ne!(r_none.selected_idx, r_forced.selected_idx);
}

#[test]
fn forced_start_runs_stay_nested_prefixes() {
    let pool = pool_1d(50);
    let (r5, _) =
        greedy_piks(50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 5, None, None, Some(17), false);
    let (r3, _) =
        greedy_piks(50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 3, None, None, Some(17), false);
    assert_eq!(
        &r5.selected_idx[..3],
        &r3.selected_idx[..],
        "independent checkpoint calls with the same first_idx must be nested prefixes"
    );
}

#[test]
fn first_idx_is_inert_on_warm_starts() {
    let pool = pool_1d(50);
    // Freeze a 2-step cold run; its (n, T) k_cross is exactly the cross_init a
    // same-pool warm start needs.
    let (r2, _) =
        greedy_piks(50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 2, None, None, None, false);
    let (warm_plain, _) = greedy_piks(
        50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 3,
        Some((&r2.g, &r2.k_cross)), None, None, false,
    );
    let (warm_forced, _) = greedy_piks(
        50, &diag_1(50), |i| rbf_col(&pool, i, ELL), LAM, 0.0, 1.0, 3,
        Some((&r2.g, &r2.k_cross)), None, Some(17), false,
    );
    // A warm start's first pick is a genuine argmax over a non-constant
    // variance -- the override must not touch it.
    assert_eq!(warm_plain.selected_idx, warm_forced.selected_idx);
}

// ============================================================
// Averaging
// ============================================================

fn temp_cfg_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("piks_n_runs_test_{}_{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Pull one row (by `series,step,` prefix) out of a written CSV and parse its
/// (sigma_D, sigma_V, error) fields; sigma_D is None when blank.
fn read_row(path: &PathBuf, prefix: &str) -> (Option<f64>, f64, f64) {
    let text = fs::read_to_string(path).unwrap();
    let line = text
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("no row starting {prefix:?} in {path:?}:\n{text}"));
    let f: Vec<&str> = line.split(',').collect();
    assert_eq!(f.len(), 5, "row {line:?}");
    let sd = if f[2].is_empty() { None } else { Some(f[2].parse::<f64>().unwrap()) };
    (sd, f[3].parse().unwrap(), f[4].parse().unwrap())
}

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

#[test]
fn average_rebuild_and_promotion() {
    let dir = temp_cfg_dir("avg");

    // Three complete runs with hand-checkable values. Per (series, step):
    //   physics_prefix,1: sigma_D 1/2/4  sigma_V 2/2/2  error 1/4/16
    //   fork_m0,5 (blank sigma_D): sigma_V 2/4/8  error 3/3/3
    //   fork_m3,7: error 0/2/4 -- the 0 forces the geometric->arithmetic
    //   fallback for that one cell.
    let runs = [
        "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,1.0,2.0,1.0\nfork_m0,5,,2.0,3.0\nfork_m3,7,,1.0,0.0\n",
        "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,2.0,2.0,4.0\nfork_m0,5,,4.0,3.0\nfork_m3,7,,1.0,2.0\n",
        "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,4.0,2.0,16.0\nfork_m0,5,,8.0,3.0\nfork_m3,7,,1.0,4.0\n",
    ];
    for (l, content) in runs.iter().enumerate() {
        fs::write(dir.join(format!("convergence-{l}.csv")), content).unwrap();
    }
    // Poison files that a directory glob would ingest but constructed names
    // must not: an out-of-range run index and a mode-suffixed name.
    fs::write(dir.join("convergence-99.csv"), "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,1e9,1e9,1e9\n").unwrap();
    fs::write(dir.join("convergence-x.csv"), "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,1e9,1e9,1e9\n").unwrap();

    let coord = AvgCoordinator::new(dir.clone(), 3, &[AverageMode::Geometric, AverageMode::Arithmetic]);
    coord.run_complete().unwrap();

    // All 3 finals exist -> both averages must be PROMOTED to their .csv names
    // (first mode canonical, second suffixed).
    let geo = dir.join("convergence.csv");
    let ari = dir.join("convergence-arithmetic.csv");
    assert!(geo.exists(), "canonical (first-mode) average not promoted");
    assert!(ari.exists(), "secondary-mode average not promoted");
    assert!(!dir.join("convergence.csv.partial").exists());

    // Geometric: exp(mean log). sigma_D (1,2,4) -> 2; error (1,4,16) -> 4.
    let (sd, sv, err) = read_row(&geo, "physics_prefix,1,");
    approx(sd.unwrap(), 2.0);
    approx(sv, 2.0);
    approx(err, 4.0);
    // Arithmetic: sigma_D -> 7/3; error -> 7.
    let (sd, sv, err) = read_row(&ari, "physics_prefix,1,");
    approx(sd.unwrap(), 7.0 / 3.0);
    approx(sv, 2.0);
    approx(err, 7.0);

    // Fork rows keep sigma_D BLANK (never 0) in both averages.
    let (sd, sv, _) = read_row(&geo, "fork_m0,5,");
    assert!(sd.is_none(), "fork sigma_D must stay blank");
    approx(sv, 4.0); // geometric of 2/4/8
    let (sd, sv, _) = read_row(&ari, "fork_m0,5,");
    assert!(sd.is_none());
    approx(sv, 14.0 / 3.0);

    // The 0-contributor cell falls back to arithmetic under geometric mode.
    let (_, _, err) = read_row(&geo, "fork_m3,7,");
    approx(err, 2.0); // arithmetic of 0/2/4, NOT exp(mean log) (undefined)

    // The poison values never leaked into any average.
    for p in [&geo, &ari] {
        let text = fs::read_to_string(p).unwrap();
        assert!(!text.contains("1e9") && !text.contains("1000000000"), "poison ingested: {text}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn average_over_partial_runs_fills_in() {
    let dir = temp_cfg_dir("partial");

    // Run 0 complete; run 1 still in flight (.partial, with a truncated
    // trailing line); run 2 not started. The average must exist, cover the
    // union of rows, and stay a .partial (not promoted).
    fs::write(
        dir.join("convergence-0.csv"),
        "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,1.0,2.0,8.0\nphysics_prefix,3,0.5,1.0,4.0\n",
    )
    .unwrap();
    fs::write(
        dir.join("convergence-1.csv.partial"),
        "series,step,sigma_D,sigma_V,error\nphysics_prefix,1,4.0,2.0,2.0\nphysics_prefix,3,0.5,1.0",
    )
    .unwrap();

    let coord = AvgCoordinator::new(dir.clone(), 3, &[AverageMode::Geometric]);
    coord.run_complete().unwrap();

    let avg = dir.join("convergence.csv.partial");
    assert!(avg.exists(), "in-flight average must be written as .partial");
    assert!(!dir.join("convergence.csv").exists(), "must NOT promote before all runs finish");

    // step 1 averages over both contributors: sigma_D geo(1,4)=2, error geo(8,2)=4.
    let (sd, _, err) = read_row(&avg, "physics_prefix,1,");
    approx(sd.unwrap(), 2.0);
    approx(err, 4.0);
    // step 3: run 1's truncated row was skipped -> only run 0 contributes.
    let (sd, sv, err) = read_row(&avg, "physics_prefix,3,");
    approx(sd.unwrap(), 0.5);
    approx(sv, 1.0);
    approx(err, 4.0);

    let _ = fs::remove_dir_all(&dir);
}
