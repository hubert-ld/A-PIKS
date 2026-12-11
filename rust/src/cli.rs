//! CLI helpers shared by the grid (`src/bin/gridsearch.rs`) and grid-free
//! (`src/bin/gridsearch_grid_free.rs`) driver binaries -- the pieces that
//! are genuinely identical between them (size presets, config-directory
//! naming, the `convergence.csv` writer, the per-config run outcome and its
//! log line, and the case-name expansion). Factored into the library so the
//! second binary reuses them verbatim rather than copying.
//!
//! The `convergence.csv` schema (`write_csv`) is deliberately identical for
//! both drivers, so `scripts/plot_from_csv.py` plots a grid-free run's output
//! the same way it plots the grid one -- see that script's docstring.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use clap::ValueEnum;

use crate::cases::{DiskOperator, Operator2D};
use crate::sweep::{ForkSeries, SweepResult, SweepSink};

/// Problem-size preset. `Extra` (~2x `Big`) is Rust-only, added because the
/// whole point of the Rust port is to reach sizes Python can't -- see
/// `bin/gridsearch.rs`. The *meaning* of a preset differs between the grid and
/// grid-free drivers (`sizes_for` here is the grid tuning; the grid-free
/// driver defines its own, far smaller, budgets since each Newton step is much
/// pricier than a pool argmax), but the flag/enum itself is shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "UPPER")]
pub enum Size {
    Small,
    Medium,
    Big,
    /// Roughly 2x BIG in every dimension (pool size, physics budget, fork
    /// budget). BIG itself is already flagged as not laptop-friendly; EXTRA
    /// is for a machine you can dedicate entirely to one run -- the O(T^3)
    /// per-checkpoint bordered-inverse cost means doubling T alone is ~8x
    /// the compute of a single checkpoint. Exists specifically for the
    /// Rust port (no equivalent in the Python script): the whole point of
    /// porting the sweep to Rust was to make sizes too slow for Python
    /// tractable, so this is where that headroom actually gets used.
    Extra,
}

pub fn default_ell_values(case: &str) -> Vec<f64> {
    match case {
        "1D" => vec![0.10, 0.30, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
        "1D_torus" => vec![1.0, 2.0, 4.0, 6.0],
        "2D" => vec![0.10, 0.30, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
        "2D_disk" => vec![0.10, 0.30, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
        "2D_torus" | "2D_torus_partial" | "2D_torus_full" => vec![1.0, 2.0, 4.0, 6.0],
        other => panic!("unknown case {other:?}"),
    }
}

/// Normalises a `--cases` entry to the `Case`-dispatch family used by
/// `sizes_for`/`run_one_config` (`"1D"`, `"1D_torus"`, `"2D"`, `"2D_torus"`,
/// `"2D_disk"`): `2D_torus_partial`/`2D_torus_full` share `Case2DTorus`'s
/// sizing and construction with plain `2D_torus` (same for `2D_disk_full`/
/// `_radial`/`_orthoradial` and `Case2DDisk`), differing only in which
/// operator `case_variants`/`case_variants_disk` attaches below.
pub fn case_family(case: &str) -> &str {
    if case.starts_with("2D_torus") {
        "2D_torus"
    } else if case.starts_with("2D_disk") {
        "2D_disk"
    } else {
        case
    }
}

/// The `(output_label, operator)` pairs a `--cases` entry expands into.
/// `2D_torus` runs both operators together (as before); `2D_torus_partial`/
/// `2D_torus_full` select just one, e.g. to halve the cost of a large run
/// when only one operator is actually needed.
pub fn case_variants(case: &str) -> Vec<(String, Option<Operator2D>)> {
    match case {
        "2D_torus" => vec![
            ("2D_torus_partial".to_string(), Some(Operator2D::Partial)),
            ("2D_torus_full".to_string(), Some(Operator2D::Full)),
        ],
        "2D_torus_partial" => vec![("2D_torus_partial".to_string(), Some(Operator2D::Partial))],
        "2D_torus_full" => vec![("2D_torus_full".to_string(), Some(Operator2D::Full))],
        other => vec![(other.to_string(), None)],
    }
}

/// The `(output_label, operator)` pairs a `--cases 2D_disk*` entry expands
/// into -- mirrors `case_variants` above exactly. Bare `"2D_disk"` runs all
/// three operators (sharing one annulus pool, see `cases::DISK_R_MIN`);
/// `"2D_disk_full"`/`"_radial"`/`"_orthoradial"` select just one.
pub fn case_variants_disk(case: &str) -> Vec<(String, Option<DiskOperator>)> {
    match case {
        "2D_disk" => vec![
            ("2D_disk_full".to_string(), Some(DiskOperator::Full)),
            ("2D_disk_radial".to_string(), Some(DiskOperator::Radial)),
            ("2D_disk_orthoradial".to_string(), Some(DiskOperator::Orthoradial)),
        ],
        "2D_disk_full" => vec![("2D_disk_full".to_string(), Some(DiskOperator::Full))],
        "2D_disk_radial" => vec![("2D_disk_radial".to_string(), Some(DiskOperator::Radial))],
        "2D_disk_orthoradial" => vec![("2D_disk_orthoradial".to_string(), Some(DiskOperator::Orthoradial))],
        other => vec![(other.to_string(), None)],
    }
}

pub const DEFAULT_LAM_VALUES: [f64; 4] = [1e-4, 1e-3, 1e-2, 1e-1];

/// Grid-driver problem sizes (pool/eval resolution + budgets). `n` is
/// `n_pool` for the 1D cases and `n_side` for the 2D cases.
#[derive(Clone, Copy)]
pub struct Sizes {
    pub n: usize,
    pub t_physics_max: usize,
    pub t_fork_total: usize,
}

/// Grid-driver size table (the tuning behind `bin/gridsearch.rs`).
/// The grid-free driver does NOT use this -- its Newton steps are far pricier
/// than a pool argmax, so it defines its own, much smaller budgets locally.
///
/// `2D_disk`'s `n` (n_side) is bumped well above `2D`'s at the same preset:
/// `Case2DDisk`'s pool is `2D`'s square grid filtered to the unit disk, which
/// keeps only ~pi/4 (~78.5%) of the n_side^2 points, and the budgets below
/// (`t_physics_max`/`t_fork_total`) are how many pool points `greedy_piks`
/// selects -- a pool smaller than its own budget is an out-of-bounds panic,
/// not a graceful degradation, so `n` is chosen to keep the filtered pool
/// at least ~20% above budget (matched empirically, see rust/tests/disk_case.rs).
pub fn sizes_for(case: &str, size: Size) -> Sizes {
    match (case, size) {
        ("1D", Size::Extra) => Sizes { n: 20_000, t_physics_max: 6_000, t_fork_total: 6_000 },
        ("1D_torus", Size::Extra) => Sizes { n: 20_000, t_physics_max: 6_000, t_fork_total: 6_000 },
        ("2D", Size::Extra) => Sizes { n: 150, t_physics_max: 20_000, t_fork_total: 20_000 },
        ("2D_disk", Size::Extra) => Sizes { n: 176, t_physics_max: 20_000, t_fork_total: 20_000 },
        ("2D_torus", Size::Extra) => Sizes { n: 150, t_physics_max: 20_000, t_fork_total: 20_000 },
        ("1D", Size::Big) => Sizes { n: 10_000, t_physics_max: 3_000, t_fork_total: 3_000 },
        ("1D_torus", Size::Big) => Sizes { n: 10_000, t_physics_max: 3_000, t_fork_total: 3_000 },
        ("2D", Size::Big) => Sizes { n: 100, t_physics_max: 10_000, t_fork_total: 10_000 },
        ("2D_disk", Size::Big) => Sizes { n: 125, t_physics_max: 10_000, t_fork_total: 10_000 },
        ("2D_torus", Size::Big) => Sizes { n: 100, t_physics_max: 10_000, t_fork_total: 10_000 },
        ("1D", Size::Medium) => Sizes { n: 5_000, t_physics_max: 1_000, t_fork_total: 1_000 },
        ("1D_torus", Size::Medium) => Sizes { n: 10_000, t_physics_max: 1_000, t_fork_total: 1_000 },
        ("2D", Size::Medium) => Sizes { n: 50, t_physics_max: 2_000, t_fork_total: 2_000 },
        ("2D_disk", Size::Medium) => Sizes { n: 57, t_physics_max: 2_000, t_fork_total: 2_000 },
        ("2D_torus", Size::Medium) => Sizes { n: 50, t_physics_max: 2_000, t_fork_total: 2_000 },
        ("1D", Size::Small) => Sizes { n: 60, t_physics_max: 8, t_fork_total: 15 },
        ("1D_torus", Size::Small) => Sizes { n: 80, t_physics_max: 8, t_fork_total: 15 },
        ("2D", Size::Small) => Sizes { n: 12, t_physics_max: 8, t_fork_total: 15 },
        ("2D_disk", Size::Small) => Sizes { n: 15, t_physics_max: 8, t_fork_total: 15 },
        ("2D_torus", Size::Small) => Sizes { n: 10, t_physics_max: 8, t_fork_total: 15 },
        (other, _) => panic!("unknown case {other:?}"),
    }
}

/// Not required to byte-match Python's `%.4g` -- just needs to be a stable,
/// readable, collision-resistant directory-name fragment for any magnitude.
pub fn fmt_param(x: f64) -> String {
    format!("{:.4e}", x)
}

pub fn config_dir(output_root: &Path, case_label: &str, ell: f64, lam: f64) -> PathBuf {
    output_root.join(case_label).join(format!("ell_{}_lam_{}", fmt_param(ell), fmt_param(lam)))
}

/// Write a `SweepResult` in the shared `convergence.csv` schema (`series,
/// step, sigma_D, sigma_V, error`; `sigma_D` blank for fork rows). Identical
/// for the grid and grid-free drivers so `scripts/plot_from_csv.py` reads
/// both the same way.
pub fn write_csv(path: &Path, result: &SweepResult) -> std::io::Result<()> {
    let mut f = fs::File::create(path)?;
    writeln!(f, "series,step,sigma_D,sigma_V,error")?;
    let pp = &result.physics_prefix;
    for i in 0..pp.steps.len() {
        writeln!(f, "physics_prefix,{},{},{},{}", pp.steps[i], pp.sigma_d[i], pp.sigma_v[i], pp.error[i])?;
    }
    for fork in &result.forks {
        for i in 0..fork.steps.len() {
            writeln!(f, "fork_m{},{},,{},{}", fork.m, fork.steps[i], fork.sigma_v[i], fork.error[i])?;
        }
    }
    Ok(())
}

/// Streams a sweep's rows straight to disk as they are produced (a
/// [`SweepSink`]), instead of buffering the whole run and writing once at the
/// end.
///
/// Rows are appended in *production* order, so a branch's block lands as soon
/// as that branch finishes and physics-prefix points land as they are computed:
/// the file ends up with the series **interleaved**, and branches in completion
/// (not `m`) order. That is fine and deliberate -- every row carries its own
/// `series` key, and each series' rows still appear in increasing `step` order
/// within the file. `scripts/plot_from_csv.py` groups by `series` (and sorts by
/// `step` defensively), so it reads a streamed file exactly like a batch one.
///
/// Durability/atomicity: rows go to `<stem>.csv.partial`, flushed after
/// every point and every branch, and the file is renamed to `<stem>.csv`
/// only once the config completes. So a killed run leaves its partial results
/// on disk for inspection, while `--resume` (which tests for the final name)
/// still only ever skips *complete* configs -- it can never mistake a truncated
/// file for a finished one. The stem is `convergence` for a single run and
/// `convergence-<l>` for run `l` of an `--n-runs` batch (see `run_stem`).
pub struct CsvSink {
    inner: Mutex<BufWriter<fs::File>>,
    /// First write error seen, if any. The `SweepSink` methods can't return a
    /// Result, so failures are recorded here and surfaced by `finish`, rather
    /// than silently dropping rows (e.g. a full disk mid-run).
    err: Mutex<Option<std::io::Error>>,
    partial: PathBuf,
    final_path: PathBuf,
}

/// CSV stem for run `l` of an `--n-runs` batch: `convergence-<l>`.
///
/// The averaging rebuild derives its input set by CONSTRUCTING these names for
/// `l in 0..n_runs` -- never by globbing the directory -- so it can never
/// ingest its own output (`convergence.csv[.partial]`) or a secondary-mode
/// average (`convergence-arithmetic.csv`) as if it were a run.
pub fn run_stem(run_index: usize) -> String {
    format!("convergence-{run_index}")
}

impl CsvSink {
    /// Create `<cfg_dir>/<stem>.csv.partial` and write the header. Pass
    /// `"convergence"` for the single-run case (the historical layout).
    pub fn create(cfg_dir: &Path, stem: &str) -> std::io::Result<Self> {
        let partial = cfg_dir.join(format!("{stem}.csv.partial"));
        let final_path = cfg_dir.join(format!("{stem}.csv"));
        let mut f = BufWriter::new(fs::File::create(&partial)?);
        writeln!(f, "series,step,sigma_D,sigma_V,error")?;
        f.flush()?;
        Ok(CsvSink { inner: Mutex::new(f), err: Mutex::new(None), partial, final_path })
    }

    fn record_err(&self, e: std::io::Error) {
        let mut slot = self.err.lock().unwrap();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// Flush, surface any deferred write error, then atomically promote the
    /// partial file to `<stem>.csv`.
    pub fn finish(self) -> std::io::Result<()> {
        if let Some(e) = self.err.lock().unwrap().take() {
            return Err(e);
        }
        self.inner.lock().unwrap().flush()?;
        fs::rename(&self.partial, &self.final_path)
    }
}

impl SweepSink for CsvSink {
    fn prefix_point(&self, step: i64, sigma_d: f64, sigma_v: f64, error: f64) {
        let mut f = self.inner.lock().unwrap();
        if let Err(e) = writeln!(f, "physics_prefix,{},{},{},{}", step, sigma_d, sigma_v, error)
            .and_then(|()| f.flush())
        {
            drop(f);
            self.record_err(e);
        }
    }

    fn fork(&self, fork: ForkSeries) {
        let mut f = self.inner.lock().unwrap();
        // sigma_D is blank for fork rows (it does not apply once value queries
        // start) -- blank, not 0, so it is never mistaken for a measured zero.
        let res = (|| -> std::io::Result<()> {
            for i in 0..fork.steps.len() {
                writeln!(f, "fork_m{},{},,{},{}", fork.m, fork.steps[i], fork.sigma_v[i], fork.error[i])?;
            }
            f.flush()
        })();
        if let Err(e) = res {
            drop(f);
            self.record_err(e);
        }
    }
}

// ============================================================
// --n-runs averaging: L randomised-start runs -> an aggregate CSV
// ============================================================

/// How the per-run values are aggregated into the average CSV.
///
/// `Geometric` (exp of the mean log) is the faithful mean for power-law-decaying
/// quantities read off log-log plots: the slope of the geometric mean equals the
/// mean of the slopes, whereas the arithmetic mean is pulled upward by the large
/// early values and distorts the fitted exponent. `Arithmetic` is the literal
/// `sum/L`. Several modes can be requested at once (`--average-mode`); both
/// accumulate in the same single pass over the run files, so extra modes are
/// free.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "lower")]
pub enum AverageMode {
    Geometric,
    Arithmetic,
}

impl AverageMode {
    /// Lower-case name, used both as the CLI value and as the filename suffix
    /// of a non-canonical average (`convergence-<suffix>.csv`).
    pub fn suffix(self) -> &'static str {
        match self {
            AverageMode::Geometric => "geometric",
            AverageMode::Arithmetic => "arithmetic",
        }
    }
}

/// One column's running aggregate: everything both means need, and nothing
/// more -- the rebuild never holds the runs' rows in memory, only this
/// per-`(series, step)` summary (a few hundred keys per config).
#[derive(Default, Clone, Copy)]
struct ColAcc {
    count: u64,
    sum: f64,
    sum_log: f64,
    nonpos: u64,
}

impl ColAcc {
    fn add(&mut self, v: f64) {
        self.count += 1;
        self.sum += v;
        if v > 0.0 {
            self.sum_log += v.ln();
        } else {
            self.nonpos += 1;
        }
    }

    /// The requested mean. Geometric falls back to arithmetic for a cell any of
    /// whose contributors is <= 0 (sigma is floored by lam > 0, so this is
    /// defensive; the caller counts and reports fallbacks rather than hiding
    /// them).
    fn mean(&self, mode: AverageMode) -> f64 {
        debug_assert!(self.count > 0);
        match mode {
            AverageMode::Arithmetic => self.sum / self.count as f64,
            AverageMode::Geometric if self.nonpos == 0 => (self.sum_log / self.count as f64).exp(),
            AverageMode::Geometric => self.sum / self.count as f64,
        }
    }

    fn fell_back(&self, mode: AverageMode) -> bool {
        mode == AverageMode::Geometric && self.nonpos > 0 && self.count > 0
    }
}

#[derive(Default, Clone, Copy)]
struct CellAcc {
    sigma_d: ColAcc,
    sigma_v: ColAcc,
    error: ColAcc,
}

/// Defensive row parse, same tolerance as `plot_from_csv.load_series_from_csv`:
/// a malformed line (the header, or the single half-written trailing row an
/// in-flight `.partial` can end on) yields `None` and is skipped rather than
/// aborting the rebuild. `sigma_D` is `None` when the field is blank (fork
/// rows), preserving the deliberate blank-vs-0 distinction.
fn parse_row(line: &str) -> Option<(String, i64, Option<f64>, f64, f64)> {
    let mut it = line.split(',');
    let series = it.next()?;
    if series.is_empty() {
        return None;
    }
    let step = it.next()?.parse::<i64>().ok()?;
    let sd_field = it.next()?;
    let sigma_v = it.next()?.parse::<f64>().ok()?;
    let error = it.next()?.parse::<f64>().ok()?;
    if it.next().is_some() {
        return None; // too many fields: not a row of ours
    }
    let sigma_d = if sd_field.is_empty() { None } else { Some(sd_field.parse::<f64>().ok()?) };
    Some((series.to_string(), step, sigma_d, sigma_v, error))
}

/// Rebuild the average CSV(s) for one config **from the on-disk run files** --
/// nothing is accumulated across calls, so the average is crash-safe,
/// idempotent, and automatically picks up runs completed by an earlier
/// (`--resume`d) invocation. Reads `convergence-<l>.csv` (preferring the final
/// over the `.partial`) for `l in 0..n_runs` -- names CONSTRUCTED, not globbed,
/// see `run_stem` -- streams their rows through a `(series, step)`-keyed
/// accumulator, and rewrites each requested average wholesale via a temp file +
/// rename (append would be wrong: rows stream out of order and provisional
/// means get contradicted as more runs land).
///
/// This works because the `(series, step)` key set is provably identical
/// across runs: `log_checkpoints` / `pick_fork_ms` depend only on the budgets,
/// never on which points got selected. Runs still in flight contribute the
/// rows they have so far; each cell averages over however many runs have
/// reached it (the count can differ between cells mid-sweep -- that is the
/// "fills in little by little" semantics, not a bug).
///
/// Returns how many runs were read from their FINAL (promoted) file. This is
/// the promotion criterion: `run_complete` promotes the average iff the
/// rebuild that produced it read all `n_runs` finals ITSELF -- never by
/// re-probing the filesystem afterwards, which would be a fresher state than
/// the data actually averaged (a run promoted mid-rebuild could then bless an
/// average that missed it; this exact race was observed under `--jobs 4`).
fn rebuild_average(cfg_dir: &Path, n_runs: usize, avg: &[(AverageMode, String)]) -> std::io::Result<usize> {
    let mut acc: BTreeMap<(String, i64), CellAcc> = BTreeMap::new();
    let mut n_final = 0usize;
    for l in 0..n_runs {
        let stem = run_stem(l);
        let final_p = cfg_dir.join(format!("{stem}.csv"));
        let partial_p = cfg_dir.join(format!("{stem}.csv.partial"));
        // Probe final -> partial -> FINAL AGAIN: the promotion rename is
        // one-way (partial -> final), so if the first probe missed the final
        // and the partial has vanished, the run was promoted between the two
        // probes and the final must exist now. Without the third probe a run
        // racing its own promotion is silently dropped from the average.
        let (file, is_final) = match fs::File::open(&final_p) {
            Ok(f) => (f, true),
            Err(_) => match fs::File::open(&partial_p) {
                Ok(f) => (f, false),
                Err(_) => match fs::File::open(&final_p) {
                    Ok(f) => (f, true),
                    Err(_) => continue, // run genuinely not started yet
                },
            },
        };
        if is_final {
            n_final += 1;
        }
        for line in BufReader::new(file).lines() {
            let Ok(line) = line else { break };
            let Some((series, step, sd, sv, err)) = parse_row(&line) else { continue };
            let cell = acc.entry((series, step)).or_default();
            if let Some(v) = sd {
                cell.sigma_d.add(v);
            }
            cell.sigma_v.add(sv);
            cell.error.add(err);
        }
    }
    if acc.is_empty() {
        return Ok(n_final); // nothing to average yet
    }

    let mut n_fallback = 0u64;
    for &(mode, ref stem) in avg {
        if cfg_dir.join(format!("{stem}.csv")).exists() {
            continue; // already promoted (idempotent re-invocation)
        }
        // Temp-then-rename so a concurrent reader (plot_from_csv.py) never
        // sees a half-written average. `.csv.tmp` matches neither of the plot
        // script's literal globs.
        let tmp = cfg_dir.join(format!("{stem}.csv.tmp"));
        {
            let mut w = BufWriter::new(fs::File::create(&tmp)?);
            writeln!(w, "series,step,sigma_D,sigma_V,error")?;
            for ((series, step), cell) in &acc {
                for col in [&cell.sigma_v, &cell.error] {
                    if col.fell_back(mode) {
                        n_fallback += 1;
                    }
                }
                // sigma_D stays blank wherever no run reported one (fork rows).
                let sd = if cell.sigma_d.count > 0 {
                    if cell.sigma_d.fell_back(mode) {
                        n_fallback += 1;
                    }
                    format!("{}", cell.sigma_d.mean(mode))
                } else {
                    String::new()
                };
                writeln!(w, "{series},{step},{sd},{},{}", cell.sigma_v.mean(mode), cell.error.mean(mode))?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, cfg_dir.join(format!("{stem}.csv.partial")))?;
    }
    if n_fallback > 0 {
        eprintln!(
            "WARN  {}: geometric mean fell back to arithmetic for {n_fallback} cell(s) with a <= 0 contributor",
            cfg_dir.display()
        );
    }
    Ok(n_final)
}

/// Per-config coordinator for `--n-runs` averaging: the L runs of one config
/// share one of these (via `Arc`), and it owns the average files' lifecycle.
///
/// The internal mutex serialises rebuilds (concurrent rebuilds could let a
/// stale, fewer-runs average land *after* a complete one) and carries the
/// throttle clock. `poke` (called on every sink event) uses `try_lock` + a
/// 1-second throttle -- a busy sibling's rebuild will pick our flushed rows up
/// anyway, and the average visibly filling in is a progress view, not a
/// realtime guarantee. `run_complete` (called as each run finishes, and for
/// runs skipped by `--resume`) takes the lock unconditionally and rebuilds
/// unthrottled, so the LAST run to finish is guaranteed a rebuild that sees
/// all L final files -- at which point the averages are promoted
/// `.csv.partial` -> `.csv`.
pub struct AvgCoordinator {
    cfg_dir: PathBuf,
    n_runs: usize,
    /// `(mode, stem)` per requested average: the first mode gets the canonical
    /// `convergence` stem (so `plot_from_csv.py` picks it up unchanged), each
    /// additional mode gets `convergence-<mode>`.
    avg: Vec<(AverageMode, String)>,
    gate: Mutex<Option<Instant>>,
}

const AVG_THROTTLE: Duration = Duration::from_secs(1);

impl AvgCoordinator {
    pub fn new(cfg_dir: PathBuf, n_runs: usize, modes: &[AverageMode]) -> Self {
        let mut seen: Vec<AverageMode> = vec![];
        let mut avg = vec![];
        for &m in modes {
            if seen.contains(&m) {
                continue; // duplicate --average-mode entries are harmless
            }
            let stem = if seen.is_empty() { "convergence".to_string() } else { format!("convergence-{}", m.suffix()) };
            seen.push(m);
            avg.push((m, stem));
        }
        AvgCoordinator { cfg_dir, n_runs, avg, gate: Mutex::new(None) }
    }

    /// Throttled, contention-free refresh -- see the struct doc. Rebuild
    /// errors here are non-fatal (the next rebuild retries; `run_complete`
    /// surfaces persistent ones).
    pub fn poke(&self) {
        let Ok(mut last) = self.gate.try_lock() else { return };
        if last.map_or(false, |t| t.elapsed() < AVG_THROTTLE) {
            return;
        }
        let _ = rebuild_average(&self.cfg_dir, self.n_runs, &self.avg);
        *last = Some(Instant::now());
    }

    /// Unthrottled rebuild + promotion check, called once per finished (or
    /// `--resume`-skipped) run AFTER that run's own file has been promoted.
    /// Promotion happens iff THIS rebuild read all `n_runs` final files (see
    /// `rebuild_average`'s return-value doc for why the criterion must be the
    /// rebuild's own reads, not a fresh filesystem probe).
    pub fn run_complete(&self) -> std::io::Result<()> {
        let mut last = self.gate.lock().unwrap();
        let n_final = rebuild_average(&self.cfg_dir, self.n_runs, &self.avg)?;
        *last = Some(Instant::now());
        if n_final == self.n_runs {
            for (_, stem) in &self.avg {
                let partial = self.cfg_dir.join(format!("{stem}.csv.partial"));
                let final_p = self.cfg_dir.join(format!("{stem}.csv"));
                if partial.exists() && !final_p.exists() {
                    fs::rename(&partial, &final_p)?;
                }
            }
        }
        Ok(())
    }
}

/// The sink a driver hands to the sweep: a per-run `CsvSink` plus, when
/// `--n-runs > 1`, a poke to the shared averager after each event (the event's
/// rows are flushed to this run's file BEFORE the poke, so a rebuild triggered
/// by it can already see them on disk). With no coordinator this is exactly
/// the plain single-run `CsvSink` behaviour.
pub struct TeeSink<'a> {
    run: CsvSink,
    coord: Option<&'a AvgCoordinator>,
}

impl<'a> TeeSink<'a> {
    pub fn new(run: CsvSink, coord: Option<&'a AvgCoordinator>) -> Self {
        TeeSink { run, coord }
    }

    /// Promote this run's file, then let the coordinator rebuild (and, if this
    /// was the last outstanding run, promote the averages) -- strictly in that
    /// order, so the final rebuild always sees this run's final file.
    pub fn finish(self) -> std::io::Result<()> {
        self.run.finish()?;
        if let Some(c) = self.coord {
            c.run_complete()?;
        }
        Ok(())
    }
}

impl SweepSink for TeeSink<'_> {
    fn prefix_point(&self, step: i64, sigma_d: f64, sigma_v: f64, error: f64) {
        self.run.prefix_point(step, sigma_d, sigma_v, error);
        if let Some(c) = self.coord {
            c.poke();
        }
    }

    fn fork(&self, fork: ForkSeries) {
        self.run.fork(fork);
        if let Some(c) = self.coord {
            c.poke();
        }
    }
}

/// Outcome of running (or skipping) one `(case, ell, lam)` config -- shared by
/// both drivers for uniform logging. `run_index` is `Some(l)` for run `l` of an
/// `--n-runs` batch (so the L lines of one config are tellable apart), `None`
/// for a plain single run.
pub struct RunOutcome {
    pub case_label: String,
    pub ell: f64,
    pub lam: f64,
    pub run_index: Option<usize>,
    pub status: &'static str,
    pub elapsed: f64,
    pub dir: PathBuf,
    pub error: Option<String>,
}

pub fn log_outcome(o: &RunOutcome) {
    let run = match o.run_index {
        Some(l) => format!(" run={l:<3}"),
        None => String::new(),
    };
    match o.status {
        "skip" => println!("SKIP    case={:16} ell={:8.4} lam={:10.4}{}  (already done) -> {}", o.case_label, o.ell, o.lam, run, o.dir.display()),
        "ok" => println!("OK      case={:16} ell={:8.4} lam={:10.4}{}  elapsed={:7.2}s  -> {}", o.case_label, o.ell, o.lam, run, o.elapsed, o.dir.display()),
        _ => println!(
            "FAILED  case={:16} ell={:8.4} lam={:10.4}{}  elapsed={:7.2}s  error={}",
            o.case_label,
            o.ell,
            o.lam,
            run,
            o.elapsed,
            o.error.as_deref().unwrap_or("?")
        ),
    }
}

pub fn num_cpus_fallback() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}
