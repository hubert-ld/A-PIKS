# Rust API reference

<p align="center">

[Overview](../README.md) &nbsp;·&nbsp;
[Theory](theory.md) &nbsp;·&nbsp;
[Usage](usage.md) &nbsp;·&nbsp;
[Python API](api-python.md) &nbsp;·&nbsp;
[**Rust API**](api-rust.md)

</p>

Function-by-function reference for the `piks` crate. This is a from-scratch
Rust port of exactly what `scripts/gridsearch_convergence.py` exercises at
runtime — see [`docs/theory.md`](theory.md) for the algorithm, and
[`rust/README.md`](../rust/README.md) for scope/correctness-methodology
details not repeated here (fixture-test strategy, the one known
floating-point tie-break discrepancy, performance numbers, build/cross-compile
instructions). [`docs/usage.md` §4](usage.md#4-grid-search-convergence-study-rust)
covers running the `gridsearch` CLI binary.

## Module map

| Module | Python equivalent |
|---|---|
| `greedy.rs` | `src/pikspy/greedy.py` |
| `kernel.rs` | `src/pikspy/kernel.py` (1D RBF), `src/pikspy/twod.py` (2D flat) |
| `torus.rs` | `src/pikspy/kernel.py`'s `matern_torus_*` |
| `torus2d.rs` | `src/pikspy/kernel.py`'s `matern_torus2d_*` |
| `synthetic.rs` | `src/pikspy/synthetic.py`, target functions from `src/pikspy/twod.py` |
| `cases.rs` | `setup_1D`/`setup_1D_torus`/`setup_2D`/`setup_2D_torus` |
| `sweep.rs` | `physics_prefix_and_forks`, `log_checkpoints`, `pick_fork_ms` |
| `cli.rs` | shared CLI helpers (size presets, CSV writer, run-outcome logging) for both driver binaries — no direct Python equivalent |
| `greedy_free.rs` | the grid-free (Newton) 2D acquisition — the continuous-optimization alternative of the implementation appendix; `greedy_piks_optimization.ipynb` is the loose Python analog |
| `sweep_free.rs` | grid-free analog of `physics_prefix_and_forks` (2D flat only) |
| `rng.rs` | dependency-free SplitMix64 PRNG (Newton restarts, `--n-runs` first-index draws) — no Python equivalent |

Two CLI binaries live under `rust/src/bin/`, auto-discovered by Cargo:
`gridsearch.rs` (the pool sweep, port of `gridsearch_convergence.py`'s
`main`/`parse_args`, see §7) and `gridsearch_grid_free.rs` (the grid-free
variant, §8).

## `greedy.rs` — efficient two-phase greedy PIKS

Direct port of `src/pikspy/greedy.py`; see [`docs/api-python.md`](api-python.md#pikspygreedy--efficient-two-phase-greedy-piks)
for what each function computes — the signatures below are the Rust
counterparts, `ndarray`-typed.

- `bordered_inverse_update(g_prev: &Array2<f64>, k_col: &Array1<f64>, c: f64, lam: f64) -> (Array2<f64>, Array1<f64>, f64)` — returns `(G_new, w, s)`.
- `variance_downdate(sigma2: &Array1<f64>, k_cross_prev: &Array2<f64>, k_new_col: &Array1<f64>, w: &Array1<f64>, s: f64) -> (Array1<f64>, Array1<f64>)` — returns `(sigma2_new, g)`.
- `quadratic_form_sigma2(kernel_diag: f64, k_cross: &Array2<f64>, g: &Array2<f64>) -> Array1<f64>` — brute-force ground truth / $\sigma_{\mathcal D}\to\sigma_V$ bridge, same role as the Python function. Stays scalar-`kernel_diag`: its one call site (`sweep.rs`) always uses `value_diag()`, which never varies by physics operator.
- `struct GreedyResult` — final `G`, `K_cross`, `sigma2_final`, `bar_sigma2_trace`, `selected_idx`, etc. (fields mirror the Python `GreedyResult` dataclass; see the source for the exact field list).
- `greedy_piks(pool_size: usize, kernel_diag: &Array1<f64>, kernel_col_fn: impl Fn(usize) -> Array1<f64>, lam: f64, eta: f64, norm_u_star: f64, max_steps: usize, warm_start: Option<(&Array2<f64>, &Array2<f64>)>, sigma2_init: Option<&Array1<f64>>, first_idx: Option<usize>, record_sigma2_trace: bool) -> (GreedyResult, ...)` — the single engine used for Phase I, Phase II, and (via `sweep.rs`) every case. Differences from the Python signature: the pool is passed as a size + closure (`kernel_col_fn(idx) -> column`) rather than an array plus a separate column-function, since Rust's per-case kernel functions are already closures over `self`; `G_init`/`cross_init` are combined into one `Option<(&G, &cross)>` tuple (`warm_start`) since they're always supplied or omitted together; the cost/acquisition-function machinery (`cost`, `tau`, `cost_budget`, `acquisition_fn` in Python) is **not ported** — not exercised by `gridsearch_convergence.py`, see the crate's scope note in `rust/README.md`. `kernel_diag` is per-candidate (`k(a,a)` for every pool point `a`), not a scalar: most cases are stationary and just broadcast a constant into it (`Case::physics_diag_col`'s default implementation), but `Case2DDisk`'s orthoradial operator genuinely needs a non-constant array — see `cases.rs`'s entry below. One Rust-only addition: `first_idx` overrides the argmax for the very first step of a COLD start only (inert on warm starts and later steps), where the pool's variances are all the same constant prior diagonal and every candidate is an equally optimal maximiser — the basis of the driver's `--n-runs` randomised-restart averaging. `None` reproduces the historical index-0 pick exactly.

## `kernel.rs` — 1D RBF and 2D flat kernels

Direct port of `src/pikspy/kernel.py`'s RBF section and `src/pikspy/twod.py`'s kernel
section.

- `rbf_kernel_matrix(x: &[f64], y: &[f64], ell: f64) -> Array2<f64>`
- `rbf_d2_matrix(x: &[f64], z: &[f64], ell: f64) -> Array2<f64>` — value/physics cross term.
- `rbf_d12_matrix(z1: &[f64], z2: &[f64], ell: f64) -> Array2<f64>` — physics/physics term.
- `rbf_col(pool: &[f64], idx: usize, ell: f64) -> Array1<f64>` — single value-kernel column, for `greedy_piks`'s per-step scan.
- `rbf_d12_col(pool: &[f64], idx: usize, ell: f64) -> Array1<f64>` — single physics-kernel column.
- `pairwise_rbf(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64>` — 2D Gaussian Gram matrix (`Point2 = [f64; 2]`).
- `pairwise_operator_kernel(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64>` — 2D value/Laplacian cross kernel.
- `pairwise_operator_operator_kernel(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64>` — 2D Laplacian/Laplacian kernel.
- `pairwise_rbf_col(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64>`, `pairwise_operator_operator_col(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64>` — single-column versions for `greedy_piks`.

Rust-only (no Python counterpart), for `2D_disk_radial`/`2D_disk_orthoradial`
(`cases::Case2DDisk`, `DiskOperator::Radial`/`Orthoradial`): the same
isotropic Gaussian, but with the raw polar operators $D=\partial^2/\partial
r^2$ / $D=\partial^2/\partial\theta^2$ instead of the Cartesian Laplacian —
**not** translation-invariant (depend on absolute position, not just
$p-q$), derived via chain rule + sympy and cross-checked against finite
differences in `rust/tests/disk_operators.rs`:

- `pairwise_operator_kernel_radial`/`pairwise_operator_kernel_orthoradial(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64>` — value/physics cross, $D$ on the second argument only.
- `pairwise_operator_operator_kernel_radial`/`pairwise_operator_operator_kernel_orthoradial(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64>` — physics/physics, $D$ on both arguments (general pair, not just the diagonal — a degree-4 polynomial in $p\cdot q$; needed for `physics_col`'s O(n) per-step scan).
- `pairwise_operator_operator_col_radial`/`pairwise_operator_operator_col_orthoradial(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64>` — single-column versions.
- At coincidence (`p=q=a`, `R=|a|`): radial's diagonal is the constant `3/ell⁴`; orthoradial's is `3R⁴/ell⁴+R²/ell²` — genuinely position-dependent, the reason `Case::physics_diag_col` exists (see below).

## `torus.rs` — 1D torus Matérn kernel (nu=7/2 hardcoded)

Port of `src/pikspy/kernel.py`'s `matern_torus_*` functions, specialized to
`nu=7/2` (the notebooks' default) rather than taking `nu` as a runtime
parameter — see the module's own doc comment for how the closed form was
generated (raw sympy differentiation + AST walk, not `RustCodePrinter`, which
was found to silently mis-parenthesize — see `rust/README.md`'s
"Correctness methodology") and verified (fixture tests against the actual
Python output, including exactly-coincident points).

- `matern_torus_k(x: f64, y: f64, ell: f64, L: f64) -> f64` — value/value kernel.
- `matern_torus_d2(x: f64, y: f64, ell: f64, L: f64) -> f64` — value/physics cross term, $D=d^2/dy^2$.
- `matern_torus_d22(x: f64, y: f64, ell: f64, L: f64) -> f64` — physics/physics term, $D$ on both arguments.

## `torus2d.rs` — 2D torus Matérn kernel (nu=7/2 hardcoded)

Port of `src/pikspy/kernel.py`'s `matern_torus2d_*` functions. Coincident-point
(`p=q`) limits are handled the same way as the Python source: the raw
(fast, unsimplified) symbolic derivative is evaluated everywhere except
exactly-coincident points, which use a separately precomputed limit
(computed offline in Python via `sympy.limit` and hard-coded here as
literal constants — no runtime symbolic computation in the Rust binary
at all, unlike `torus.rs`/`src/pikspy/kernel.py`, which still call into `sympy`
lazily at first use for a given `nu`).

- `matern_torus2d_k(p: Point2, q: Point2, ell: f64, L: f64) -> f64` — value/value kernel.
- `matern_torus2d_d2(axis: usize, p: Point2, q: Point2, ell: f64, L: f64) -> f64` — value/physics cross term, single-axis Laplacian component on `q` (`axis=0` or `1`; sum both for the full Laplacian).
- `matern_torus2d_d22(axis1: usize, axis2: usize, p: Point2, q: Point2, ell: f64, L: f64) -> f64` — physics/physics term, one same/cross-axis component on both points (sum all four combinations for the full Laplacian).

## `synthetic.rs` — ground-truth target functions

Port of `src/pikspy/synthetic.py` plus the target functions embedded in
`gridsearch_convergence.py`'s `setup_1D_torus`/`setup_2D`/`setup_2D_torus`
(which live in `src/pikspy/twod.py` and inline lambdas in the Python script, not a
single module there):

- `u_star_1d(x: f64) -> f64`, `u_star_prime_1d(x: f64) -> f64` — 1D case target and its derivative.
- `u_star_1d_torus(x: f64) -> f64`, `u_star_prime_1d_torus(x: f64) -> f64` — 1D torus case target and derivative.
- `sin_product_solution(p: Point2) -> f64`, `harmonic_solution(p: Point2) -> f64`, `laplacian_sin_product(p: Point2) -> f64` — 2D case target components (ported from `src/pikspy/twod.py`).
- `u_star_2d_torus(p: Point2) -> f64`, `dxx_u_star_2d_torus(p: Point2) -> f64`, `full_laplacian_u_star_2d_torus(p: Point2) -> f64` — 2D torus case target and its two physics-operator variants (partial/full Laplacian).
- `u_star_2d_disk(p: Point2) -> f64`, `laplacian_u_star_2d_disk(p: Point2) -> f64` — Rust-only (no Python counterpart): `2D_disk`'s test function `xy(1-x²-y²)` and its closed-form Laplacian `-12xy`, checked against finite differences in `rust/tests/disk_case.rs`.
- `d2r_u_star_2d_disk(p: Point2) -> f64`, `d2theta_u_star_2d_disk(p: Point2) -> f64` — Rust-only: the same test function's raw `∂²/∂r²` (`2xy(1-6r²)/r²`) and `∂²/∂θ²` (collapses to exactly `-4·u_star_2d_disk(p)`) — the `2D_disk_radial`/`2D_disk_orthoradial` targets, checked against finite differences in `rust/tests/disk_operators.rs`.

## `cases.rs` — per-case wiring via the `Case` trait

Where Python represents a case as a `dict` of pools + kernel closures
(`cfg`, built fresh per call by `build_cfg` because closures aren't
picklable across a process boundary — see that function's docstring), Rust
uses a `Case` trait implemented once per case, so `sweep::physics_prefix_and_forks`
is written **once**, generic over `Case`, instead of once per case:

```rust
pub trait Case {
    type Point: Copy;
    fn z_pool(&self) -> &[Self::Point];       // physics candidate pool
    fn x_pool(&self) -> &[Self::Point];       // value candidate pool
    fn eval_grid(&self) -> &[Self::Point] { self.x_pool() }
    fn physics_diag(&self) -> f64;
    fn physics_diag_col(&self) -> Array1<f64> { /* default: broadcast physics_diag() */ }
    fn value_diag(&self) -> f64;
    fn omega(&self) -> f64;
    fn lam(&self) -> f64;
    fn physics_col(&self, idx: usize) -> Array1<f64>;
    fn value_col(&self, idx: usize) -> Array1<f64>;
    fn cross_gram(&self, eval: &[Self::Point], selected: &[Self::Point]) -> Array2<f64>;
    fn value_gram(&self, eval: &[Self::Point], selected: &[Self::Point]) -> Array2<f64>;
    fn target_val(&self, pts: &[Self::Point]) -> Array1<f64>;
    fn target_phys_scaled(&self, pts: &[Self::Point]) -> Array1<f64>; // sqrt(omega) * D[u*](pts)
}
```

Five implementations, one per case, `Point = f64` for the 1D cases and
`Point2 = [f64; 2]` for the 2D ones:

- `Case1D::new(ell, lam, n_pool)` — RBF kernel, $\mathcal D=d/dx$, `omega=1`.
- `Case1DTorus::new(ell, lam, n_pool)` — Matérn torus kernel, $\mathcal D=\Delta$; `omega` is derived so `physics_diag() == 16.0` by construction (matches `setup_1D_torus`).
- `Case2D::new(ell, lam, n_side)` — 2D RBF, $\mathcal D=-\Delta$, `omega=1`.
- `Case2DTorus::new(ell, lam, n_side, operator: Operator2D)` — 2D Matérn torus, `operator` selects `Operator2D::Partial` ($\partial_x^2$) or `Operator2D::Full` ($\Delta$); `omega` derived so `physics_diag() == 16.0` by construction (matches `setup_2D_torus`).
- `Case2DDisk::new(ell, lam, n_side, operator: DiskOperator)` — **Rust-only,
  no Python counterpart.** Unit-disk domain, same 2D RBF kernel as `Case2D`,
  `omega=1`. `DiskOperator` selects `Full` ($\mathcal D=-\Delta$, reusing
  `kernel.rs`'s isotropic-Gaussian functions unchanged), `Radial`
  ($\mathcal D=+\partial^2/\partial r^2$), or `Orthoradial`
  ($\mathcal D=+\partial^2/\partial\theta^2$) — the latter two are the raw
  polar second partials, **not** the properly-scaled pieces that would sum
  back to `Full`. Pool is a private `disk_annulus_grid(n_side, DISK_R_MIN)`
  helper (`DISK_R_MIN=0.1`): `Case2D`'s square grid filtered to
  `DISK_R_MIN² ≤ x²+y² ≤ 1` (deterministic, no RNG; excludes a neighbourhood
  of the origin because `Radial`/`Orthoradial`'s Cartesian forms divide by
  `r²` — all three operators share this one annulus pool, mirroring how
  `Case2DTorus`'s `Partial`/`Full` share one pool; `cli::sizes_for` uses a
  larger `n_side` for `2D_disk` than for `2D` at the same preset to
  compensate for the smaller filtered pool). `physics_diag()` **panics** for
  `Orthoradial` (its diagonal is position-dependent, `3r⁴/ℓ⁴+r²/ℓ²` — not a
  single valid scalar); `physics_diag_col()` is overridden for `Orthoradial`
  to compute it per pool point, and inherits the default (broadcasting the
  scalar) for `Full`/`Radial`, both of which are genuinely constant
  (`8/ℓ⁴`/`3/ℓ⁴`). Target functions dispatch on `operator` too:
  `synthetic::u_star_2d_disk` (`target_val`, all three) paired with
  `laplacian_u_star_2d_disk`/`d2r_u_star_2d_disk`/`d2theta_u_star_2d_disk`
  (`target_phys_scaled`).

## `sweep.rs` — the generic sweep

Port of `physics_prefix_and_forks`, `log_checkpoints`, and `pick_fork_ms`
from `gridsearch_convergence.py`; written once, generic over `Case`, so it
runs unchanged for all four cases. See
[`docs/theory.md` §4–5](theory.md#2-pointwise-uncertainty-certificates)
for what the physics-prefix/fork split and the $\sigma_{\mathcal D}$/$\sigma_V$
split mean.

- `log_checkpoints(t_max: usize, n: usize) -> Vec<usize>` — `n` log-spaced integer checkpoints in `[1, t_max]`, deduplicated.
- `pick_fork_ms(phys_ckpts: &[usize], n_forks: usize) -> Vec<usize>` — a representative subset of the physics checkpoints, plus `m=0`.
- `enum ForkBudget { Total(usize), PerFork(usize) }` — the Rust equivalent of the Python script's `t_values_max: Option<int>`, made an explicit two-variant enum rather than an optional int:
  - `Total(t_fork_total)`: every fork shares the same global stopping point (`t_fork_total - m` value-phase steps each) — the original/default behaviour.
  - `PerFork(t_values_max)`: every fork gets exactly `t_values_max` of its *own* value-phase steps, regardless of `m` — branches end at different global steps `m + t_values_max`.
  - `.n_val_max(m: usize) -> usize` — resolves a fork's step budget under either variant (`0` means "skip this fork").
- `struct PhysicsPrefix { steps, sigma_d, sigma_v, error }`, `struct ForkSeries { m, steps, sigma_v, error }`, `struct SweepResult { physics_prefix, forks }` — the Rust equivalent of Python's `series: dict[str, dict]`, typed instead of dict-shaped; `forks` is always sorted by `m` ascending regardless of completion order under `fork_jobs > 1` (forks may finish out of order under `rayon`'s work-stealing, mirroring the Python `ProcessPoolExecutor` version's `as_completed`-then-resort pattern).
- `trait SweepSink: Sync` — where the sweep streams results as they are produced: `prefix_point(step, sigma_d, sigma_v, error)` per physics checkpoint, `fork(ForkSeries)` per finished branch. Two guarantees: a branch anchored at `m` is only dispatched *after* `prefix_point(m)` (so the prefix is always on record up to any branch's anchor), and each `fork` call carries one complete branch. Branches arrive in **completion order, not `m` order**, interleaved with prefix points — implementations must not assume a global ordering.
- `physics_prefix_and_forks_streaming<C: Case + Sync, S: SweepSink>(case, t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs, run_seed: Option<u64>, sink: &S)` — the **streaming core**, and the one real behavioural difference from the Python original. Phase I runs sequentially, but each fork is dispatched **as soon as its own physics checkpoint is reached**, with its frozen snapshot (`G`, cross-Gram, physics targets, warm-started variance — `O(m² + |X|m)` doubles) *moved into* the task, so it is dropped the instant that branch finishes. Python instead keeps every snapshot alive in a dict until the whole physics phase ends, then dispatches: that both peaks at the *sum* of all snapshots (tens of GB for a large `--size EXTRA` config with ~30 forks) and leaves every core but one idle through a long physics-only opening stretch. Memory here is therefore "snapshots of branches still in flight": with `fork_jobs <= 1` each branch runs **inline** right after its checkpoint, so exactly **one** snapshot is alive at a time (the strictest bound available); with `fork_jobs > 1` branches overlap the remaining physics checkpoints via `rayon::scope` — paced (physics checkpoints cost `O(k³)` and the *largest* snapshots are created last, with the most expensive checkpoints still to come for them to finish under) but not hard-bounded, so `--fork-jobs 1` is the fallback on a memory-starved machine. `run_seed` (for `--n-runs`): when `Some`, the two cold-start first indices (physics pool; `m=0` fork's value pool) are drawn from it ONCE, up front, and the same values passed to every checkpoint call — drawing per call would break the nested-prefix property the independent-checkpoint design relies on. The batch `physics_prefix_and_forks` wrapper always passes `None`, which is what keeps the fixture tests pinned to the Python reference.
- `physics_prefix_and_forks<C: Case + Sync>(case, t_physics_max, fork_budget, n_ckpt, n_forks, fork_jobs) -> SweepResult` — the **batch API**, a thin wrapper that buffers the streamed output into a `SweepResult` (re-sorting `forks` by `m` for determinism). Kept for callers that want the whole result in memory — the fixture tests, and anything comparing against the Python reference. Long/large runs should prefer the streaming form.
- (private) `run_one_fork(...)` — one fork's Phase-II run; the `_run_one_fork` counterpart, called inline or from a `rayon::scope` task.

## `rust/src/bin/gridsearch.rs` — the CLI binary

A separate binary from the `piks` library crate, auto-discovered by Cargo
from `src/bin/` (no `[[bin]]` table needed — the binary name matches the
filename). Port of `gridsearch_convergence.py`'s
`main`/`parse_args`/`run_one_config`.

Key differences from the Python driver, both explained in the module's own
doc comment:

- **One parallelism flag, `--jobs`**, instead of Python's `--n-jobs` /
  `--fork-jobs` split. A single `rayon` global thread pool
  (`rayon::ThreadPoolBuilder::build_global`, sized once in `main`) is shared
  by both the grid dispatch and the fork dispatch inside
  `sweep::physics_prefix_and_forks`, via ordinary work-stealing — no GIL, no
  unpicklable-closure workaround, and `ndarray` isn't linked against a BLAS
  backend here, so there's no second, hidden threading layer to worry about
  oversubscribing. Fork-level splitting inside one config is only enabled
  (`fork_jobs = jobs` rather than `1`) when the grid alone has *fewer* ready
  configs than `jobs` — see the `fork_jobs` computation in `main` for why
  (ready configs already keep every thread busy via work-stealing on their
  own; splitting their forks too would just add task-management overhead).
- **A fifth `--size` preset, `Extra`** (~2× `Big` in every dimension) — exists
  only here, no Python equivalent; see `sizes_for`'s `Size::Extra` arm and
  its doc comment.
- **`--cases` accepts `2D_torus_partial`/`2D_torus_full` directly**, not just
  the bundled `2D_torus` — no Python equivalent (the Python driver always
  runs both operators together when `2D_torus` is selected, with no way to
  pick just one). `case_family(case) -> &str` normalises any of
  `{2D_torus, 2D_torus_partial, 2D_torus_full}` to `"2D_torus"` for
  `sizes_for`/`run_one_config`'s dispatch (both operators share `Case2DTorus`'s
  sizing and construction), while `case_variants(case) ->
  Vec<(String, Option<Operator2D>)>` decides which operator(s) actually run:
  both for `2D_torus`, just one for the two granular names. Useful to roughly
  halve the cost of a large (`Big`/`Extra`) run when only one operator is
  needed.
- **`--n-runs L` / `--seed` / `--average-mode`** — averaging over randomised
  restarts, no Python equivalent (see
  [`docs/usage.md` §4.4](usage.md#44-averaging-over-randomised-restarts---n-runs-pool-driver-only)):
  each config is fanned out into L ordinary tasks (`ConfigTask.run_index`)
  sharing one `Arc<AvgCoordinator>`, so the existing global pool /
  `fork_jobs` heuristic / `par_iter` dispatch absorb the L runs with no new
  budget concept — and since a fuller grid drives `fork_jobs` to 1, L does
  not multiply peak memory. Run `l` derives its sweep seed as
  `seed ^ l·golden` and its own resume check (`convergence-<l>.csv`); skipped
  runs still call `run_complete` so their on-disk data counts toward the
  average.
- `fmt_param(x: f64) -> String` formats config-directory floats as
  `{:.4e}` rather than Python's `%.4g` — not required to byte-match, just a
  stable, readable, collision-resistant fragment for any magnitude (see
  `scripts/plot_from_csv.py`'s `parse_config_dir`, which parses either
  naming convention).

Everything else (flag names, defaults, `--resume` skip logic, log-line
format, `convergence.csv` schema) mirrors the Python script 1:1 — see
[`docs/usage.md` §4](usage.md#4-grid-search-convergence-study-rust) for the
CLI usage and flag table.

## `cli.rs` — shared driver helpers

The pieces genuinely identical between the pool and grid-free drivers,
factored into the library so the second binary reuses them verbatim rather
than copying:

- `enum Size { Small, Medium, Big, Extra }` — the `--size` flag enum (clap `ValueEnum`). The *meaning* of a preset differs between drivers (`sizes_for` here is the pool tuning; the grid-free driver has its own, much smaller `sizes_free`), but the flag/enum is shared.
- `struct Sizes { n, t_physics_max, t_fork_total }`, `sizes_for(case, size) -> Sizes` — the pool driver's size table.
- `default_ell_values(case) -> Vec<f64>`, `DEFAULT_LAM_VALUES: [f64; 4]` — default grids.
- `case_family(case) -> &str`, `case_variants(case) -> Vec<(String, Option<Operator2D>)>` — the `2D_torus{,_partial,_full}` expansion (see §7).
- `fmt_param(x) -> String`, `config_dir(root, case_label, ell, lam) -> PathBuf` — config-directory naming.
- `write_csv(path, &SweepResult) -> io::Result<()>` — the batch `convergence.csv` writer (`series,step,sigma_D,sigma_V,error`; `sigma_D` blank for fork rows), used by the grid-free driver. Both drivers emit the identical schema, so `scripts/plot_from_csv.py` reads either the same way.
- `struct CsvSink` — the **streaming** writer (a `sweep::SweepSink`) used by the pool driver: appends rows as they are produced, flushing after every prefix point and every finished branch. `CsvSink::create(cfg_dir, stem)` opens `<stem>.csv.partial` and writes the header (`stem` is `convergence` for a single run, `run_stem(l)` = `convergence-<l>` for run `l` of an `--n-runs` batch); `finish()` flushes, surfaces any write error deferred during streaming (the `SweepSink` methods can't return a `Result`, so a mid-run failure such as a full disk is recorded and raised here rather than silently dropping rows), and renames the file to `convergence.csv`. That rename is what keeps `--resume` honest: it tests for `convergence.csv`, so it can never mistake a truncated in-progress file for a finished config, while a killed run still leaves its partial results on disk to inspect.
- `struct RunOutcome { case_label, ell, lam, run_index, status, elapsed, dir, error }`, `log_outcome(&RunOutcome)` (shows `run=<l>` for `--n-runs` batches), `num_cpus_fallback() -> usize`.
- **`--n-runs` averaging** (all in `cli.rs`): `enum AverageMode { Geometric, Arithmetic }`; `run_stem(l) -> String` (the per-run CSV stem — the rebuild CONSTRUCTS its input names from it rather than globbing, so it can never ingest its own output or a mode-suffixed average as a run); `struct AvgCoordinator` — one per config, shared by its L run-tasks via `Arc`, owning the average files' lifecycle: `poke()` (throttled, `try_lock`, called on every sink event) and `run_complete()` (unthrottled, called after each run's own promotion) both rebuild the average **from the on-disk run files** — a streaming pass holding only a per-`(series, step)` `(count, sum, sum-of-logs)` summary, never the runs' rows — and write it wholesale via temp-file + rename. Promotion of the average to `convergence.csv` happens iff the rebuild itself read all L final files (the criterion is the rebuild's own reads, never a fresh filesystem probe — a run promoted mid-rebuild could otherwise bless an average that missed it); `struct TeeSink` — the `SweepSink` the pool driver hands to the sweep: a per-run `CsvSink` plus an optional coordinator poke after each event (rows are flushed to disk before the poke, so the triggered rebuild can already see them).

## `greedy_free.rs` — grid-free (Newton) 2D acquisition

The continuous-optimization alternative of the implementation appendix ("Maximising the
acquisition: grid versus continuous optimisation"), for the **2D flat case
only** (`𝒟 = −Δ`, RBF). Where `greedy.rs` scans a pool and maintains the whole
pool's variance array by the rank-one downdate, this module *maximizes*
$\sigma_{t-1}^2(a)$ over the continuum by safeguarded Newton with restarts; the
running Gram inverse `G` is still grown by the exact same
`greedy::bordered_inverse_update`.

- `enum Rep { Value, Physics }` — which representer a point carries; the kernel between two points is one of three radial profiles keyed on the pair of kinds.
- `kernel_full(probe, anchor, ell2, omega, a, b) -> (f64, [f64;2], [[f64;2];2])` — value, gradient and Hessian (w.r.t. `a`) of the kernel between a probe rep at `a` and an anchor rep at `b`, from a closed-form radial profile $(f(s), f'(s), f''(s))$ in $s=\|a-b\|^2$ via the chain rule ($\nabla_a s = 2(a-b)$, $\nabla_a^2 s = 2I$). The three profiles match `kernel::pairwise_rbf` (value/value), `pairwise_operator_kernel` (value/physics cross, ×√ω) and `pairwise_operator_operator_kernel` (physics/physics, ×ω) at `dim=2` — pinned by the `profiles_match_case2d_grams` test.
- `kernel_val(...)` — just the scalar value (for growing `G`).
- `struct GreedyFree2D` — the engine: holds the selected representers + kinds and the running `G`. Key methods: `new(...)` / `warm_from_physics(...)` (fork warm start from a frozen physics phase); `acquisition(probe, kappa, a) -> (sigma2, grad[2], hess[2][2])` (the implementation appendix's uncertainty gradient/Hessian lemma — $\nabla\sigma^2 = -2 J_a^\top m_a$, $\nabla^2\sigma^2 = -2 J_a^\top G J_a - 2\sum_i (m_a)_i \nabla^2 k_i$); `acquisition_val(...)` (value only, for the line search); `max_sigma2(probe, kappa, tag)` (multi-restart safeguarded projected Newton — a "peek", no mutation); `select_next(probe, kappa, tag)` (maximize, append, extend `G`). A tiny inlined SplitMix64 supplies deterministic restart points (no `rand` dependency).

## `sweep_free.rs` — grid-free 2D sweep

- `struct NewtonOpts { restarts, newton_iters, seed }` — the continuous-optimizer budget.
- `physics_prefix_and_forks_2d_free(ell, lam, n_side_eval, t_physics_max, fork_budget, n_ckpt, n_forks, opts) -> SweepResult` — grid-free analog of `sweep::physics_prefix_and_forks` for `Case2D`. Runs the physics phase once (Newton, sequential), snapshotting at each fork budget, then each value fork (Newton, warm-started). Reuses `Case2D` wholesale for everything that isn't the selection — the targets (`target_val`/`target_phys_scaled`) and the kernel blocks (`cross_gram`/`value_gram`) used to evaluate the true error on the eval grid (a pure diagnostic here, *not* a candidate pool). `sigma_V` is read off as a second Newton maximization over value representers — the continuous analog of the pool `sup_a`. Emits the same `SweepResult` the pool sweep does.

## §8 — `rust/src/bin/gridsearch_grid_free.rs` (the grid-free CLI binary)

The second auto-discovered binary. 2D-only, so no `--cases` flag; reuses
`piks::cli` for the size enum, config-dir naming, CSV writer and
logging. Adds `--restarts`, `--newton-iters`, `--seed`; defines its own small
`sizes_free` table (Newton steps are far pricier than a pool argmax — see
[`docs/usage.md` §4.3](usage.md#43-grid-free-newton-variant-the-gridsearch_grid_free-binary)).
Parallelism (`--jobs`) is across the `(ell, lambda)` grid only. Output is the
identical `convergence.csv` schema, so `scripts/plot_from_csv.py` handles it
unchanged.

## Tests

`rust/tests/torus1d_fixture.rs`, `torus2d_fixture.rs` — kernel formulas alone,
checked against `pikspy.kernel`'s actual output at generated points (including
exactly-coincident pairs). `rust/tests/sweep_fixture.rs` — the whole pipeline
(case wiring + greedy engine + forking) checked against
`physics_prefix_and_forks`'s actual output for all 4 cases; uses a looser
tolerance on the *error* series specifically, because of the one known
floating-point tie-break discrepancy documented in `rust/README.md`. All
fixture data is checked in (generated once from the real Python functions);
`cargo test --release` needs no Python to run.

`rust/tests/grid_free.rs` — the grid-free path. Its analytic kernel
point-derivatives are the delicate part, so they're pinned two ways: the
kernel *values* must match `Case2D`'s own Gram functions exactly
(`profiles_match_case2d_grams`), and the acquisition's gradient/Hessian must
match central finite differences (`gradient_matches_finite_differences`,
`hessian_matches_finite_differences`). Plus the bordered-update wiring
($G(K+\lambda I)=I$, `bordered_update_maintains_inverse`) and two end-to-end
sweep sanity checks (finite/positive/monotone output, and that the m=0 value
phase actually drives the error down). No Python needed.

`rust/tests/disk_case.rs` — `Case2DDisk` has no Python reference to pin
against (Rust-only case), so verification is self-contained: a
finite-difference check of `u_star_2d_disk`'s closed-form Laplacian, that
`u_star_2d_disk` vanishes on the unit circle, that the filtered pool stays
inside the annulus (both the outer disk boundary and the inner `r_min`
exclusion) and drops the square's corners, that every size preset's
filtered pool stays larger than its own selection budget (regression test for
an out-of-bounds panic hit during development when `sizes_for` reused `2D`'s
`n_side` verbatim), and a smoke end-to-end sweep (finite, non-negative,
non-increasing `sigma_D`) parametrized over all three `DiskOperator` variants.

`rust/tests/disk_operators.rs` — the `Radial`/`Orthoradial` kernel formulas
are the most delicate closed forms in the crate (position-dependent,
degree-4-polynomial physics/physics blocks — see `kernel.rs`'s entry above),
so every one is independently re-verified against finite differences taken
directly from the literal polar definitions (perturb a point along its own
frozen radial direction, or rotate it about the origin, for
`∂²/∂r²`/`∂²/∂θ²` respectively) rather than trusting the closed forms'
algebra: the cross kernels, the physics/physics kernels (via a *nested*
finite difference — fix one point, finite-difference the other, then
finite-difference the result over the first), a `p↔q` symmetry check, the
coincident-point diagonal against the closed general formula *and* against
`Case2DDisk::physics_diag_col`'s per-pool-point values directly (the test
that would have caught a real hand-derivation error — the diagonal was
initially miscomputed as `4R⁴/ell⁴+R²/ell²` instead of the correct
`3R⁴/ell⁴+R²/ell²`), and the target-function derivatives
(`d2r_u_star_2d_disk`/`d2theta_u_star_2d_disk`). No Python needed.
