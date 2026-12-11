# Usage guide

<p align="center">

[Overview](../README.md) &nbsp;·&nbsp;
[Theory](theory.md) &nbsp;·&nbsp;
[**Usage**](usage.md) &nbsp;·&nbsp;
[Python API](api-python.md) &nbsp;·&nbsp;
[Rust API](api-rust.md)

</p>

Practical instructions for installing the project, running the notebooks, and
running the grid-search convergence study (Python or Rust) and its plotting
step. For *why* the code is structured this way, see
[`docs/theory.md`](theory.md).

## 1. Install

The project is a pip-installable package, `pikspy` (src-layout, `src/pikspy/`).
From the repo root:

```bash
pip install -e ".[notebooks]"
```

which installs the package itself (`numpy`, `matplotlib`, `pandas`, `tqdm`,
`sympy`, `threadpoolctl` for BLAS-thread pinning in the parallel grid-search
and the complexity benchmarks, and `ipython` for the notebook header) plus
the `notebooks` extra (`jupyter`, `imageio`, used by the active-learning
animation cells). Drop `.[notebooks]` for a package-only install (e.g. the
grid-search scripts don't need Jupyter).

Then start Jupyter from the repo root so the notebooks' relative `outputs/`
paths resolve.

The Rust port (`rust/`) is optional — only needed for large grid-search runs.
See §4.

## 2. Notebooks

Start Jupyter and open notebooks in the order given in the root
[`README.md`](../README.md#notebook-guide): the foundational tutorial series
(`simple_krr.ipynb` → `pi_krr.ipynb` → `1D_krr_vs_pi.ipynb` →
`2D_krr_vs_pi.ipynb` → `2D_active_learning.ipynb`) establishes the estimator
and uncertainty formulas; the `greedy_piks_*` series builds the two-phase
greedy algorithm on top and reproduces the paper's figures. Every notebook
imports from `pikspy` directly — no path hacking, since it's installed like
any other package once `pip install -e .` has run.

Generated figures/animations from a notebook run land under
`outputs/<notebook-name>/` — see [`docs/theory.md`](theory.md) for what each
plot means, and keep new notebooks' outputs under that same convention if you
add one.

## 3. Grid-search convergence study (Python)

`scripts/gridsearch_convergence.py` sweeps `(case, ell, lambda)` and, for each
combination, writes a `convergence.csv` tracking the physics-only-prefix and
several "forks" (see [`docs/theory.md` §5](theory.md#51-saturation-what-the-notebooks-and-gridsearch-scripts-actually-plot)).
It does **not** produce plots — that's a separate step (§5).

```bash
# Always run this first: tiny smoke test, checks the pipeline end to end.
python scripts/gridsearch_convergence.py --size SMALL

# In-between size, still laptop-friendly.
python scripts/gridsearch_convergence.py --size MEDIUM

# Full-scale (the default) -- NOT meant for a laptop, see §3.3 below.
python scripts/gridsearch_convergence.py --size BIG --n-jobs -1
```

### 3.1 Key flags

| Flag | Meaning |
|---|---|
| `--size {SMALL,MEDIUM,BIG}` | Problem-size preset (pool size, physics budget, fork budget — see `SIZE_PRESETS` in the script). `SMALL` also shrinks the ell/lambda grid to 2×2 and doubles as the smoke test. |
| `--cases 1D 1D_torus 2D 2D_torus` | Subset of cases to run. `2D_torus` always expands into two output labels, `2D_torus_partial` and `2D_torus_full` (partial vs. full Laplacian — see [`docs/theory.md` §6](theory.md#5-convergence-analysis)); the Python driver has no way to select just one (the Rust CLI does — see §4). |
| `--ell-values` / `--lam-values` | Override the (ell, lambda) grid directly, for all selected cases. |
| `--t-physics-max N` | Override just the physics-phase budget, on top of whatever `--size` sets everything else to. |
| `--t-values-max N` | Switch every fork to running its *own* fixed number of value-phase steps (`N`), rather than sharing a single global stopping point — see the `ForkBudget`/"two fork-budget modes" discussion in [`docs/theory.md`](theory.md). Forks then end at different global steps (`m + N`). Leave unset for the original shared-stopping-point behaviour. |
| `--n-ckpt N` | Number of log-spaced checkpoints recorded per trajectory (physics prefix and each fork). More gives a denser CSV, not a more *accurate* one — every checkpoint is an independent, exact `greedy_piks` call, not an approximation. |
| `--n-forks N` | Number of physics-budget forks per config (including `m=0`, plain KRR), picked log-spaced across the physics checkpoints. |
| `--output-dir DIR` | Where `<case_label>/ell_..._lam_.../convergence.csv` gets written (default `outputs/gridsearch`). |
| `--resume` | Skip a config whose `convergence.csv` already exists, instead of recomputing it. Off by default — a stale pre-fix run is never silently kept just because `--resume` happens to be set. |

### 3.2 Parallelism: `--n-jobs` vs `--fork-jobs`

Two independent knobs, for two different bottlenecks — pick whichever
matches the actual situation, not both by default:

- **`--n-jobs N`**: parallelizes across the `(case, ell, lambda)` *grid* —
  each config is dispatched to its own worker process. Use this when there
  are **many configs** to get through. Does nothing for a single huge config
  (a 1-item grid): all workers but one sit idle.
- **`--fork-jobs N`**: parallelizes *within* one config, across its forks —
  once a fork's physics-phase snapshot is frozen, its value-phase run is
  independent of every other fork's. Use this for **one huge config**
  (e.g. `--cases 2D --ell-values 1.0 --lam-values 1e-3 --fork-jobs -1`),
  where the forks collectively dominate the cost.

Both accept `-1` for "all CPU cores", default to `1` (sequential) — each
in-flight config/fork holds its own `O(pool_size × T)` array, so raising
these is a deliberate choice on a machine you can dedicate, not automatic.
Combining both (`N` grid workers × `F` forks each) can spawn up to `N×F`
processes at once and oversubscribe a shared machine; do this only
deliberately. Neither flag touches `greedy_piks` itself — its bordered-inverse
recursion is inherently sequential step-to-step; only BLAS's own automatic
threading of the `O(|X|t)` matvec runs underneath, which both flags pin to a
single thread per worker (via `threadpoolctl`) precisely so it doesn't
oversubscribe on top of the process-level parallelism.

### 3.3 A note on cost

A single `greedy_piks(..., max_steps=t)` checkpoint call costs `O(t^3)`
(the bordered-inverse update maintains a dense `(t,t)` system), **independent
of pool/grid size**. This is why checkpoints are sparse and log-spaced rather
than dense, and why `--size BIG` (the default) is explicitly not meant for a
laptop — e.g. `T_FORK_TOTAL=5000` with 15 forks measured ~30 minutes in the
originating notebook section. Use `--size SMALL` to verify the pipeline,
`--size MEDIUM` for a laptop-scale run, and `--size BIG`/`EXTRA` (Rust only,
see §4) with `--n-jobs`/`--fork-jobs` on a compute server.

## 4. Grid-search convergence study (Rust)

`rust/` is a from-scratch Rust port of the same sweep (see
[`docs/api-rust.md`](api-rust.md) and `rust/README.md` for what's ported and
how it was verified), built as a `gridsearch` binary, for speed on large
configs — roughly 2.8× faster single-threaded on a representative config, and
with an architecturally simpler parallelism model (one flag, no GIL, no
BLAS-oversubscription dance).

```bash
cd rust
cargo build --release
cargo test --release                          # run all correctness tests (no Python needed)
./target/release/gridsearch --size SMALL       # smoke test
./target/release/gridsearch --size MEDIUM --jobs -1     # laptop-scale, all cores
./target/release/gridsearch --size EXTRA --jobs -1      # ~2x BIG, dedicated machine only (Rust-only preset)
./target/release/gridsearch --cases 2D --ell-values 1.0 --lam-values 1e-3 --jobs -1
    # one huge config, all cores across both the grid and its forks
./target/release/gridsearch --size SMALL --t-values-max 5
    # every fork runs 5 of its own value steps -- see --help and ForkBudget's doc
./target/release/gridsearch --size EXTRA --cases 2D_torus_partial --jobs -1
    # only the partial-Laplacian operator, not both -- see below
./target/release/gridsearch --size MEDIUM --n-runs 10 --seed 42 --jobs -1
    # average each config over 10 randomised-start runs -- see §4.4
```

Flags mirror the Python script's 1:1 (`--cases`, `--ell-values`,
`--lam-values`, `--n-ckpt`, `--n-forks`, `--t-physics-max`, `--t-values-max`,
`--output-dir`, `--resume`, `--size`), except parallelism is a single
`--jobs N` flag (`-1` = all cores) instead of the Python script's
`--n-jobs`/`--fork-jobs` split — see `rust/README.md`'s module doc for why
that split isn't needed in Rust (no GIL, one shared `rayon` thread pool,
nested `par_iter` work-steals automatically). `--size` also has a fifth
preset, `EXTRA` (~2× `BIG` in every dimension), that exists **only** in the
Rust CLI — the whole point of the port is to make sizes intractable for
Python tractable, so `EXTRA` is where that headroom gets used; run it only on
a machine you can dedicate entirely to it.

**One difference from the Python driver**: `--cases` also accepts
`2D_torus_partial` and `2D_torus_full` directly, to run only that one
operator instead of both (`--cases 2D_torus` still runs both, as in Python —
there's just now a way to opt out of one). Useful to roughly halve the cost
of a large (`--size BIG`/`EXTRA`) run when only one operator is actually
needed — `2D_torus`'s two operators are otherwise always bundled together
(see `case_variants` in `rust/src/bin/gridsearch.rs`). Output layout and CSV
format are identical either way (`<output-dir>/2D_torus_partial/...` /
`.../2D_torus_full/...`, same as when both run together).

**Another Rust-only case**: `--cases 2D_disk` (expanding into
`2D_disk_full`/`_radial`/`_orthoradial`, same `--cases X`/`--cases X_variant`
pattern as `2D_torus` above), not in the default case list and with no Python
equivalent — see §4.5.

Output format (`convergence.csv`) is identical between the two
implementations — a plot or a downstream script never needs to know which one
produced a given CSV.

### 4.1 Pipelined forks and streamed output (Rust only)

The Rust pool driver differs from the Python original in *when* work is
dispatched and *when* results are written — worth knowing because it changes
the memory profile of a big run dramatically:

- **Forks are pipelined into the physics phase.** A fork is dispatched as soon
  as its own physics checkpoint is reached, not after the whole physics phase.
  Its frozen snapshot ($G$, cross-Gram, targets, warm-started variance —
  $O(m^2 + |X|m)$ doubles) is *moved into* that branch and dropped the moment
  it finishes. Python instead holds **every** snapshot alive until the physics
  phase ends, so its peak is the *sum* of all of them — tens of GB for a
  `--size EXTRA` config with ~30 forks. It also removes the long opening
  stretch where only the (sequential) physics phase works and every other core
  idles.
- **Each branch is appended to the CSV as soon as it finishes**, rather than
  the run being buffered and written once at the end — so a long run shows
  progress on disk, and a killed one leaves its partial results behind.

Memory then depends on `--fork-jobs`/`--jobs`: with fork-level splitting off
(`fork_jobs = 1`) each branch runs **inline** right after its checkpoint, so
exactly **one** snapshot is alive at a time — the strictest bound available.
With it on, branches overlap the remaining physics checkpoints, and the
snapshots of in-flight branches are alive; that stays small in practice
(physics checkpoints cost $O(k^3)$, and the largest snapshots are created last
with the most expensive checkpoints still to come for them to finish under),
but it is paced rather than hard-bounded. Use `--fork-jobs 1` on a
memory-starved machine.

Consequences for the output are covered in §7: rows come out interleaved and
branches out of `m` order (handled transparently by `plot_from_csv.py`), and a
run in progress lives in `convergence.csv.partial` until it completes.

### 4.2 Cross-compiling for a Linux server

If the machine you develop on can't run the target server's binaries
directly (e.g. building on macOS for an x86_64 Linux compute server), use
`cargo-zigbuild` rather than a VM/container:

```bash
brew install cargo-zigbuild zig   # once
cargo zigbuild --release --target x86_64-unknown-linux-musl
```

This produces a fully static ELF binary (`file
target/x86_64-unknown-linux-musl/release/gridsearch` reports "statically
linked") — copy it to the server and run it directly, no runtime/library
setup needed there. See `rust/README.md`'s "Cross-compiling" section for the
full explanation.

### 4.3 Grid-free (Newton) variant: the `gridsearch_grid_free` binary

The same two-phase greedy PIKS sweep, but each greedy step's point is chosen
by **continuous Newton maximization** of the uncertainty over the box
$[-1,1]^2$ instead of an argmax over a fixed candidate pool — the
grid-vs-continuous-optimization alternative of the paper's implementation appendix (see
[`docs/theory.md` §4](theory.md#4-efficient-implementation-two-update-lemmas),
"Grid vs. continuous acquisition"). Built as a second binary from the same
crate:

```bash
cd rust
cargo build --release
./target/release/gridsearch_grid_free --size SMALL                    # smoke test
./target/release/gridsearch_grid_free --size MEDIUM --jobs -1          # laptop-scale, all cores
./target/release/gridsearch_grid_free --ell-values 1.0 --lam-values 1e-3 --size BIG
./target/release/gridsearch_grid_free --size SMALL --restarts 24 --newton-iters 60
```

**Scope: the 2D flat case (`𝒟 = −Δ`, RBF kernel) only** — there the value,
physics, and value/physics-cross kernels are all radial in $\|a-b\|^2$, so
the kernel gradient and Hessian w.r.t. the candidate point (what Newton needs)
are clean closed forms; the torus/Matérn kernels are not, so they're out of
scope. There is therefore no `--cases` flag — every run is 2D.

It reuses `gridsearch.rs`'s machinery wherever nothing changes (the
shared helpers now live in `piks::cli`): the `--size` enum, config-directory
naming, the `convergence.csv` writer, and the run-outcome logging. The output
is the **identical `convergence.csv` schema**, so `scripts/plot_from_csv.py`
plots a grid-free run exactly the way it plots a pool run (§5).

Flags shared with the pool driver: `--ell-values`, `--lam-values`, `--n-ckpt`,
`--n-forks`, `--t-physics-max`, `--t-values-max`, `--output-dir` (default
`outputs/gridsearch_grid_free_rs`), `--resume`, `--size`, `--jobs`.
Grid-free-specific flags:

| Flag | Meaning |
|---|---|
| `--restarts N` | Newton restarts per continuous argmax (default 12). $\sigma^2$ is generically multimodal (implementation appendix of the paper), so several restarts are needed to hit the global max, not a local one. |
| `--newton-iters N` | Max Newton / gradient-ascent iterations per restart (default 50). |
| `--seed N` | PRNG seed for the restart points — a whole run is reproducible from it (default 0). |

**Cost / preset caveat.** A Newton step is far pricier than a pool argmax —
roughly $O(\text{restarts}\times\text{iters}\times t^2)$ per accepted point,
i.e. $O(\text{restarts}\times\text{iters}\times T^3)$ for a $T$-point phase,
with no $|X|$ term (there is no pool). The `--size` budgets here are therefore
a **separate, much smaller** table than the pool driver's (`SMALL` $T{=}8$,
`MEDIUM` $T{=}40$, `BIG` $T{=}120$, `EXTRA` $T{=}250$), and `--size`'s `n_eval`
field is just the resolution of the eval grid used to report the true error —
it is *not* a candidate pool. Parallelism (`--jobs`) is across the
`(ell, lambda)` grid only; a single config's physics phase is inherently
sequential and its forks run sequentially within the config. Consistent with
the paper's own conclusion, grid-free is a demonstrator of the continuous
method rather than the faster option in 1D/2D — "the grid wins in low
dimension."

### 4.4 Averaging over randomised restarts: `--n-runs` (pool driver only)

The very first greedy pick of a cold start is a **provable tie**: with no data,
every candidate's variance equals the same constant prior diagonal (the
kernels are stationary), so the argmax's "always take pool index 0" is pure
tie-breaking — an arbitrary corner of the domain, not information (see
[`docs/theory.md`](theory.md) and `greedy_piks`'s `first_idx` doc). A single
sweep therefore reports one arbitrary trajectory out of many equally valid
ones.

`--n-runs L` runs each config L times, each run drawing a different (equally
optimal) first index — one for the physics pool, one for the `m=0` fork's
value pool — and averages the L trajectories per `(series, step)`:

```bash
./target/release/gridsearch --size MEDIUM --n-runs 10 --seed 42 \
    --average-mode geometric arithmetic --jobs -1
```

| Flag | Meaning |
|---|---|
| `--n-runs L` | Independent runs per config (default 1 = historical behaviour, no randomisation, plain file layout). |
| `--seed N` | Base PRNG seed; run `l` draws from `seed ^ l·golden`. A whole batch is reproducible from it (default 0). |
| `--average-mode M...` | One or more of `geometric` (default) / `arithmetic`. The **first** listed gets the canonical `convergence.csv` name — the one `plot_from_csv.py` picks up — each additional one is written as `convergence-<mode>.csv`. Both come from the same single pass over the run files, so requesting both is free. |

Per config dir, the layout becomes: `convergence-<l>.csv` (run `l`, each
promoted from `.csv.partial` as it finishes) plus the averaged
`convergence.csv` — **rebuilt from the on-disk run files** (never accumulated
in memory) as runs stream, so it fills in live and survives kills, and
promoted from `.csv.partial` only once all L runs are complete. `--resume` is
per-run: a killed batch re-executes exactly the runs whose final files are
missing, and skipped runs still count toward the rebuilt average.

Prefer `geometric` when the point of the run is fitting slopes on log-log
plots: the geometric mean's fitted slope equals the mean of the runs' slopes,
while the arithmetic mean is pulled upward by the large early values and
distorts the exponent. Cells with a `<= 0` contributor (defensive; σ is
floored by λ > 0) fall back to arithmetic and are reported on stderr.

The per-run files are invisible to `plot_from_csv.py`'s literal globs — only
the canonical average is auto-plotted. To eyeball a single run, pass its file
explicitly (`plot_from_csv.py .../convergence-3.csv`), but note the PNGs land
under the directory-derived names either way.

Memory: fanning configs × L into the one task pool makes the grid "fuller",
which drives the existing `fork_jobs` heuristic to 1 — each in-flight run then
holds exactly one frozen physics snapshot, so L does **not** multiply peak
memory.

### 4.5 A fifth case: `2D_disk` (Rust-only, no Python equivalent)

`--cases 2D_disk` adds a unit-disk domain to the pool driver, isotropic
**Gaussian** kernel, with **three** physics operators — `2D_disk_full`,
`2D_disk_radial`, `2D_disk_orthoradial` — mirroring how `2D_torus` expands
into `2D_torus_partial`/`2D_torus_full` (§4, above). Bare `--cases 2D_disk`
runs all three; pass `--cases 2D_disk_radial` (etc.) to run just one.

- **`full`**: `D = -Δ` (the full Cartesian Laplacian), reusing `2D`'s kernel
  machinery unchanged (`kernel.rs`'s `pairwise_rbf`/`pairwise_operator_kernel`/
  `pairwise_operator_operator_kernel` are already domain-agnostic).
- **`radial`**: `D = +∂²/∂r²` — the raw (un-normalised) second radial
  derivative, no `(1/r)∂/∂r` correction term.
- **`orthoradial`**: `D = +∂²/∂θ²` — the raw second angular derivative, no
  `1/r²` normalisation. **`radial`+`orthoradial` ≠ `full`** by design — these
  are deliberately the literal polar second partials, not the properly-scaled
  Laplace-Beltrami pieces (`∂²_r+(1/r)∂_r` and `(1/r²)∂²_θ`) that would sum
  back to it.

Both new operators divide by `r²` in Cartesian form, so all three share one
**annulus** pool, `0.1 ≤ r ≤ 1` (not the full disk) — for comparability
(mirrors `2D_torus_partial`/`_full` sharing one pool) and to keep `full` out
of the near-origin region the other two can't touch. `orthoradial`'s kernel
diagonal is also **position-dependent** (`3r⁴/ℓ⁴+r²/ℓ²`, unlike every other
case in this codebase, which is stationary) — `greedy_piks` carries a
per-candidate diagonal array for exactly this case
(`piks::cases::Case::physics_diag_col`).

Test function for all three: `u(x,y) = xy·(1 − x² − y²)`, vanishing
identically on `r=1` (automatic homogeneous Dirichlet), with closed-form
`Δu=-12xy`, `∂²u/∂r²=2xy(1-6r²)/r²`, `∂²u/∂θ²=-4u` — none proportional to `u`
itself (unlike the square case's `sin(πx)sin(πy)`, a Laplacian eigenfunction),
so the physics and value signals carry genuinely different spatial patterns.

```bash
./target/release/gridsearch --cases 2D_disk --size MEDIUM --jobs -1
./target/release/gridsearch --cases 2D_disk_orthoradial --size MEDIUM --jobs -1
```

Not in the default `--cases` list (`1D 1D_torus 2D 2D_torus`) — opt in
explicitly. Combines with `--n-runs`/`--seed`/`--average-mode` (§4.4) like any
other case.

## 5. Plotting: `scripts/plot_from_csv.py`

Plotting is entirely separate from both sweep implementations and lives in
exactly one place, `scripts/plot_from_csv.py`, regardless of whether the
`convergence.csv` it reads was produced by the Python or the Rust sweep:

```bash
python scripts/plot_from_csv.py outputs/gridsearch
    # walk every case/config subfolder under this root and plot any
    # convergence.csv (or .partial) whose PNGs are missing or out of date

python scripts/plot_from_csv.py outputs/gridsearch_rs/2D/ell_1.0000e0_lam_1.0000e-3/convergence.csv
    # a single config; case label and (ell, lam) are read back out of the
    # parent directory names for the plot titles

python scripts/plot_from_csv.py outputs/gridsearch --show all
python scripts/plot_from_csv.py outputs/gridsearch --show convergence
    # also open each newly-written PNG of the requested kind in the OS image
    # viewer as it's produced (or, if it already exists and isn't
    # recomputed, open it as-is)

python scripts/plot_from_csv.py outputs/gridsearch --force
    # recompute and overwrite every PNG even if already up to date (e.g. after
    # a plotting-code change, to replace old-style plots)
```

**Watching a run in progress.** The Rust pool driver streams each branch to
`convergence.csv.partial` as it finishes (§4.1), and the plot script reads
those too — so re-running it against a live output directory shows the sweep
filling in. Incomplete data is tolerated: branches not yet written are simply
absent (the Phase-II panel is empty until the first one lands), and a trailing
row caught half-written is skipped. A config that has both a leftover
`.partial` and a completed `convergence.csv` uses the completed one.

Each config produces three PNGs next to its `convergence.csv`:

| File | Content |
|---|---|
| `phase1_sigma_D.png` | Standalone Phase-I plot: $\bar\sigma_{\mathcal D}$ (physics-pool uncertainty) vs. physics step. |
| `convergence.png` | Two panels: $\sigma_V$ (physics prefix + all forks — these connect exactly) and true error (physics prefix + all forks — these only roughly continue), both vs. global step. |
| `saturation_and_decay.png` | Double panel mirroring the notebooks' "Prefix and Phase-II decay curves" cell: left, the physics-only prefix vs. physics budget $m$; right, every fork's own Phase-II decay plotted against its *local* value step, `m=0` in bold black. |

A PNG is (re)generated when it is missing, when `--force` is given, or when it
is **older than the CSV it came from** — the last rule is what re-plots a
growing `.partial`, and what refreshes the plots once the finished
`convergence.csv` replaces it, instead of leaving a stale picture behind.
Up-to-date PNGs are left alone, so re-running over a directory of finished
configs costs nothing. A change to the *plotting code* isn't visible to that
check — that's what `--force` is for.

Fork colormaps use a **log-scale** norm (`matplotlib.colors.LogNorm`), because
`pick_fork_ms` picks forks log-spaced by construction — a linear norm would
bunch every fork but the largest visually into one end of the colorbar.

## 6. Output directory structure

```
outputs/
├── <notebook-name>/                       # figures/animations from a notebook run
│   └── ...
└── <gridsearch-output-dir>/                # e.g. gridsearch/, gridsearch_rs/
    └── <case_label>/                       # e.g. 1D, 1D_torus, 2D, 2D_disk_full/_radial/_orthoradial (Rust only), 2D_torus_partial, 2D_torus_full
        └── ell_<ell>_lam_<lam>/
            ├── convergence.csv             # steps, sigma_D, sigma_V, error -- see §7
            ├── phase1_sigma_D.png
            ├── convergence.png
            └── saturation_and_decay.png
```

plus, at the gridsearch output root, a single `gridsearch.log` (Python only)
tracing every configuration attempted with wall-clock time and status, in
completion order under `--n-jobs > 1`.

## 7. `convergence.csv` format

One row per `(series, step)`:

```
series,step,sigma_D,sigma_V,error
physics_prefix,0,4.0,1.0,1.234
physics_prefix,3,3.71,0.98,1.198
...
fork_m3,3,,0.98,1.198
fork_m3,7,,0.55,0.612
...
```

- `series`: `physics_prefix` (physics-only, no value points), or `fork_m<m>`
  for the fork anchored at physics budget `m`.
- `step`: global step (physics-only for `physics_prefix`; `m + t` for a
  fork's t-th value-phase checkpoint).
- `sigma_D`: only populated for `physics_prefix` rows (blank, not `0`, for
  forks — sigma_D is not defined once value queries start).
- `sigma_V`, `error`: populated for every row.

This is the format `scripts/gridsearch_convergence.py`'s `save_csv` and both
Rust drivers produce, and the only thing `scripts/plot_from_csv.py` reads —
see `load_series_from_csv`, its inverse.

**Row order is not part of the format.** The Rust pool driver *streams* its
rows as they are produced (§4.1), so its files have the series interleaved and
the branches in completion rather than `m` order. Every row carries its own
`series` key, and `load_series_from_csv` groups by it and sorts each series by
`step`, so a streamed file and a batch file reconstruct identical
trajectories. Don't write tooling that assumes the physical row layout.

**In-progress files.** The Rust pool driver writes to `convergence.csv.partial`
and renames it to `convergence.csv` only once the config completes, so
`--resume` never mistakes a half-finished run for a finished one. If a run is
killed, the `.partial` is left behind with everything computed so far.
`plot_from_csv.py` reads `.partial` files too, so a long sweep can be watched
while it runs (§5).
