#!/usr/bin/env python3
"""Generate the three per-config plots (phase1_sigma_D.png, convergence.png,
saturation_and_decay.png) from a `convergence.csv`.

This is the SINGLE home for all plotting code in this project -- deliberately
not duplicated into `gridsearch_convergence.py` (which only writes
`convergence.csv`, nothing else) so a colormap/styling change only ever needs
making once. `convergence.csv` is the same format whether it was written by
`gridsearch_convergence.py` or by the Rust port (`rust/`'s `gridsearch`
binary, see `rust/src/bin/gridsearch.rs`): the heavy sweep can run in either language,
and plotting -- not a bottleneck at any problem size, since the CSV only
holds the log-spaced checkpoints, a few dozen to a few hundred rows -- always
happens here afterward.

Row order is not assumed: the Rust driver streams each branch out as soon as
it finishes, so its files have the series interleaved and the branches out of
`m` order (see `load_series_from_csv`).

Runs still in progress are plotted too. The Rust driver writes to
`convergence.csv.partial` until a config completes (then renames it to
`convergence.csv`), so a long sweep can be watched as it goes: both names are
picked up, incomplete data is tolerated (a branch that hasn't been written yet
is simply absent; a half-written trailing row is skipped), and a config that
has both files uses the completed one. See `find_csv_paths` /
`load_series_from_csv`.

Usage
-----
    python scripts/plot_from_csv.py outputs/gridsearch
        # walk every case/config subfolder under this root and plot any
        # convergence.csv (or .partial) whose PNGs are missing or out of date

    python scripts/plot_from_csv.py outputs/gridsearch_rs/2D/ell_1.0000e0_lam_1.0000e-3/convergence.csv
        # a single config: case label and (ell, lam) are read back out of the
        # parent directory names for the plot titles (see `parse_config_dir`).
        # A `convergence.csv.partial` path works the same way.

    python scripts/plot_from_csv.py outputs/gridsearch --show all
    python scripts/plot_from_csv.py outputs/gridsearch --show convergence
        # also open each newly-written PNG (of the requested kind(s)) in the
        # system image viewer as it's produced -- NOT via plt.show(): this
        # module sets the non-interactive Agg backend (deliberately, for
        # headless server runs), so a saved PNG is reopened with the OS's own
        # viewer instead.

    python scripts/plot_from_csv.py outputs/gridsearch --force
        # recompute and overwrite every PNG even if already up to date (e.g.
        # after a plotting-code change, to replace old ones)

    python scripts/plot_from_csv.py .../convergence.csv --title "2D disk, radial" --force
        # replace the default "<case>: ell=..., lambda=..." heading (the
        # suptitle, or the single axes title on phase1_sigma_D) with your own,
        # e.g. for a figure going into a paper or slide. The per-panel titles
        # are untouched. `--force` is what makes it take effect on PNGs that
        # are already up to date -- a title change, like any other plotting
        # change, is invisible to the mtime check.

    python scripts/plot_from_csv.py outputs/gridsearch --paper
        # additionally write a paper-ready `<name>-paper.png` beside each
        # normal PNG: the same data re-rendered for a two-column paper (see
        # `make_style`). The two variants are separate files kept up to date
        # independently, so the screen-oriented ones are left exactly as they
        # were.

A PNG is (re)generated when it is missing, when `--force` is given, or when it
is older than the CSV it came from. That last rule is what keeps a growing
`.partial` -- and the final `convergence.csv` that replaces it -- from leaving
a stale plot behind; a plotting-code change is not visible to it, which is what
`--force` is for.
"""
from __future__ import annotations

import argparse
import csv
import platform
import re
from dataclasses import dataclass
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm

_CONFIG_DIR_RE = re.compile(r"^ell_(.+)_lam_(.+)$")


def parse_config_dir(cfg_dir: Path) -> tuple[float, float] | tuple[None, None]:
    """Recovers (ell, lam) from a config directory name like
    `ell_0.5_lam_0.001` (gridsearch_convergence.py's `%.4g` naming) or
    `ell_1.0000e0_lam_1.0000e-3` (the Rust port's naming, see
    `rust/src/bin/gridsearch.rs`'s `fmt_param`) -- both split cleanly on `_lam_`."""
    m = _CONFIG_DIR_RE.match(cfg_dir.name)
    if not m:
        return None, None
    try:
        return float(m.group(1)), float(m.group(2))
    except ValueError:
        return None, None


def load_series_from_csv(csv_path: Path) -> dict:
    """Inverse of `gridsearch_convergence.save_csv`: rebuilds the in-memory
    `series` dict (`{"physics_prefix": {...}, "fork_m<m>": {...}, ...}`) the
    three plot functions below expect, from the CSV they were originally
    written from. `sigma_D` is only present for the `physics_prefix` entry --
    blank in the CSV for fork rows, matching `save_csv`'s own convention.

    Row order in the file is NOT assumed. The Rust driver streams its rows as
    they are produced (see `rust/src/bin/gridsearch.rs`): it dispatches a fork as
    soon as that fork's physics checkpoint is ready and appends the branch the
    moment it finishes, so its `convergence.csv` has the series interleaved and
    the branches in completion rather than `m` order. Every row carries its own
    `series` key, so grouping by it is enough to undo that; each series is then
    sorted by `step` so the plotted lines connect in trajectory order whatever
    the file's physical layout (the Python writer's already-ordered output is
    unaffected by the sort).

    Incomplete files are tolerated, so a `convergence.csv.partial` from a run
    still in flight can be plotted: rows are parsed defensively and any row that
    doesn't parse is skipped rather than killing the run. In practice that means
    the single half-written trailing row a `.partial` can end on if the writer
    was interrupted mid-line -- every complete row is flushed as it is produced
    (see `cli::CsvSink`), so nothing else is ever malformed. Series that haven't
    been written yet are simply absent from the result; it is the caller's job
    to cope (see `process_config`)."""
    rows_by_series: dict[str, list[dict]] = {}
    n_skipped = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("series") or "").strip()
            if not name:
                n_skipped += 1
                continue
            try:
                rec = {
                    "step": int(row["step"]),
                    "sigma_V": float(row["sigma_V"]),
                    "error": float(row["error"]),
                }
                # sigma_D is populated for physics_prefix rows only (blank, not
                # 0, on fork rows -- see save_csv's convention).
                if name == "physics_prefix":
                    rec["sigma_D"] = float(row["sigma_D"])
            except (TypeError, ValueError, KeyError):
                n_skipped += 1
                continue
            rows_by_series.setdefault(name, []).append(rec)

    if n_skipped:
        print(f"  ({csv_path.name}: skipped {n_skipped} unparseable row(s) -- expected only for a "
              f"partial file interrupted mid-write)")

    series = {}
    for name, rows in rows_by_series.items():
        rows.sort(key=lambda r: r["step"])
        d = dict(
            steps=np.array([r["step"] for r in rows]),
            sigma_V=np.array([r["sigma_V"] for r in rows]),
            error=np.array([r["error"] for r in rows]),
        )
        if name == "physics_prefix":
            d["sigma_D"] = np.array([r["sigma_D"] for r in rows])
        series[name] = d
    return series


def find_csv_paths(root: Path) -> list[Path]:
    """Every config CSV under `root`, completed or in progress.

    The Rust driver streams into `convergence.csv.partial` and renames it to
    `convergence.csv` once the config is done (see `cli::CsvSink`), so both
    names are collected. When a config has both -- a killed run's leftover
    `.partial` next to a later completed `convergence.csv` -- the completed one
    wins."""
    chosen: dict[Path, Path] = {p.parent: p for p in root.rglob("convergence.csv.partial")}
    chosen.update({p.parent: p for p in root.rglob("convergence.csv")})
    return [chosen[d] for d in sorted(chosen)]


def _fork_lognorm(fork_ms: list[int]) -> LogNorm:
    """Log-scale colormap norm for the fork colorbar (`m` = physics budget,
    log-spaced by construction -- see `pick_fork_ms` -- so a *linear* norm
    bunches every fork but the largest into one end of the colorbar; log
    spreads them the way they're actually distributed). `m=0` is always
    drawn in solid black instead of through this norm (see the two callers),
    so only the positive m's need to fit in the (strictly-positive) LogNorm
    domain; a degenerate 1-1 range is a harmless placeholder when there are
    none (nothing will ever call `norm` in that case)."""
    positive_ms = [m for m in fork_ms if m > 0]
    if positive_ms:
        return LogNorm(vmin=min(positive_ms), vmax=max(positive_ms))
    return LogNorm(vmin=1, vmax=1)


PAPER_COL_W, PAPER_FULL_W = 3.3, 6.75  # one column / the full text width, in inches


@dataclass(frozen=True)
class PlotStyle:
    """Everything the `--paper` variant changes about a figure.

    A figure whose fonts are specified in points only reads correctly at one
    physical size, so the paper variant is built at the size it will actually
    occupy on the page (one column or the full text width) with the point sizes
    the reader will get -- rather than shrinking a 13-inch-wide screen figure
    down to 6.75 in LaTeX, which divides every font by two. See `make_style`."""
    paper: bool
    figsize: tuple[float, float]
    dpi: int
    fs_title: float | None   # None anywhere means "leave the matplotlib default",
    fs_label: float | None   # which is how the non-paper figures stay byte-for-byte
    fs_tick: float | None    # what they were before this flag existed
    fs_legend: float
    ms: float
    lw_prefix: float         # the physics-prefix curve
    lw_branch: float         # one fork branch
    lw_bold: float           # the m=0 branch, singled out in black
    cmap_top: float          # fraction of the fork colormap actually used
    color_prefix: str
    color_physics: str


def make_style(paper: bool, *, figsize: tuple[float, float],
               paper_figsize: tuple[float, float], legend_fontsize: float,
               lw_prefix: float = 1.5, lw_branch: float = 1.1,
               lw_bold: float = 2.5) -> PlotStyle:
    """The style for one figure, in either variant. The keyword arguments are
    that figure's *existing* defaults, returned untouched when `paper` is
    false, so adding the flag cannot change the normal PNGs."""
    if not paper:
        return PlotStyle(paper=False, figsize=figsize, dpi=130,
                         fs_title=None, fs_label=None, fs_tick=None,
                         fs_legend=legend_fontsize, ms=3, lw_prefix=lw_prefix,
                         lw_branch=lw_branch, lw_bold=lw_bold, cmap_top=1.0,
                         color_prefix="tab:blue", color_physics="tab:purple")
    return PlotStyle(paper=True, figsize=paper_figsize, dpi=300,
                     fs_title=10, fs_label=9, fs_tick=8, fs_legend=7, ms=3,
                     lw_prefix=1.8, lw_branch=1.2, lw_bold=2.0, cmap_top=0.85,
                     # Darker than tab:blue/tab:purple: the defaults print pale,
                     # and #0072B2 is colourblind-safe (Okabe-Ito).
                     color_prefix="#0072B2", color_physics="#7B3294")


def _style_axes(ax, st: PlotStyle) -> None:
    ax.grid(alpha=0.3, which="both")
    if st.paper:
        # which="both": a log axis also labels its *minor* ticks, and those keep
        # the rcParams size unless asked -- leaving them larger than the majors.
        ax.tick_params(axis="both", which="both", labelsize=st.fs_tick)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)


def _tame_narrow_log_axis(ax) -> None:
    """A log y-axis spanning well under a decade gets a label on every minor
    tick ("9.8 x 10^-1", "9.6 x 10^-1", ...) -- a wall of text at column width.
    Label a couple of round values as plain numbers instead."""
    lo, hi = ax.get_ylim()
    if lo <= 0 or hi / lo >= 10:
        return
    # Coarsest mantissa spacing that still leaves three labels in view -- how
    # fine it has to be depends on how flat the curve is (a prefix that only
    # drops from 1.0 to 0.86 needs 0.05, one spanning half a decade does not).
    # The ticks are placed by hand rather than through a LogLocator, whose own
    # thinning of over-dense tick sets makes the count unpredictable.
    decades = {int(np.floor(np.log10(lo))), int(np.floor(np.log10(hi)))}
    for step in (0.5, 0.25, 0.1, 0.05, 0.02, 0.01):
        ticks = sorted({round(s * 10.0 ** e, 12)
                        for e in decades for s in np.arange(step, 1.0 + step / 2, step)
                        if lo <= s * 10.0 ** e <= hi})
        if len(ticks) >= 3:
            break
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    fmt = mticker.ScalarFormatter()
    fmt.set_scientific(False)
    ax.yaxis.set_major_formatter(fmt)


def _fork_color(cmap, x: float, st: PlotStyle):
    """Colour of one fork branch. The paper variant stops short of viridis'
    pale yellow-green end, which all but disappears on paper."""
    return cmap(st.cmap_top * x)


def _add_fork_colorbar(fig, ax, cmap, norm: LogNorm, st: PlotStyle):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    # A default-width colorbar eats a third of a column-wide panel.
    cbar = fig.colorbar(sm, ax=ax, **(dict(fraction=0.046, pad=0.03) if st.paper else {}))
    # The decade spacing of the ticks says "log scale" on its own.
    cbar.set_label("physics step $m$" if st.paper else "physics step $m$ (log scale)",
                   fontsize=st.fs_label)
    if st.paper:
        cbar.ax.tick_params(labelsize=st.fs_tick)
    return cbar


def save_phase1_sigma_D_plot(path: Path, series: dict, case: str, ell: float, lam: float,
                             title: str | None = None, paper: bool = False):
    """Standalone Phase-I plot: sigma_D alone (physics-pool uncertainty,
    nothing from the value phase/forks on this one -- see the module-level
    note in `physics_prefix_and_forks` for why sigma_D and sigma_V are kept
    visually and numerically separate). No colormap (single curve).

    `title` (from `--title`) replaces the default case/ell/lambda heading; the
    per-axes subtitles are left alone."""
    st = make_style(paper, figsize=(6.5, 5), legend_fontsize=8,
                    paper_figsize=(PAPER_COL_W, PAPER_COL_W * 0.78))
    d = series["physics_prefix"]
    fig, ax = plt.subplots(figsize=st.figsize)
    ax.loglog(d["steps"], d["sigma_D"], "o-", ms=st.ms, lw=st.lw_prefix, color=st.color_physics)
    ax.set_xlabel("physics step $m$", fontsize=st.fs_label)
    ax.set_ylabel(r"$\sup\;\sigma_{\mathcal{D},m}$", fontsize=st.fs_label)
    # A column-wide title has no room for the config, and a paper carries it in
    # the caption anyway; an explicit --title still wins in both variants.
    ax.set_title(title or ("Phase I: physics uncertainty" if st.paper else
                           f"Phase I: physics uncertainty -- {case}, ell={ell:g}, lambda={lam:g}"),
                 fontsize=st.fs_title)
    _style_axes(ax, st)
    fig.tight_layout()
    fig.savefig(path, dpi=st.dpi)
    plt.close(fig)


def save_saturation_and_decay_plot(path: Path, series: dict, case: str, ell: float, lam: float,
                                   title: str | None = None, paper: bool = False):
    """Double-panel view, mirroring the "Prefix and Phase-II decay curves"
    cell in the notebooks (see notebooks/greedy_piks_*.ipynb).

    Left: the physics-only prefix -- sup_a sigma_V(a) after m physics steps
    and ZERO value queries -- against the physics budget m (same quantity
    `save_plot`'s left-hand curve uses, replotted alone here).
    Right: every fork's own Phase-II decay, each against its own LOCAL value
    step t (t=0 at the fork's anchor, unlike `save_plot`'s right panel, which
    uses the shared global step m+t) -- deliberately just the branches, no
    physics-phase trunk, m=0 (plain KRR) in bold black. Fork color follows
    `m` on a log scale (see `_fork_lognorm`).

    `title` (from `--title`) replaces the default suptitle; the two panel
    titles are left alone.
    """
    st = make_style(paper, figsize=(13, 5.5), legend_fontsize=8,
                    paper_figsize=(PAPER_FULL_W, PAPER_FULL_W * 0.38))
    d0 = series["physics_prefix"]
    fork_names = [n for n in series if n.startswith("fork_m")]
    fork_ms = sorted(int(n.replace("fork_m", "")) for n in fork_names)

    fig, (ax_prefix, ax_branches) = plt.subplots(1, 2, figsize=st.figsize)

    ax_prefix.loglog(d0["steps"], d0["sigma_V"], "o-", ms=st.ms, lw=st.lw_prefix,
                     color=st.color_prefix)
    # The paper variant keeps titles and labels bare -- what the quantities are
    # and which phase is which belongs in the caption, not in a 3-inch panel.
    ax_prefix.set_xlabel("physics step $m$", fontsize=st.fs_label)
    ax_prefix.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},m}$" if st.paper else
                         r"$\sup\;\sigma_{\mathcal{V},m}$ (value pool, 0 value queries)",
                         fontsize=st.fs_label)
    ax_prefix.set_title("Phase I" if st.paper else "Phase I: physics-only prefix",
                        fontsize=st.fs_title)
    _style_axes(ax_prefix, st)
    if st.paper:
        _tame_narrow_log_axis(ax_prefix)

    cmap = plt.cm.viridis
    positive_ms = [m for m in fork_ms if m > 0]
    norm = _fork_lognorm(fork_ms)
    for m in fork_ms:
        d = series[f"fork_m{m}"]
        local_steps = d["steps"] - m
        if m == 0:
            ax_branches.loglog(local_steps, d["sigma_V"], "-", lw=st.lw_bold, color="black", zorder=6,
                                label="$m=0$ (plain KRR, no physics)")
        else:
            ax_branches.loglog(local_steps, d["sigma_V"], "-", lw=st.lw_branch, alpha=0.85,
                               color=_fork_color(cmap, norm(m), st))

    if positive_ms:
        _add_fork_colorbar(fig, ax_branches, cmap, norm, st)
    ax_branches.set_xlabel("value steps $n$" if st.paper else
                           "value step $t$ (since the start of Phase II)", fontsize=st.fs_label)
    ax_branches.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},n}$", fontsize=st.fs_label)
    ax_branches.set_title("Phase II" if st.paper else
                          "Phase II: decay curves, every physics step $m$", fontsize=st.fs_title)
    # m=0 is the only labelled curve; without it there is nothing to put in a
    # legend (a partial file whose m=0 branch hasn't been written yet). The
    # paper variant drops the legend altogether: it only ever restated that the
    # single black curve is m=0, which the colorbar's own m=0 end already says.
    if 0 in fork_ms and not st.paper:
        ax_branches.legend(fontsize=st.fs_legend, loc="upper right")
    _style_axes(ax_branches, st)

    # In the paper variant the config belongs in the caption, so only an
    # explicit --title gets a heading (and it then replaces the whole thing).
    if title or not st.paper:
        fig.suptitle(title or f"{case}: ell={ell:g}, lambda={lam:g}", fontsize=st.fs_title)
    fig.tight_layout()
    fig.savefig(path, dpi=st.dpi)
    plt.close(fig)


def save_plot(path: Path, series: dict, case: str, ell: float, lam: float,
              title: str | None = None, paper: bool = False):
    """sigma_V (physics-prefix + forks -- these connect, both being sup
    sigma_V given the state so far) and true error (physics-prefix + forks
    -- these do NOT connect exactly, see markdown in the notebooks' true-
    error forking sections for why), side by side. Fork color follows `m` on
    a log scale (see `_fork_lognorm`).

    `title` (from `--title`) replaces the default suptitle; the two panel
    titles are left alone."""
    st = make_style(paper, figsize=(12, 5), legend_fontsize=7,
                    paper_figsize=(PAPER_FULL_W, PAPER_FULL_W * 0.38),
                    lw_branch=1.3, lw_bold=1.3)
    fig, (ax_sigma, ax_err) = plt.subplots(1, 2, figsize=st.figsize)
    cmap = plt.cm.viridis
    fork_names = [n for n in series if n.startswith("fork_m")]
    fork_ms = sorted(int(n.replace("fork_m", "")) for n in fork_names)
    positive_ms = [m for m in fork_ms if m > 0]
    norm = _fork_lognorm(fork_ms)

    d0 = series["physics_prefix"]
    ax_sigma.loglog(d0["steps"], d0["sigma_V"], "o-", ms=st.ms, lw=st.lw_prefix,
                    color=st.color_prefix, label="physics prefix")
    ax_err.loglog(d0["steps"], d0["error"], "o-", ms=st.ms, lw=st.lw_prefix,
                  color=st.color_prefix, label="physics prefix")

    for m in fork_ms:
        d = series[f"fork_m{m}"]
        color = "black" if m == 0 else _fork_color(cmap, norm(m), st)
        lw = st.lw_bold if m == 0 else st.lw_branch
        # One legend entry per fork would swamp a panel this size on paper, so
        # the paper variant labels only m=0 and reads the rest off a colorbar
        # (the convention save_saturation_and_decay_plot already uses).
        if st.paper:
            label = "$m=0$ (plain KRR)" if m == 0 else None
        else:
            label = "m=0" if m == 0 else f"m={m}"
        ax_sigma.loglog(d["steps"], d["sigma_V"], "-", lw=lw, color=color, label=label)
        ax_err.loglog(d["steps"], d["error"], "-", lw=lw, color=color, label=label)

    if st.paper and positive_ms:
        _add_fork_colorbar(fig, ax_err, cmap, norm, st)

    ax_sigma.set_xlabel("global step", fontsize=st.fs_label)
    ax_sigma.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},m,n}$", fontsize=st.fs_label)
    ax_sigma.set_title("Uncertainty (forks connect exactly)", fontsize=st.fs_title)
    _style_axes(ax_sigma, st); ax_sigma.legend(fontsize=st.fs_legend)
    ax_err.set_xlabel("global step", fontsize=st.fs_label)
    ax_err.set_ylabel(r"$\|\hat u - u^*\|_\infty$", fontsize=st.fs_label)
    ax_err.set_title("True error (forks only roughly continue)", fontsize=st.fs_title)
    _style_axes(ax_err, st); ax_err.legend(fontsize=st.fs_legend)

    # See save_saturation_and_decay_plot: no auto heading in the paper variant.
    if title or not st.paper:
        fig.suptitle(title or f"{case}: ell={ell:g}, lambda={lam:g}", fontsize=st.fs_title)
    fig.tight_layout()
    fig.savefig(path, dpi=st.dpi)
    plt.close(fig)


# name -> (output filename, plotting function)
PLOT_KINDS = {
    "phase1_sigma_D": ("phase1_sigma_D.png", save_phase1_sigma_D_plot),
    "convergence": ("convergence.png", save_plot),
    "saturation_and_decay": ("saturation_and_decay.png", save_saturation_and_decay_plot),
}


def open_in_viewer(path: Path) -> None:
    try:
        if platform.system() == "Darwin":
            subprocess.run(["open", str(path)], check=False)
        elif platform.system() == "Linux":
            subprocess.run(["xdg-open", str(path)], check=False)
        else:
            import os
            os.startfile(str(path))  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 -- never let a display failure kill the run
        print(f"  (could not open {path} in a viewer: {exc})")


def needs_plot(out_path: Path, csv_path: Path, force: bool) -> bool:
    """Whether `out_path` must be (re)generated from `csv_path`.

    Missing or `--force`, obviously -- plus the mtime rule: a PNG older than its
    CSV is stale. That is what makes a growing `.partial` re-plot as it fills,
    and what refreshes the plots once the finished `convergence.csv` replaces
    it. Conversely, if nothing was appended since the PNG was drawn, the data it
    shows is still current and re-rendering would be pure waste -- including in
    the common case of re-running this script over a directory of finished
    configs. (`<=` rather than `<` so an equal-mtime tie resolves toward
    redrawing, since the cost of a needless render is trivial next to showing
    stale data.) A change to the *plotting code* is invisible here -- that is
    what `--force` is for."""
    if force or not out_path.exists():
        return True
    try:
        return out_path.stat().st_mtime <= csv_path.stat().st_mtime
    except OSError:
        return True


def process_config(csv_path: Path, show: str, force: bool, title: str | None = None,
                   paper: bool = False) -> None:
    cfg_dir = csv_path.parent
    case_label = cfg_dir.parent.name
    ell, lam = parse_config_dir(cfg_dir)
    if ell is None:
        print(f"WARN  {cfg_dir}: couldn't parse ell/lam from directory name, using NaN in titles")
        ell, lam = float("nan"), float("nan")
    partial = csv_path.name.endswith(".partial")

    # (filename suffix, paper?) -- `--paper` adds a second file per kind
    # rather than replacing the first, so both stay available and each is
    # refreshed on its own mtime.
    variants = [("", False)] + ([("-paper", True)] if paper else [])

    series = None  # loaded lazily, only if at least one PNG actually needs (re)computing
    for kind, (filename, plot_fn) in PLOT_KINDS.items():
        for suffix, use_paper in variants:
            out_path = cfg_dir / f"{Path(filename).stem}{suffix}{Path(filename).suffix}"
            if needs_plot(out_path, csv_path, force):
                if series is None:
                    series = load_series_from_csv(csv_path)
                # Every plot draws the physics prefix, so without it there is
                # nothing to draw -- only reachable for a `.partial` caught before
                # its first checkpoint landed (or a truncated/empty file).
                if "physics_prefix" not in series:
                    print(f"SKIP  {cfg_dir}: no physics_prefix rows yet in {csv_path.name}")
                    return
                plot_fn(out_path, series, case_label, ell, lam, title, paper=use_paper)
                print(f"wrote {out_path}{'  (from a partial, still-running config)' if partial else ''}")
            # --show opens the PNG either way -- an already-existing, not-recomputed
            # one is opened as-is, just like a freshly-written one above.
            if show in ("all", kind) and out_path.exists():
                open_in_viewer(out_path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path,
                   help="Root output directory to walk, or a single convergence.csv (or "
                        "convergence.csv.partial) file")
    p.add_argument("--show", choices=["all", "none", *PLOT_KINDS], default="none",
                   help="Open newly-written PNGs of this kind in the system image viewer as they're produced.")
    p.add_argument("--force", action="store_true",
                   help="Recompute and overwrite every PNG even if it is already up to date. PNGs "
                        "older than their CSV are refreshed anyway (see needs_plot), so this is for "
                        "a plotting-code change, which the mtime check can't see.")
    p.add_argument("--title", default=None,
                   help="Override the main title of every figure (the per-panel titles are kept). "
                        "Applies to every config plotted, so it is mostly meant for a single-CSV "
                        "run -- over a whole root, every config would get the same heading and the "
                        "case/ell/lambda they are normally told apart by would be lost.")
    p.add_argument("--paper", action="store_true",
                   help="Also write a paper-ready '<name>-paper.png' next to each normal PNG: "
                        "the same data at paper print size (one column for phase1_sigma_D, the "
                        "full text width for the two-panel figures), with print-sized fonts, "
                        "thicker lines and a darker palette. The normal PNGs are unaffected.")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.path.exists():
        print(f"error: {args.path} does not exist")
        sys.exit(1)

    if args.path.is_file():
        csv_paths = [args.path]
    else:
        csv_paths = find_csv_paths(args.path)
        if not csv_paths:
            print(f"No convergence.csv (or .partial) found under {args.path}")
            return

    for csv_path in csv_paths:
        process_config(csv_path, args.show, args.force, args.title, args.paper)


if __name__ == "__main__":
    main()
