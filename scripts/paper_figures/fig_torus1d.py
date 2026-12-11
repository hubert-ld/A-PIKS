"""Section 5.1 figures of the paper: the 1D experiment on the torus.

Same protocol, same plots and same figure style as notebooks/greedy_piks_1D.ipynb (Gaussian kernel on
[-1, 1], D = d/dx); only the setting changes, to the one of notebooks/greedy_piks_1D_torus.ipynb:
T^1 = R/2Z, periodic (chordal) Matern-7/2 kernel, ell = 2, D = d^2/dx^2, lambda = 1e-3,
omega = 16 / D_1 D_2 k(0, 0), target u*(x) = sin(2 pi x).
Here ker D = constants, which belong to the RKHS, and the bounded-synthesis assumption holds
(W = L^2 sqrt(3) / 54).
Output: outputs/paper_figures/1D-torus/
  {phase1_physics_decay, saturation_regimes, saturation_and_decay, fork_decay, fork_true_error}.png
  (+ torus1d_numbers.json)
Run (from the repository root, after `pip install -e .`):  python scripts/paper_figures/fig_torus1d.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # also works without `pip install -e .`
import matplotlib
matplotlib.use("Agg")
import time


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from pikspy.greedy import (
    greedy_piks,
    bordered_inverse_update,
    variance_downdate,
    quadratic_form_sigma2,
    make_pool_kernel,
    make_cross_block,
)
from pikspy.kernel import matern_torus_kernel_matrix, matern_torus_d2_matrix, matern_torus_d22_matrix
from pikspy.synthetic import u_star

import os
OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "paper_figures" / "1D-torus")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["figure.dpi"] = 100

# --- paper figure style - ---------------------------------------------------
# Every figure below is built at its final print size, so these font sizes are
# the sizes they will actually have on the page: COL_W for a single column,
# FULL_W for a figure* spanning both columns.
COL_W, FULL_W = 3.3, 6.75
FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 10, 9, 8, 7
COLOR_MAIN, COLOR_PHYS = '#0072B2', '#7B3294'


def style_axes(ax):
    ax.tick_params(axis='both', labelsize=FS_TICK)
    ax.grid(True, which='both', alpha=0.3)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def fork_color(x):
    """viridis truncated before its pale yellow-green end, so every fork stays
    dark enough to read once printed. Same colormap as plot_from_csv."""
    return plt.cm.viridis(0.85 * x)


L = 2.0          # torus period: domain (-1, 1) with -1 ~ 1
nu = 3.5         # Matern-7/2
ell = 2.0
lam = 1e-3
domain = (-1.0, 1.0)
_raw_physics_diag = matern_torus_d22_matrix(nu, np.array([0.0]), np.array([0.0]), ell, L)[0, 0]
omega = 16.0 / _raw_physics_diag

value_gram = lambda A, B: matern_torus_kernel_matrix(nu, A, B, ell, L)
physics_gram = lambda A, B: omega * matern_torus_d22_matrix(nu, A, B, ell, L)
cross_gram = lambda A, B: np.sqrt(omega) * matern_torus_d2_matrix(nu, A, B, ell, L)  # <phi(x), psi(z)>
value_diag_const = 1.0
physics_diag_const = omega * _raw_physics_diag   # = 16 by construction
u_star_prime = lambda x: -4 * np.pi**2 * u_star(x)   # physics data: D u* = u*'' (name kept from the 1D notebook)
print(f"torus: nu={nu}, ell={ell}, lambda={lam}, omega={omega:.4e}")


n_fixed = 20
T_PHYSICS_MAX = 100  # length of the physics-only prefix tracked below
m_values = np.unique(np.concatenate((
    [0],
    np.logspace(1, np.log10(T_PHYSICS_MAX), 10).astype(int),
)))

print(m_values)

X_pool = 2_000
z_pool = np.linspace(*domain, X_pool, endpoint=False)
x_pool_reg = np.linspace(*domain, X_pool, endpoint=False)

phys_diag_r, phys_col_r = make_pool_kernel(z_pool, physics_gram, diag_value=physics_diag_const)
val_diag_r, val_col_r = make_pool_kernel(x_pool_reg, value_gram, diag_value=value_diag_const)

# %%%% CELL
bar_sigma_D_prefix = np.empty(T_PHYSICS_MAX)     # physics decay: sqrt(trace) at each step
sup_sigma_V_prefix = np.empty(T_PHYSICS_MAX)     # sup_a sigma_V(a) given the state so far
fork_snapshots = {}                              # m -> (G, cross-to-value-pool, Y_phys) at m physics pts

# Also built in this same pass (shared with the true-error forking section
# further down, rather than re-running these same T_PHYSICS_MAX greedy_piks
# calls a second time there): the true-error physics-only-prefix trajectory
# err_phys_prefix (true ||u_hat - u*||_inf using m physics points and 0 value
# points, indexed directly by m = 0..T_PHYSICS_MAX) and the target values on
# the grid, u_star_grid.
u_star_grid = u_star(x_pool_reg)
phys_ckpt_x = np.arange(0, T_PHYSICS_MAX + 1)
err_phys_prefix = np.empty(T_PHYSICS_MAX + 1)

G_state = np.zeros((0, 0))
cross_val_state = np.zeros((len(x_pool_reg), 0))
Y_phys = np.zeros(0)
res1_state = None

err_phys_prefix[0] = np.max(np.abs(u_star_grid))  # m=0: predict 0 everywhere, no data at all
if 0 in m_values:
    fork_snapshots[0] = (G_state.copy(), cross_val_state.copy(), Y_phys.copy())

for k in range(1, T_PHYSICS_MAX + 1):
    # "state before this step" convention, matching bar_sigma2_trace elsewhere:
    # index k-1 uses the (k-1) points already selected, not yet the k-th.
    sup_sigma_V_prefix[k - 1] = (
        np.max(val_diag_r) if G_state.shape[0] == 0
        else np.max(quadratic_form_sigma2(val_diag_r, cross_val_state, G_state))
    )
    if (k - 1) in m_values:
        fork_snapshots[k - 1] = (G_state.copy(), cross_val_state.copy(), Y_phys.copy())

    res1_state = greedy_piks(z_pool, phys_diag_r, phys_col_r, lam=lam, eta=0.0, max_steps=1,
                              G_init=(res1_state.G if res1_state is not None else None),
                              cross_init=(res1_state.K_cross if res1_state is not None else None))
    bar_sigma_D_prefix[k - 1] = np.sqrt(res1_state.bar_sigma2_trace[0])
    G_state = res1_state.G
    new_pt = res1_state.selected_points[-1:]
    new_col = cross_gram(x_pool_reg, new_pt)
    cross_val_state = new_col if cross_val_state.shape[1] == 0 else np.hstack([cross_val_state, new_col])
    Y_phys = np.concatenate([Y_phys, np.sqrt(omega) * u_star_prime(new_pt)])

    # true error at k physics points, 0 value points (feeds the true-error
    # forking section further down)
    c_phys = G_state @ Y_phys
    err_phys_prefix[k] = np.max(np.abs(cross_val_state @ c_phys - u_star_grid))

if T_PHYSICS_MAX in m_values:
    fork_snapshots[T_PHYSICS_MAX] = (G_state.copy(), cross_val_state.copy(), Y_phys.copy())


def value_phase_from(m, max_steps):
    """Warm-start a Phase II run of `max_steps` value points from the physics
    snapshot at budget `m` (one of `m_values`) -- no physics recomputation."""
    G_m, cross_m, _ = fork_snapshots[int(m)]
    return greedy_piks(x_pool_reg, val_diag_r, val_col_r, lam=lam, eta=0.0,
                        max_steps=max_steps, G_init=G_m, cross_init=cross_m)

# %%%% CELL
phase2_runs = {int(m): value_phase_from(m, n_fixed) for m in m_values}
bar_sigma_V = np.array([np.sqrt(phase2_runs[int(m)].bar_sigma2_trace[-1]) for m in m_values])

print("m       bar_sigma_V(m)")
for m, s in zip(m_values, bar_sigma_V):
    print(f"{m:5d}   {s:.5f}")

# %%%% CELL
# Saturation threshold m*: smallest m for which bar_sigma_V(m) has already come
# within a small tolerance of its plateau value bar_sigma_V(m_max) -- i.e. the
# physics-driven term has dropped below the (m-independent) kernel term. Computed
# here (used by the saturation panel below); the plot in this cell is now the
# standalone Phase-I physics-uncertainty decay (the saturation curve itself has
# moved down into the left panel of the next figure).
plateau = bar_sigma_V[-1]
tol = 0.10
m_star_idx = int(np.argmax(bar_sigma_V <= plateau * (1 + tol)))
m_star = m_values[m_star_idx]
print(f"Plateau bar_sigma_V(m_max) = {plateau:.5f}")
print(f"Estimated saturation threshold: m* ≈ {m_star} "
      f"(first m within {tol:.0%} of the plateau)")


def fit_loglog_slope(T_axis, y, fit_from_frac=0.5):
    """Slope of log(y) vs. log(T) on the tail of the range (early steps are
    dominated by transients, not the asymptotic power law). Re-defined here
    because the empirical-complexity section that originally provided it now
    lives in the separate `greedy_piks_efficiency.ipynb`."""
    start = int(len(T_axis) * fit_from_frac)
    slope, intercept = np.polyfit(np.log(T_axis[start:]), np.log(y[start:]), 1)
    return slope, intercept


# Phase I, on its own: physics-uncertainty decay bar_sigma_D over physics steps,
# with a log-log tail-slope fit.
fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.78))
j_axis = np.arange(1, T_PHYSICS_MAX + 1)
ax.loglog(j_axis, bar_sigma_D_prefix, 'o-', ms=3, lw=1.8, color=COLOR_PHYS)
slope_D, intercept_D = fit_loglog_slope(j_axis, bar_sigma_D_prefix, fit_from_frac=0.5)
fit_start_D = int(len(j_axis) * 0.5)
ax.loglog(j_axis[fit_start_D:], np.exp(intercept_D) * j_axis[fit_start_D:].astype(float) ** slope_D,
          'k--', lw=1.4, label=f"tail fit, slope $\\approx{slope_D:.2f}$")
ax.set_xlabel(r"physics step $m$", fontsize=FS_LABEL)
ax.set_ylabel(r"$\sup\;\sigma_{\mathcal{D},m}$", fontsize=FS_LABEL)
# ax.set_title("Phase I: physics-uncertainty decay", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEG, framealpha=0.9)
style_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "phase1_physics_decay.png"), dpi=300)
plt.close(fig)
print(f"Phase I tail exponent: {slope_D:.3f}")

# %%%% CELL
fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.78))
ax.plot(m_values, bar_sigma_V, 'o-', ms=3.5, lw=1.8, color=COLOR_MAIN)
ax.axvline(m_star, color='0.25', linestyle='--', lw=1.2)
ax.axvspan(m_values[0], m_star, color='#D55E00', alpha=0.28, label="regime 1: differential-limited")
ax.axvspan(m_star, m_values[-1], color='#009E73', alpha=0.28, label="regime 3: saturated")
ax.annotate(r"$m_{saturation}\approx$" + str(m_star), xy=(m_star, bar_sigma_V[m_star_idx]),
            xytext=(m_star + 5, bar_sigma_V[0] * 0.5), fontsize=FS_LEG,
            arrowprops=dict(arrowstyle='->', color='0.25', lw=1.0))
ax.set_xlabel("physics step $m$", fontsize=FS_LABEL)
ax.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},m,n=20}$", fontsize=FS_LABEL)
# ax.set_title("Saturation in the physics budget $m$", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEG, framealpha=0.9)
style_axes(ax)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "saturation_regimes.png"), dpi=300)
plt.close(fig)

# %%%% CELL
# Left: prefix view, sup_a sigma_V(a) at n=0 (no value queries yet), log-log
# against m -- same quantity/scale as the right panel, for direct comparison.
# Right: every physics budget m's own Phase-II decay curve, each plotted
# against its own local value step t (all branches start at t=1, no shared
# trunk/global-step axis -- unlike the "Forking view" section below, this is
# deliberately just the branches), run to its full budget T_FORK_TOTAL - m
# (not truncated at n_fixed), m=0 (plain KRR, no physics) in bold black.
T_FORK_TOTAL = 500

fig, axes = plt.subplots(1, 2, figsize=(FULL_W, FULL_W * 0.38))

# --- left panel: prefix (n=0) ----------------------------------------------
ax = axes[0]
j_axis_prefix = np.arange(1, T_PHYSICS_MAX + 1)
ax.loglog(j_axis_prefix, np.sqrt(sup_sigma_V_prefix), 'o-', ms=3, lw=1.8, color=COLOR_MAIN)
# ax.axvline(m_star, color='0.4', linestyle='--', lw=1.2,
#            label=r"$m_\star\approx$"+str(m_star))
ax.set_xlabel("physics step $m$", fontsize=FS_LABEL)
ax.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},m}$", fontsize=FS_LABEL)
ax.set_title("Phase I", fontsize=FS_TITLE)
# ax.legend(fontsize=FS_LEG, framealpha=0.9)
style_axes(ax)
# Two labels only: a log axis this narrow otherwise prints scientific
# notation that eats the left margin at column width.
ax.set_yticks([0.85, 0.9, 1.0])   # torus: Phase I floor 1/||1||_H = 0.865 (Gaussian notebook: [0.5, 1.0])
ax.set_ylim(0.83, 1.03)
ax.yaxis.set_minor_locator(mticker.NullLocator())
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%g'))

# --- right panel: Phase-II decay curves, all m, local axis -----------------
ax = axes[1]
cmap = plt.cm.viridis
positive_m = [int(m) for m in m_values if m > 0]
norm = plt.Normalize(vmin=min(positive_m), vmax=max(positive_m))

for m in m_values:
    m = int(m)
    res2_m = value_phase_from(m, T_FORK_TOTAL - m)
    t_axis = np.arange(1, T_FORK_TOTAL - m + 1)
    y_vals = np.sqrt(res2_m.bar_sigma2_trace)
    if m == 0:
        ax.loglog(t_axis, y_vals, '-', lw=2.0, alpha=1.0, color='black', zorder=6,
                  label="$m=0$ (KRR)")
    else:
        ax.loglog(t_axis, y_vals, '-', lw=1.2, alpha=0.9, color=fork_color(norm(m)))

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("physics step $m$", fontsize=FS_LABEL)
cbar.ax.tick_params(labelsize=FS_TICK)

ax.set_xlabel("value steps $n$", fontsize=FS_LABEL)
ax.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},n}$", fontsize=FS_LABEL)
ax.set_title("Phase II", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEG, loc='upper right', framealpha=0.9)
style_axes(ax)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "saturation_and_decay.png"), dpi=300)
plt.close(fig)

# %%%% CELL
# T_FORK_TOTAL = 100   # every fork's own total budget (physics steps + value steps)

fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.85))

j_axis = np.arange(1, T_PHYSICS_MAX + 1)
ax.loglog(j_axis, np.sqrt(sup_sigma_V_prefix), 'o-', ms=3, color=COLOR_MAIN, lw=1.8, zorder=5,
          label=r"physics-only prefix")

cmap = plt.cm.viridis
positive_m = [int(m) for m in m_values if m > 0]
norm = plt.Normalize(vmin=min(positive_m), vmax=max(positive_m))

for m in m_values:
    m = int(m)
    res2_m = value_phase_from(m, T_FORK_TOTAL - m)
    t_axis = np.arange(m + 1, T_FORK_TOTAL + 1)
    y_vals = np.sqrt(res2_m.bar_sigma2_trace)
    if m == 0:
        ax.loglog(t_axis, y_vals, '-', lw=2.0, alpha=1.0, color='black', zorder=4,
                  label="$m=0$ (KRR)")
    else:
        ax.loglog(t_axis, y_vals, '-', lw=1.2, alpha=0.9, color=fork_color(norm(m)))

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("physics steps $m$", fontsize=FS_LABEL)
cbar.ax.tick_params(labelsize=FS_TICK)

ax.set_xlabel("global step", fontsize=FS_LABEL)
ax.set_ylabel(r"$\sup\;\sigma_{\mathcal{V},m,n}$", fontsize=FS_LABEL)
# Head-room at the bottom so the legend sits on empty canvas, not on the forks.
ax.set_ylim(bottom=ax.get_ylim()[0] * 0.25)
# ax.set_title("Forking Phase-II trajectories", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEG, loc='lower left', framealpha=0.9)
style_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fork_decay.png"), dpi=300)
plt.close(fig)

# %%%% CELL
# T_FORK_TOTAL = 100   # matches the sigma-fork section's own budget, for direct comparison
N_CKPT = 10  # log-spaced checkpoints per fork -- see markdown above for why
             # this is sparser than the sigma fork's "every step"


def log_checkpoints(t_max, n=N_CKPT):
    if t_max < 1:
        return np.array([], dtype=int)
    cks = np.unique(np.round(np.logspace(0, np.log10(t_max), n)).astype(int))
    return cks[cks >= 1]


# Physics-only-prefix true-error trajectory (err_phys_prefix, phys_ckpt_x),
# u_star_grid, and the physics snapshots (fork_snapshots: G, cross-block,
# Y_phys at each m in m_values) are already computed above, in the same
# physics-phase pass that builds sup_sigma_V_prefix for the sigma-only
# forking view -- computing them again here would just redo the same
# T_PHYSICS_MAX greedy_piks calls a second time.
phys_snap = {m: dict(G=G, cross=cross, Y=Y) for m, (G, cross, Y) in fork_snapshots.items()}

# step -> true error, to anchor each fork exactly at its own physics-only
# starting point below (fixes a real gap: log_checkpoints always starts at
# t=1, so a fork's *plotted* first point was landing at global step m+1, not
# m -- visually a jump on a log x-axis for small m, easily mistaken for forks
# not connecting to the physics-prefix curve at all; same bug already found
# and fixed in scripts/gridsearch_convergence.py).
prefix_err_at_step = {int(s): e for s, e in zip(phys_ckpt_x, err_phys_prefix)}


def error_fork(m, t_total):
    """From the physics-frozen snapshot at budget m, evaluate the true error
    at a sparse set of log-spaced value-phase checkpoints -- one independent
    `greedy_piks` call per checkpoint (NOT a chain of single-step warm
    starts). Each call reuses its own efficient internal buffer for exactly
    the steps it needs; chaining single-step calls instead re-allocates and
    copies the *entire* growing cross-block from scratch on every one of the
    T single-step calls, which is O(T) steps but O(|grid|*T^2) total
    copying -- harmless here (T_FORK_TOTAL is small) but the same code is
    reused across notebooks where T reaches into the thousands, so it is
    written the efficient way throughout. Since checkpoints are log-spaced
    (geometric), total redundant work across the independent calls here is
    a small constant multiple of T_FORK_TOTAL, not quadratic in it."""
    snap = phys_snap[int(m)]
    G0, cross0, Y_phys_m = snap['G'], snap['cross'], snap['Y']
    n_phys = len(Y_phys_m)
    n_val_max = t_total - m
    if n_val_max < 1:
        return []
    out = [(m, prefix_err_at_step[m])]
    for t in log_checkpoints(n_val_max):
        state = greedy_piks(x_pool_reg, val_diag_r, val_col_r, lam=lam, eta=0.0,
                             max_steps=int(t), G_init=G0, cross_init=cross0)
        x_sel = state.selected_points
        cross_grid_val = value_gram(x_pool_reg, x_sel)
        Y_val = u_star(x_sel)
        Y_full = np.concatenate([Y_phys_m, Y_val])
        c = state.G @ Y_full
        c_phys, c_val = c[:n_phys], c[n_phys:]
        u_pred = (cross0 @ c_phys if n_phys else np.zeros(len(x_pool_reg))) + cross_grid_val @ c_val
        out.append((m + int(t), np.max(np.abs(u_pred - u_star_grid))))
    return out



# %%%% CELL

fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.85))

ax.loglog(phys_ckpt_x, err_phys_prefix, 'o-', ms=3, color=COLOR_MAIN, lw=1.8, zorder=5,
          label=r"physics-only prefix")

cmap = plt.cm.viridis
positive_m = [int(m) for m in m_values if m > 0]
norm = plt.Normalize(vmin=min(positive_m), vmax=max(positive_m))

for m in m_values:
    m = int(m)
    fork_pts = error_fork(m, T_FORK_TOTAL)
    if not fork_pts:
        continue
    t_axis, y_vals = zip(*fork_pts)
    if m == 0:
        ax.loglog(t_axis, y_vals, '-', lw=2.0, alpha=1.0, color='black', zorder=4,
                  label="$m=0$ (KRR)")
    else:
        ax.loglog(t_axis, y_vals, '-', lw=1.2, alpha=0.9, color=fork_color(norm(m)))

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("physics steps $m$", fontsize=FS_LABEL)
cbar.ax.tick_params(labelsize=FS_TICK)

ax.set_xlabel("global step", fontsize=FS_LABEL)
ax.set_ylabel(r"$\|\hat u - u^*\|_\infty$", fontsize=FS_LABEL)
# Head-room at the bottom so the legend sits on empty canvas, not on the data.
ax.set_ylim(bottom=ax.get_ylim()[0] * 0.05)
# ax.set_title("Forking trajectories, true error", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEG, loc='lower left', framealpha=0.9)
style_axes(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "fork_true_error.png"), dpi=300)
plt.close(fig)

json.dump({"m_values": [int(m) for m in m_values], "bar_sigma_V_n20": [float(v) for v in bar_sigma_V],
           "m_star": int(m_star), "phase1_tail_slope": float(slope_D),
           "phase1_floor_sup_sigma_V": float(np.sqrt(sup_sigma_V_prefix[-1]))},
          open(os.path.join(OUTPUT_DIR, "torus1d_numbers.json"), "w"), indent=1)
print("saved figures to", OUTPUT_DIR)
