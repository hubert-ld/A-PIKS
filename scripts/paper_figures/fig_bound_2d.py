"""Section 5.2 figure of the paper: the bound of Corollary 4.4 in the 2D torus setting of Section 5.2.

d = 2, d_0 = 1, nu = 3.5 so s = nu + d/2 = 4.5.  Corollary 4.4 (information-gain exponents after Vakili et al. 2021):
  alpha_ker = d_0 / (2s) = 1/9,  alpha_D = d / (2(s-2)) = 2/5,
  A-PIKS bound      eta_V^2 <~ n^{alpha_ker - 1} log n + m^{alpha_D - 1} log m = n^{-8/9} log n + m^{-3/5} log m,
  value-only bound  (m = 0, full value kernel, alpha = d/(2s) = 2/9): n^{-7/9} log n.
Plotted envelope: min{ n^{-7/9} L(n),  n^{-8/9} L(n) + m^{-3/5} L(m) },  L(t) = 1 + log t, all constants set to one,
for m from 1 to 1e12 (so that the branches reach n = 1e8). Right panel: ratio to the m = 0 bound.
Style: same as the 1D figures (notebooks/greedy_piks_1D.ipynb, paper print sizes).
Run (from the repository root):  python scripts/paper_figures/fig_bound_2d.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "outputs" / "paper_figures" / "2D-torus" / "bound.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
COL_W, FULL_W = 3.3, 6.75
FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 10, 9, 8, 7

d, d0, s = 2, 1, 4.5
a_ker, a_D, a_V = d0 / (2 * s), d / (2 * (s - 2)), d / (2 * s)
L = lambda t: 1.0 + np.log(t)
n = np.logspace(0, 8, 600)
value_only = n ** (a_V - 1) * L(n)
fast = n ** (a_ker - 1) * L(n)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
ms = np.logspace(0, 12, 49)   # up to 1e12 so that the branches reach n = 1e8
cmap = plt.cm.plasma
norm = matplotlib.colors.LogNorm(vmin=ms.min(), vmax=ms.max())
for m in ms:
    env = np.minimum(value_only, fast + m ** (a_D - 1) * L(m))
    ax.loglog(n, env, lw=0.9, color=cmap(0.9 * norm(m)))
    ax2.loglog(n, env / value_only, lw=0.9, color=cmap(0.9 * norm(m)))
ax.loglog(n, value_only, 'k-', lw=1.8, label=r"$m=0$: $n^{-7/9}\log n$")
ax.loglog(n, fast, 'k--', lw=1.4, label=r"$m\to\infty$: $n^{-8/9}\log n$")
ax2.loglog(n, np.ones_like(n), 'k-', lw=1.8)
ax2.loglog(n, fast / value_only, 'k--', lw=1.4)
for a_ in (ax, ax2):
    a_.set_xlim(1, 1e8); a_.set_xlabel("value budget $n$", fontsize=FS_LABEL)
    a_.tick_params(axis='both', labelsize=FS_TICK); a_.grid(True, which='both', alpha=0.3)
ax.set_ylabel(r"bound on $\eta_V^2$", fontsize=FS_LABEL)
ax.set_title("bound (constants set to one)", fontsize=FS_TITLE)
ax2.set_ylabel(r"ratio to the $m=0$ bound", fontsize=FS_LABEL)
ax2.set_title("gain from physics observations", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEG, loc='lower left', framealpha=0.9)
ax2.set_ylim(0.12, 1.1)
ax2.set_yticks([0.15, 0.2, 0.3, 0.5, 0.7, 1.0])
ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax2.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(cmap(np.linspace(0, 0.9, 256))), norm=norm)
cbar = fig.colorbar(sm, ax=ax2, fraction=0.046, pad=0.03)
cbar.set_label("physics budget $m$", fontsize=FS_LABEL)
cbar.ax.tick_params(labelsize=FS_TICK)
fig.tight_layout()
fig.savefig(OUT, dpi=300)
print("saved", OUT)
