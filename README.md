<p align="center">
<img src="assets/malga.jpg" alt="MaLGa" height="52">
&nbsp;&nbsp;&nbsp;&nbsp;
<img src="assets/unige.jpg" alt="University of Genoa" height="52">
</p>

# A-PIKS: Active Learning for Physics-Informed Kernel Methods

Code accompanying the paper *A-PIKS: Active Learning for Physics-Informed Kernel
Methods* by Hubert Leroux, Luc Brogat-Motte, Joachim Bona-Pellissier and Lorenzo
Rosasco (MaLGa, University of Genoa): [arXiv:2612.15598](https://arxiv.org/abs/2612.15598).
See [Citation](#citation).

<p align="center">

[**Overview**](README.md) &nbsp;·&nbsp;
[Theory](docs/theory.md) &nbsp;·&nbsp;
[Usage](docs/usage.md) &nbsp;·&nbsp;
[Python API](docs/api-python.md) &nbsp;·&nbsp;
[Rust API](docs/api-rust.md)

</p>

This repository implements and studies **PIKS**, a physics-informed kernel ridge
regression estimator paired with a **two-phase greedy active-learning algorithm**:
a physics-acquisition phase that queries differential-operator observations
(e.g. a derivative or a Laplacian), followed by a value-acquisition phase that
queries the target function itself — both driven by posterior-uncertainty
certificates. It also contains a compact tutorial on plain kernel ridge
regression (KRR), physics-informed KRR, and simple uncertainty-driven active
learning, which the greedy-PIKS series builds on.

The `notebooks/greedy_piks_*` series reproduces the numerical experiments and
complexity claims of the accompanying paper: physics-phase uncertainty decay,
the two-phase saturation mechanism, global-budget "forking" trajectories,
true-error validation, and animations of the active-learning process — in 1D
and 2D, on plain domains and on tori. `pikspy` (Python, `src/pikspy/`) and
`rust/` (a Rust port, for speed on large sweeps) implement the algorithm
itself; see
**[`docs/`](docs/)** for full documentation.

## Highlights

### Active-learning animations

Watch the greedy point selection and the reconstructed field converge, phase
by phase (physics queries first, then value queries).

<table>
<tr>
<td width="50%">
<img src="outputs/1D_greedy_piks/greedy_learning.gif" width="100%">
<p align="center"><sub>1D, <code>D=d/dx</code> — <code>greedy_piks_1D.ipynb</code></sub></p>
</td>
<td width="50%">
<img src="outputs/2D_greedy_piks/greedy_learning_2D.gif" width="100%">
<p align="center"><sub>2D, Laplacian — <code>greedy_piks_2D.ipynb</code></sub></p>
</td>
</tr>
<tr>
<td width="50%">
<img src="outputs/1D_greedy_piks_torus/greedy_learning_torus.gif" width="100%">
<p align="center"><sub>1D torus, Laplacian (<code>d_0=0</code>) — <code>greedy_piks_1D_torus.ipynb</code></sub></p>
</td>
<td width="50%">
<img src="outputs/2D_greedy_piks_torus/learning_fields_full_2D_torus.gif" width="100%">
<p align="center"><sub>2D torus, full Laplacian, Matérn kernel — <code>greedy_piks_2D_torus.ipynb</code></sub></p>
</td>
</tr>
</table>
<p align="center"><sub>GIFs are frame-sampled (log-spaced, denser at the start of each phase) from the full-resolution <code>.mp4</code> animations next to each of these files under <code>outputs/</code>.</sub></p>

### Two-phase saturation and uncertainty decay

The central empirical mechanism: physics-only queries drive down the
physics-pool uncertainty $\bar\sigma_{\mathcal D}$, which *prepares* — but does
not by itself solve — the value problem. The value phase then accelerates,
before saturating once a fixed kernel floor takes over. See
[`docs/theory.md`](docs/theory.md) for the full explanation.

<table>
<tr>
<td width="50%">
<img src="outputs/1D_greedy_piks/phase1_physics_decay.png" width="100%">
<p align="center"><sub>Phase I physics-uncertainty decay (1D, <code>D=d/dx</code>): plateau while coverage is still local, sharp transitory collapse, tail slope ≈ −0.55.</sub></p>
</td>
<td width="50%">
<img src="outputs/1D_greedy_piks/saturation_and_decay.png" width="100%">
<p align="center"><sub>Left: physics-only prefix vs. physics budget <code>m</code>, saturating past <code>m*</code>. Right: Phase-II decay branches per <code>m</code>, bold black = plain KRR (<code>m=0</code>).</sub></p>
</td>
</tr>
<tr>
<td width="50%">
<img src="outputs/1D_greedy_piks/fork_decay.png" width="100%">
<p align="center"><sub>Global-budget view: value phases forking off the physics-only trunk at every <code>m</code>. Physics-assisted forks (<code>m≈30–40</code>) reach about half the uncertainty of plain KRR at equal total budget.</sub></p>
</td>
<td width="50%">
<img src="outputs/1D_greedy_piks/fork_true_error.png" width="100%">
<p align="center"><sub>Same construction, tracking the true error ‖û−u*‖∞ instead of the certificate: physics-assisted forks settle well below the classical-KRR baseline.</sub></p>
</td>
</tr>
</table>

<p align="center">
<img src="outputs/1D_greedy_piks/saturation_regimes.png" width="55%">
</p>
<p align="center"><sub>Saturation at fixed value budget (<code>n=20</code>): a differential-limited regime where extra physics still helps, and a saturated regime where a fixed kernel floor makes it useless, crossing over at <code>m*</code>.</sub></p>

**Two dimensions, torus, two operators.** The same mechanism on the torus with
a Matérn-7/2 kernel, comparing a partial Laplacian ($\ker\mathcal D$
infinite-dimensional, $d_0=1$) against the full Laplacian
($\ker\mathcal D=$ constants, $d_0=0$):

<table>
<tr>
<td width="50%"><img src="outputs/2D_greedy_piks_torus/fork_decay_2D_torus.png" width="100%"></td>
<td width="50%"><img src="outputs/2D_greedy_piks_torus/fork_true_error_2D_torus.png" width="100%"></td>
</tr>
</table>
<p align="center"><sub>Left: certificate forking view for both operators — the physics-only prefix stays essentially flat, yet every fork accelerates sharply (Phase I prepares Phase II). Right: true error — the full-Laplacian prefix itself plunges (physics alone nearly determines <code>u*</code>), while the partial-Laplacian prefix stays flat but still enables an acceleration that overtakes classical KRR.</sub></p>

### Efficient implementation: empirical complexity

`pikspy.greedy` implements the two speedups behind `greedy_piks` — a bordered-
inverse update and a rank-one variance downdate — claimed to bring the cost
down from $\mathcal O(T^4)$ (naive re-solving) to $\mathcal O(T^2|X|)$.
`notebooks/greedy_piks_efficiency.ipynb` benchmarks three variants: **(A)** the
efficient routine, **(B)** inverse-update only (no downdate), **(C)** fully
naive.

<p align="center">
<img src="outputs/greedy_piks_efficiency/complexity_A_B_C_pool_100_000.png" width="100%">
</p>
<p align="center"><sub>Fitted exponent of <code>T</code> confirms the theory: (A) ≈2, (B) ≈3 — dropping just the variance downdate costs a full extra factor of <code>T</code>, exactly the O(T²|X|) vs. O(T³|X|) gap the analysis predicts.</sub></p>

A Rust port (`rust/`) of the same sweep runs ~2.8× faster single-threaded and
scales to problem sizes the Python version can't reach in reasonable time —
see [`docs/usage.md`](docs/usage.md#4-grid-search-convergence-study-rust).

## Quick start

```bash
pip install -e ".[notebooks]"
jupyter notebook   # open notebooks/simple_krr.ipynb first
```

Full install/run instructions (notebooks, the grid-search convergence study
in Python or Rust, and its plotting step) are in
**[`docs/usage.md`](docs/usage.md)**.

## Documentation

- **[`docs/theory.md`](docs/theory.md)** — the PIKS estimator and two-phase
  greedy algorithm, the bordered-inverse-update / rank-one-downdate lemmas
  and their complexity, the $\sigma_{\mathcal D}$ vs. $\sigma_V$ distinction,
  the saturation/forking phenomenon, and the torus/Matérn kernel cases.
- **[`docs/usage.md`](docs/usage.md)** — install, run every notebook and
  script, all CLI flags for `scripts/gridsearch_convergence.py` and the Rust
  `gridsearch` binary, the plotting step, and the output directory/CSV
  format.
- **[`docs/api-python.md`](docs/api-python.md)** — function-by-function
  reference for the `pikspy` package.
- **[`docs/api-rust.md`](docs/api-rust.md)** — function-by-function reference
  for the `rust/src/` crate.

## Repository layout

- `notebooks/` — tutorial and greedy-PIKS notebooks, see the guide below.
- `src/pikspy/` — the Python package: kernels, solver, uncertainty
  estimators, training helpers, active-learning selection, and the efficient
  greedy PIKS engine (`pikspy.greedy`). Installed with `pip install -e .`
  (or `pip install -e ".[notebooks]"` for the notebook extras). See
  [`docs/api-python.md`](docs/api-python.md).
- `rust/` — a Rust port of the greedy PIKS engine and sweep, for speed on
  large grid-search runs. See [`docs/api-rust.md`](docs/api-rust.md).
- `scripts/` — `gridsearch_convergence.py` (the sweep driver) and
  `plot_from_csv.py` (the single home for all resulting plots); its Rust CLI
  counterparts (`rust/src/bin/gridsearch.rs`, `gridsearch_grid_free.rs`) live
  with the crate. See [`docs/usage.md`](docs/usage.md).
- `scripts/paper_figures/` — standalone scripts for the figures of the paper's
  numerical section (see [Reproducing the paper figures](#reproducing-the-paper-figures)).
- `outputs/` — figures, animations, and CSVs generated by the notebooks and
  scripts. Only the files shown in this README and the paper-figure outputs are
  versioned; everything else is regenerated by running the notebooks.

## Notebook guide

**Foundations** (read first, in order):

1. `notebooks/simple_krr.ipynb` — 1D KRR on a toy function: regularization
   sweep, uncertainty estimation, and a basic uncertainty-driven point-selection loop.
2. `notebooks/pi_krr.ipynb` — adds physics-informed terms: value + derivative
   observations, combined kernel blocks, a regularization/physics-weight sweep.
3. `notebooks/1D_krr_vs_pi.ipynb` — compares standard KRR and physics-informed KRR in 1D.
4. `notebooks/2D_krr_vs_pi.ipynb` — compares standard KRR and physics-informed
   KRR on a 2D diffusion-style example.
5. `notebooks/2D_active_learning.ipynb` — active-learning strategies in 2D.

**Greedy PIKS series** (numerical experiments behind the paper):

6. `notebooks/greedy_piks_1D.ipynb` — 1D, $\mathcal D=d/dx$: physics-phase
   decay, two-phase saturation, global-budget forking, true-error validation,
   and the active-learning animation.
7. `notebooks/greedy_piks_1D_torus.ipynb` — same analyses on the 1D torus with
   $\mathcal D=\Delta$ (degenerate case, $d_0=0$).
8. `notebooks/greedy_piks_2D.ipynb` — the 2D analogue, $\mathcal D=-\Delta$ on
   $[-1,1]^2$; `greedy_piks` is unchanged, it never assumed a dimension.
9. `notebooks/greedy_piks_2D_torus.ipynb` — 2D torus with a Matérn-$\nu$
   kernel, comparing a partial ($\partial_x^2$) and a full ($\Delta$) Laplacian
   side by side.
10. `notebooks/greedy_piks_efficiency.ipynb` — empirical complexity of the
    efficient routine vs. two slower baselines (see Highlights above).
11. `notebooks/greedy_piks_simultaneous.ipynb` — the one-phase alternative
    (physics and value candidates pooled together) floated and dismissed in
    the paper's discussion, run for comparison.
12. `notebooks/greedy_piks_baselines.ipynb` — A-PIKS against non-adaptive
    designs (regular grids, scrambled Sobol, uniform random, ablations, joint
    greedy, KRR) at equal budgets $(n,m)$ on the 1D and 2D tori: certificate,
    exact worst-case error and realised error, with paired win rates (paper
    appendix "Comparison with non-adaptive designs").
13. `notebooks/greedy_piks_cost.ipynb` — acquisition rules that also account
    for a sampling cost $c:\Omega\to\mathbb R_{>0}$ (additive penalty, gain
    penalty, budget-constrained).
14. `notebooks/greedy_piks_optimization.ipynb` — continuous maximization of
    the acquisition (gradient ascent / Newton) instead of a grid search,
    with the grid-vs-continuous cost trade-off discussed in the paper's
    implementation appendix.
15. `notebooks/greedy_piks_noise.ipynb` — the greedy algorithm under
    observation noise.

## Reproducing the paper figures

| Paper | Source | Output |
|---|---|---|
| Section 5.1 (1D torus: Phase I decay, saturation, forks, realised error) | `python scripts/paper_figures/fig_torus1d.py` (≈15 s) | `outputs/paper_figures/1D-torus/` |
| Section 5.2 (2D torus bound) | `python scripts/paper_figures/fig_bound_2d.py` | `outputs/paper_figures/2D-torus/bound.png` |
| Section 5.2 (2D torus, partial Laplacian: Phase I prefix and Phase II branches) | `python scripts/gridsearch_convergence.py --cases 2D_torus --ell-values 2 --lam-values 1e-4` (or the Rust `gridsearch`), then `python scripts/plot_from_csv.py outputs/gridsearch --paper` | `saturation_and_decay-paper.png` in the `2D_torus_partial` config folder under `outputs/gridsearch/` |
| Complexity figure | `notebooks/greedy_piks_efficiency.ipynb` | `outputs/greedy_piks_efficiency/` |
| Appendix "Comparison with non-adaptive designs" (figures and table) | `notebooks/greedy_piks_baselines.ipynb` | `outputs/greedy_piks_baselines/` |

Run the scripts from the repository root after `pip install -e .`; the
grid-search flags and presets are documented in [`docs/usage.md`](docs/usage.md). The
baselines notebook reads its cached results from
`outputs/greedy_piks_baselines/baselines.json`; set `RECOMPUTE = True` in it to
rerun the full study.

## Notes

- The notebooks and package use the same numerical formulas, so results in
  code and in the tutorial stay aligned.
- The greedy-PIKS notebooks all call the same `pikspy.greedy.greedy_piks`
  routine; only the kernel, domain, and physics operator change between them.
- If you extend the project, keep new generated figures/animations under
  `outputs/<notebook-name>/` so the layout stays organized, and keep new
  detailed documentation in `docs/` rather than growing this file.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{leroux2026apiks,
  title         = {{A-PIKS}: Active Learning for Physics-Informed Kernel Methods},
  author        = {Leroux, Hubert and Brogat-Motte, Luc and Bona-Pellissier, Joachim and
                   Rosasco, Lorenzo},
  year          = {2026},
  eprint        = {2612.15598},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.15598}
}
```

## License

MIT, see [`LICENSE`](LICENSE).
