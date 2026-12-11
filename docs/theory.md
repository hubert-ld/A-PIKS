# PIKS: theory and algorithm

<p align="center">

[Overview](../README.md) &nbsp;·&nbsp;
[**Theory**](theory.md) &nbsp;·&nbsp;
[Usage](usage.md) &nbsp;·&nbsp;
[Python API](api-python.md) &nbsp;·&nbsp;
[Rust API](api-rust.md)

</p>

This page summarizes the theory behind the code: the physics-informed
estimator, its computable uncertainty certificates, the two-phase greedy
algorithm and the two lemmas that make it fast, and the convergence analysis
(assumptions, rates, and the saturation phenomenon), following the
accompanying paper *A-PIKS: Active learning for physics-informed kernel
methods* (H. Leroux, L. Brogat-Motte, J. Bona-Pellissier, L. Rosasco).
It assumes RKHS/kernel-ridge-regression background but no prior reading of
the paper itself.

## 1. Setting: physics-informed kernel ridge regression

Let $\mathcal H$ be an RKHS with kernel $k$ and canonical feature map
$\phi(x)=k(x,\cdot)$, and let $\mathcal D$ be a **linear differential
operator of finite order** (Assumption A1) — a directional derivative, a
Laplacian, or any linear PDE operator. When the kernel is smooth enough that
$\mathcal D$ can be applied to it (A2), there is a second representer
$\phi^{\mathcal D}(z) := \mathcal D_1 k(z,\cdot) \in \mathcal H$ such that

$$
u(x) = \langle u, \phi(x)\rangle_{\mathcal H}, \qquad
(\mathcal D u)(z) = \langle u, \phi^{\mathcal D}(z)\rangle_{\mathcal H}
\qquad \text{for every } u \in \mathcal H.
$$

**PIKS** (physics-informed kernel ridge regression) fits value observations
$\{(x_i,y_i)\}_{i=1}^n$ and physics (operator) observations
$\{(z_j,d_j)\}_{j=1}^m$ jointly, with physics weight $\omega>0$ and
regularization $\lambda>0$, using the *unnormalised* objective

$$
\hat u = \operatorname*{arg\,min}_{u\in\mathcal H}
\sum_{i=1}^n \bigl(\langle\phi(x_i),u\rangle - y_i\bigr)^2
+ \omega\sum_{j=1}^m \bigl(\langle\phi^{\mathcal D}(z_j),u\rangle - d_j\bigr)^2
+ \lambda\|u\|_{\mathcal H}^2.
$$

This is a literal transcription of `src/pikspy/model.py`'s `perform_pi` and
`src/pikspy/twod.py`'s `train_pi_krr_2d` (up to the reparametrisation to the
*normalised* objective the notebooks use — the same estimator under
$\omega=\tilde\omega\,n/m$, $\lambda=\tilde\lambda\,n$, a change of variables
that leaves the fit unchanged and is only a bookkeeping convenience for
stating rates in $(n,m)$ rather than $(\tilde\lambda,\tilde\omega)$).

## 2. Pointwise uncertainty certificates

Both the value and the derivative of $\hat u$ carry a **computable,
data-independent** pointwise error bound, in the noiseless regime
($y_i=u^*(x_i)$, $d_j=(\mathcal D u^*)(z_j)$, Assumption A4:
$u^*\in\mathcal H$):

$$
|\hat u(x)-u^*(x)| \le \|u^*\|_{\mathcal H}\,\sigma_V(x), \qquad
\sigma_V^2(x) := \lambda\,\bigl\|(\hat\Sigma_{n,m}+\lambda I)^{-1/2}\phi(x)\bigr\|^2,
$$

$$
|(\mathcal D\hat u)(z)-(\mathcal D u^*)(z)| \le \|u^*\|_{\mathcal H}\,\sigma_{\mathcal D}(z), \qquad
\sigma_{\mathcal D}^2(z) := \lambda\,\bigl\|(\hat\Sigma_{n,m}+\lambda I)^{-1/2}\phi^{\mathcal D}(z)\bigr\|^2,
$$

where $\hat\Sigma_{n,m} = \hat\Sigma_n^{\mathcal V} + \omega\hat\Sigma_m^{\mathcal D}$
is the joint (value + physics) empirical covariance operator. A
push-through/resolvent identity turns this into the familiar finite Gram
form

$$
\sigma^2(x) = k(x,x) - \mathbf k_x^\top (K+\lambda I)^{-1}\mathbf k_x,
$$

which in interpolation ($\lambda\to0$) is the classical *power function* of
scattered-data approximation, and for $\lambda>0$ is exactly the *predictive
posterior variance* of the corresponding Gaussian process. Greedy PIKS is
uncertainty sampling on that GP. Crucially, $\sigma_V$/$\sigma_{\mathcal D}$
depend only on query **locations**, never on the observed values — the
acquisition criterion is purely geometric, computable before any label is
seen. `src/pikspy/uncertainty.py`'s `uncertainty_estimate_3_simple`/
`uncertainty_estimate_3_physics_informed` implement exactly this Gram form
(`uncertainty_estimate_1_*` implement an alternative, coefficient-based bound
from the same argument).

## 3. Two-phase greedy PIKS

The algorithm acquires data with a two-phase greedy rule, each phase a
standard uncertainty-sampling loop on its own candidate pool with a
channel-specific stopping threshold:

**Phase I (physics acquisition).** Starting from $\tilde\Sigma_0^{\mathcal D}=\lambda I$,
repeatedly select

$$
z_j \in \operatorname*{arg\,max}_{z\in\mathcal Z} \sigma_{\mathcal D,j-1}(\psi_z),
\qquad \psi_z := \sqrt\omega\,\phi^{\mathcal D}(z),
$$

query $d_j=(\mathcal D u^*)(z_j)$, and update
$\tilde\Sigma_j^{\mathcal D}\gets\tilde\Sigma_{j-1}^{\mathcal D}+\psi(z_j)\otimes\psi(z_j)$,
until $\sigma_{\mathcal D,j-1}(\psi_j)\le\eta_{\mathcal D}/(\|u^*\|\sqrt\lambda)$
or a cap $m_{\max}$ is hit. Set $m\gets j$ and **freeze** $\tilde\Sigma_m^{\mathcal D}$.

**Phase II (value acquisition).** Starting from $\hat\Sigma_0^{\mathcal V}=0$,
repeatedly select

$$
x_t \in \operatorname*{arg\,max}_{x\in\mathcal X}\sigma_{\mathcal V,t-1}(\phi_x),
\qquad
\sigma^2_{\mathcal V,t-1}(\phi) = \langle\phi,(\tilde\Sigma_m^{\mathcal D}+\hat\Sigma_{t-1}^{\mathcal V}+\lambda I)^{-1}\phi\rangle,
$$

query $y_t=u^*(x_t)$, update $\hat\Sigma_t^{\mathcal V}$, until
$\sigma_{\mathcal V,t-1}(\phi_t)\le\eta_V/(\|u^*\|\sqrt\lambda)$ or a cap $n_{\max}$.

The split is deliberate: Phase I spends its budget $m$ driving derivative
uncertainty below $\eta_{\mathcal D}$, probing $(\ker\mathcal D)^\perp$ where
value labels alone are blind, then **freezes** the resulting covariance.
Phase II spends the value budget $n$ *on top of* this frozen geometry — the
Phase-I inverse acts as a preconditioner for value queries. This ordering
and freezing are exactly what make the convergence analysis of §5 possible
(the "Fischer split" below); running physics first is the natural choice
whenever derivative observations are cheaper or more abundant than clean
value labels.

Both phases of the algorithm — and a "simultaneous" one-phase relaxation
that pools value and physics candidates into a single greedy loop (explored
and *deliberately not adopted*, see the remark below) — reuse the exact same
routine, `pikspy.greedy.greedy_piks`: only the candidate pool and kernel change
between calls.

> **Why not merge the two channels into one pool?** A natural relaxation
> selects, at every step, whichever of a physics or a value candidate has the
> largest *weighted* posterior variance, avoiding a commitment to phase
> ordering. It requires a heuristic to compare two channels living on
> different scales (weight $\omega$, heterogeneous costs), and — critically
> for the theory — summing uncertainties across channels only yields a bound
> in the *mixed* budget $n+m$: the physics and value exponents can no longer
> be separated, and the optimal budget allocation becomes unknown. This is
> why the two-phase design, not the pooled one, is analysed.

## 4. Efficient implementation: two update lemmas

The greedy criterion only ever needs residual variances
$\sigma_{t-1}^2(\psi) = \langle\psi,(\hat\Sigma_{t-1}+\lambda I)^{-1}\psi\rangle$,
which on the Gram side reduce to evaluations of $(K_t+\lambda I)^{-1}$. Two
quantities are maintained incrementally: the regularized inverse
$G_t=(K_t+\lambda I)^{-1}$ itself (also the Phase-II preconditioner), and the
array of residual variances $\{\sigma_t^2(a)\}_{a\in X}$ over the *whole*
candidate pool.

**Lemma (bordered inverse update).** Appending point $x_t$ borders the Gram
matrix, $A_t = \begin{pmatrix}A_{t-1}&\mathbf k\\\mathbf k^\top&c+\lambda\end{pmatrix}$
with $\mathbf k=(k(x_i,x_t))_{i<t}$, $c=k(x_t,x_t)$. With
$\mathbf w_t := G_{t-1}\mathbf k$ and Schur complement
$s_t := (c+\lambda)-\mathbf k^\top\mathbf w_t = \lambda+\sigma_{t-1}^2(x_t) > 0$,

$$
G_t = \begin{pmatrix}G_{t-1}+s_t^{-1}\mathbf w_t\mathbf w_t^\top & -s_t^{-1}\mathbf w_t \\ -s_t^{-1}\mathbf w_t^\top & s_t^{-1}\end{pmatrix},
$$

a standard $2\times2$ block inversion (rank-one Woodbury specialization),
$\mathcal O(t^2)$ per step — note the Schur complement $s_t$ is *exactly*
$\lambda$ plus the uncertainty of the point just selected, so it is already
known at no extra cost.

**Lemma (rank-one variance downdate).** For *any* candidate $a \in X$ with
cross-vector $\mathbf k_a'=(k(a,x_i))_{i<t}$ against the first $t-1$ selected
points, define $g_t(a) := k(a,x_t)-\mathbf k_a'^\top\mathbf w_t$ (the
posterior covariance between $a$ and $x_t$ given the first $t-1$ points).
Then, initializing $\sigma_0^2(a)=k(a,a)$,

$$
\sigma_t^2(a) = \sigma_{t-1}^2(a) - \frac{g_t(a)^2}{s_t}.
$$

The vector $\mathbf w_t$ is **shared across every candidate** — computed
once per step at $\mathcal O(t^2)$, the per-candidate work is a single inner
product $\mathbf k_a'^\top\mathbf w_t$, $\mathcal O(t)$, plus an $\mathcal
O(1)$ update; summed over the pool, $\mathcal O(|X|\,t)$ per step. This is
what removes an entire factor of $T$ that recomputing each
$\sigma_{t-1}^2(a)=k(a,a)-\mathbf k_a^\top G_{t-1}\mathbf k_a$ from scratch
(a fresh $\mathcal O(t^2)$ quadratic form per candidate) would cost.

**Proposition (complexity).** Running the efficient greedy PIKS routine for
$T$ accepted steps over a pool $X$ costs $\mathcal O(T^2|X|)$ time and
$\mathcal O(T^2+|X|)$ memory. **Both** lemmas are needed to reach this:
bordering the inverse alone (Sherman–Morrison maintenance, no shared
downdate) still leaves an $\mathcal O(t^2)$-per-candidate brute-force
variance scan, i.e. $\mathcal O(|X|T^3)$ — the *same* asymptotic bottleneck
as the fully naive variant (full re-inversion at every step). The three
implementations compared empirically in the paper and in
`notebooks/greedy_piks_efficiency.ipynb`:

<div style="overflow-x:auto;">

| Method | Per-step cost | Cumulative cost | Exponent of $T$ when $T\ll\lvert X\rvert$ |
|---|---|---|---|
| **(A) efficient** (both lemmas) | $\mathcal O(t^2+\lvert X\rvert t)$ | $\mathcal O(T^3+\lvert X\rvert T^2)$ | **2** |
| **(B) hybrid** (bordered inverse, brute-force variance) | $\mathcal O(t^2+\lvert X\rvert t^2)$ | $\mathcal O(T^3+\lvert X\rvert T^3)$ | 3 |
| **(C) naive** (full re-inversion + brute-force variance) | $\mathcal O(t^3+\lvert X\rvert t^2)$ | $\mathcal O(T^4+\lvert X\rvert T^3)$ | 3 |

</div>

matching what `src/pikspy/greedy.py`'s `bordered_inverse_update` /
`variance_downdate` / `quadratic_form_sigma2` implement respectively (the
last, brute-force, only ever used as a ground-truth check or to bridge
$\sigma_{\mathcal D}\to\sigma_V$, see §6) — confirmed empirically by fitting
the exponent of $T$ for all three: (A) ≈2, (B) ≈3, (C) ≈3, exactly the gap
the analysis predicts.

**Grid vs. continuous acquisition.** The implementation maximizes
$\sigma_{t-1}^2$ over a finite candidate pool $X\subset\Omega$ rather than
optimizing continuously over $\Omega$. This is the deliberate choice in this
codebase: it parallelizes trivially, is directly compatible with the
$\mathcal O(t)$-per-candidate downdate above, and imposes *no* regularity on
the acquisition — an arbitrary sampling cost or hard feasibility constraint
is handled by simply masking the pool (`pikspy.greedy.greedy_piks`'s
`cost`/`tau`/`cost_budget`/`acquisition_fn` arguments, exercised by
`greedy_piks_cost.ipynb`). The price is the curse of dimensionality
($|X|=N^d$). `greedy_piks_optimization.ipynb` explores the alternative:
since $\sigma_{t-1}^2$'s gradient reuses the *same* matrix-vector product
$\mathbf w_t$ already computed for the value, continuous maximization
(gradient ascent/Newton, generically multimodal so needing multiple
restarts) becomes competitive once $N^d \gg$ (restarts × iterations × $t$),
i.e. in moderate-to-high dimension — but forfeits the downdate's
inter-step amortization, since continuous optimization queries fresh points
each step, none of which has a pre-maintained variance entry.

## 5. Convergence analysis

**Assumptions (beyond A1/A2 above).** (A3) *Boundedness*:
$\kappa_{\mathcal V}^2=\sup_x\|\phi(x)\|^2$,
$\kappa_{\mathcal D}^2=\sup_z\|\phi^{\mathcal D}(z)\|^2$ both finite. (A4)
*Attainability*: $u^*\in\mathcal H$. Plus **noiseless observations**
($y_i=u^*(x_i)$, $d_j=(\mathcal D u^*)(z_j)$ exactly).

Value and physics representers split along
$\mathcal H = \ker\mathcal D \oplus (\ker\mathcal D)^\perp$: every
$\phi^{\mathcal D}(z)\in(\ker\mathcal D)^\perp$, while a value representer
$\phi(x)=\phi_\parallel(x)+\phi_\perp(x)$ has a component in *both* blocks.
The physics representers moreover *generate* the whole complement
(geometric range theorem):
$\overline{\mathrm{span}}\{\phi^{\mathcal D}(z):z\in\Omega\}=(\ker\mathcal D)^\perp$.

The key structural hypothesis strengthens this qualitative density into a
**bounded reconstruction**: there exists $W<\infty$ such that for every
$x\in\Omega$, $\phi_\perp(x)=\int_\Omega\phi^{\mathcal D}(z)\,d\nu_x(z)$ for
some signed measure $\nu_x$ with $\|\nu_x\|_{TV}\le W$. Equivalently (same
constant $W$): a Green-kernel bound, or an $L^\infty$-coercivity bound
$\|v\|_\infty \le W\|\mathcal D v\|_\infty$ on $(\ker\mathcal D)^\perp$. On
the running example below (a periodic Sobolev torus, exactly the setting of
the `*_torus` cases in this codebase), every value Fourier mode is dominated
by its physics counterpart, and this hypothesis holds with an explicit
constant.

**Running example (the torus cases in this codebase).** Let
$\Omega=\mathbb T^d$ with a periodic Matérn kernel of order $s>d/2+2$ (so
$\mathcal H\cong H^s(\mathbb T^d)$) and $\mathcal D = \sum_{i\in S}\partial_{z_i}^2$
a partial Laplacian, $|S|=p$, $d_0:=d-p$. Fourier diagonalization makes
$\ker\mathcal D$ the modes with $k_S=0$ (an $H^s(\mathbb T^{d_0})$ block,
finite-dimensional for $d_0=0$) and $(\ker\mathcal D)^\perp$ the rest. This is
exactly `src/pikspy/kernel.py`'s `matern_torus_*`/`matern_torus2d_*` and
`gridsearch_convergence.py`'s `1D_torus`/`2D_torus_{partial,full}` cases,
where $d_0=0$ for the **full** Laplacian (kernel block is just the
constants) and $d_0=1$ for the **partial** Laplacian $\partial_x^2$ (kernel
block is all of $H^s(\mathbb T^1)$, infinite-dimensional).

**Proof strategy (shared template, both phases).** (1) *Base inequality*:
every accepted query has posterior variance above threshold; summing over
accepted steps gives a fundamental inequality
$\omega m \eta_{\mathcal D}^2/(\lambda\|u^*\|^2) \le \sum_j\sigma_{\mathcal D,j-1}^2(\psi_j)$
(and the value-phase analogue). (2) *Upper bound by the information gain*:
a concavity bridge plus determinant telescoping turns that same sum into the
**information gain**
$\gamma_T := \log\det(I+\hat\Sigma_T/\lambda) = \log\det(I+K_T/\lambda)$ (a
standard quantity in GP bandit theory, monotone submodular in the selected
set, so greedy is within a $(1-1/e)$ factor of the maximum information gain
$\gamma_T^{\max}$ — bounding by $\gamma_T^{\max}$ costs only this constant).
(3) *Sublinearity ⇒ rate*: because $\gamma_T$ grows sublinearly for the
kernels considered, the (linear) base inequality must eventually stop being
satisfiable, forcing **finite termination**, and combining the two bounds
yields an explicit rate.

**Physics-phase rate.** With $\kappa_{\mathcal D}^2=\sup_z\|\phi^{\mathcal D}(z)\|^2$,

$$
m\,\bar\eta_{\mathcal D}^2 \le \frac{\kappa_{\mathcal D}^2}{\log(1+\omega\kappa_{\mathcal D}^2/\lambda)}\,\gamma(\hat\Sigma_m^{\mathcal D},\lambda/\omega),
\qquad \bar\eta_{\mathcal D}^2 := \eta_{\mathcal D}^2/\|u^*\|^2.
$$

If the physics information gain grows as
$\gamma(\hat\Sigma_m^{\mathcal D},\lambda/\omega)=\mathcal O(m^{\alpha_{\mathcal D}}\log m)$,
this gives, at $\lambda\asymp\kappa^2$, $\omega\asymp1$,

$$
\eta_{\mathcal D}^2 \lesssim m^{\alpha_{\mathcal D}-1}\log m.
$$

For $\alpha_{\mathcal D}<1$, the physics threshold vanishes as $m\to\infty$:
Phase I reaches *any* target $\eta_{\mathcal D}>0$ in finitely many steps.

**Value-phase rate.** Phase II is analysed through the orthogonal split
above. The total Phase-II information gain
$\gamma(\hat\Sigma_m^{\mathcal D}+\hat\Sigma_n^{\mathcal V},\lambda) - \gamma(\hat\Sigma_m^{\mathcal D},\lambda/\omega)$
splits, via a **Fischer-inequality argument** (since $\tilde\Sigma_m^{\mathcal D}$
is entirely supported on $(\ker\mathcal D)^\perp$), into

$$
\underbrace{\gamma(\hat\Sigma_{\ker},\lambda)}_{\text{on } \ker\mathcal D \text{ (physics-invisible)}} \;+\; \underbrace{\gamma_\perp(\lambda)}_{\text{on } (\ker\mathcal D)^\perp \text{ (physics-controllable)}}.
$$

The bounded-reconstruction hypothesis lets Phase I's own stopping guarantee
($\sup_z \sigma_{\mathcal D}^2(z)\le\bar\eta_{\mathcal D}^2$) control
$\gamma_\perp$, giving

$$
\bar\eta_V^2 \le \frac{\kappa_{\mathcal V}^2}{n\log(1+\kappa_{\mathcal V}^2/\lambda)}\Bigl[\gamma_{\ker}(\lambda) + n\log\bigl(1+W^2\bar\eta_{\mathcal D}^2/\lambda\bigr)\Bigr].
$$

**Theorem (optimised value rate).** Combining the two rates, at
$\lambda\asymp\kappa^2$, $\omega\asymp1$, writing
$\alpha_{\ker}$ for the information-gain exponent restricted to $\ker\mathcal D$:

$$
\boxed{\;\eta_V^2 \;\lesssim\; \underbrace{n^{\alpha_{\ker}-1}\log n}_{\text{value term (invisible to physics)}} \;+\; \underbrace{m^{\alpha_{\mathcal D}-1}\log m}_{\text{physics term}}\;}
\qquad \alpha_{\ker},\,\alpha_{\mathcal D} < 1.
$$

### 5.1 Saturation: what the notebooks and gridsearch scripts actually plot

The two terms above play **asymmetric roles**: the value term is what must
still be learned in $\ker\mathcal D$ — the subspace physics can never see —
while the physics term is controlled entirely by the Phase-I threshold. For
*fixed* $n$, increasing $m$ only shrinks the second term, so beyond a
critical budget the bound stops improving. Saturation is a property of this
**upper bound** on the certificate, not a statement about the realised error;
the paper also shows (variational form restricted to $\ker\mathcal D$) an
$m$-independent floor $\sigma_V\ge\sigma_{0,n}$, so the certificate itself
cannot be pushed below that floor by physics data alone. Three regimes of the
bound:

1. **Differential-limited** ($m$ small): $m^{\alpha_{\mathcal D}-1}\log m$
   dominates, more physics still helps.
2. **Threshold** $m_\star$: the two terms balance,
   $m_\star^{\alpha_{\mathcal D}-1}\log m_\star \asymp n^{\alpha_{\ker}-1}\log n$.
3. **Saturated** ($m \gg m_\star$): the bound is dominated by
   $\gamma(\hat\Sigma_{\ker},\lambda)$, independent of $m$ — extra physics no
   longer improves the bound.

For Matérn kernels one always has $\alpha_{\ker}<\alpha_{\mathcal D}$ (the
block $\ker\mathcal D$ is both lower-dimensional and smoother — order $s$
against $s{-}2$, the order of $\mathcal D$ subtracted), so the
physics-invisible value term is the ultimate bottleneck. This is precisely
what `outputs/1D_greedy_piks/saturation_regimes.png` and
`scripts/plot_from_csv.py`'s `save_saturation_and_decay_plot` visualize: a
fixed value budget $n=20$, sweeping $m$, shows the differential-limited
regime, the saturated regime, and the crossover $m_\star$.

**Explicit torus rate.** On $\mathbb T^d$ with an $H^s$ kernel and partial
Laplacian $\mathcal D$ ($d_0$ as defined above), for $s>d/2+2$,

$$
\alpha_{\ker} = \frac{d_0}{2s}, \qquad
\alpha_{\mathcal D} = \frac{d}{2(s-2)}.
$$

For $d_0=0$ (full Laplacian) the kernel block is one-dimensional and the
value term reduces to $\log n / n$ — matching why the `2D_torus_full` case's
true-error prefix nearly vanishes on its own (physics alone almost
determines $u^*$), while `2D_torus_partial`'s prefix stays flat (§6).

### 5.2 Where the exponents come from

The exponents above are information-gain exponents,
$\gamma_T=\mathcal O(T^{\alpha}\log T)$, taken from the Matérn/Sobolev bound of
Vakili, Khezeli & Picheny (2021, Thm. 3): on $\mathbb T^d$, an $H^s$ kernel has
$\alpha=d/(2s)$. The paper applies it twice. The physics block
$\phi^{\mathcal D}$ lives in $H^{s-2}(\mathbb T^d)$ (two derivatives lost),
which gives $\alpha_{\mathcal D}=d/(2(s-2))$; the kernel block
$\ker\mathcal D$ is an $H^s$ space on the $d_0$ coordinates that
$\mathcal D$ does not differentiate, which gives $\alpha_{\ker}=d_0/(2s)$
(and a purely logarithmic gain when $d_0=0$). The condition $s>d/2+2$ makes
the physics representers well defined. This codebase's default Matérn
smoothness for the torus cases, $\nu=7/2$ ($s=\nu+d/2$), satisfies it for
$d=1$ and $d=2$.

## 6. Where each idea lives in code

<div style="overflow-x:auto;">

| Concept (paper) | Python | Rust |
|---|---|---|
| Bordered inverse update / rank-one downdate | `src/pikspy/greedy.py` | `rust/src/greedy.rs` |
| Phase I / Phase II / simultaneous, one routine | `greedy_piks` | `greedy_piks` |
| $\sigma_V$, $\sigma_{\mathcal D}$ (Gram form) | `src/pikspy/uncertainty.py` | `greedy::quadratic_form_sigma2` |
| Log-spaced checkpoints | `log_checkpoints` (`scripts/gridsearch_convergence.py`) | `sweep::log_checkpoints` |
| Fork selection (different physics budgets $m$) | `pick_fork_ms` | `sweep::pick_fork_ms` |
| Two fork-budget modes (shared vs. per-fork $n$) | `t_values_max` CLI flag | `sweep::ForkBudget` |
| 1D RBF value/physics kernels ($\mathcal D=d/dx$) | `src/pikspy/kernel.py` | `rust/src/kernel.rs` |
| 1D torus Matérn kernels ($\mathcal D=\Delta$, $d_0=0$) | `src/pikspy/kernel.py` (`matern_torus_*`) | `rust/src/torus.rs` |
| 2D torus Matérn kernels (partial/full Laplacian) | `src/pikspy/kernel.py` (`matern_torus2d_*`) | `rust/src/torus2d.rs` |
| Per-case wiring (pool, kernel, target) | `setup_1D` etc. | `cases::Case1D` etc. via the `Case` trait |
| Cost-penalized / budget-constrained acquisition | `greedy_piks`'s `cost`/`tau`/`cost_budget` | not ported (see `docs/api-rust.md`) |
| Continuous (non-grid) acquisition maximization | `greedy_piks_optimization.ipynb` | not ported |

</div>

For the exact function-level API, see [`docs/api-python.md`](api-python.md)
and [`docs/api-rust.md`](api-rust.md); for how to run the experiments that
produce the saturation/forking plots above, see [`docs/usage.md`](usage.md).
