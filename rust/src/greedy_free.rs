//! Grid-free (continuous, Newton-based) greedy PIKS acquisition for the 2D
//! flat case (`D = -Δ`) -- the continuous-optimisation alternative to the
//! fixed-pool argmax of `greedy.rs`, as discussed in the implementation appendix of the A-PIKS
//! article ("Maximising the acquisition: grid versus continuous optimisation").
//!
//! Where `greedy.rs`/`sweep.rs` scan a finite pool `X` and maintain the whole
//! pool's variance array by the rank-one downdate, this module instead
//! *maximises* the uncertainty `sigma_{t-1}^2(a)` over the continuous box
//! `[-1,1]^2` at each step, by safeguarded Newton with multiple restarts. The
//! running Gram inverse `G` is still maintained by the exact same bordered
//! inverse update (`greedy::bordered_inverse_update`) -- only the *selection*
//! changes from "argmax over a grid" to "argmax over the continuum".
//!
//! Scope (see the article's remark that continuous optimisation is worth it
//! "in moderate-to-high dimension" -- the grid wins in low dimension): only the
//! **2D flat** case (`Case2D`, `D = -Δ`, RBF kernel) is implemented. There the
//! value, physics/physics and value/physics-cross kernels are all *radial* in
//! `s = ||a-b||^2`, so their gradient and Hessian w.r.t. the probe point `a`
//! follow from a single closed-form radial profile `(f(s), f'(s), f''(s))` via
//! the chain rule (`∇_a s = 2(a-b)`, `∇²_a s = 2 I`). The torus/Matern cases
//! are deliberately out of scope: their kernels are radial in a *chordal*
//! distance and come from `sympy`, so their point-derivatives would need a
//! whole separate (heavy) derivation.
//!
//! The acquisition value/gradient/Hessian follow the implementation appendix's
//! "Gradient and critical points of the uncertainty" lemma and the
//! non-concavity remark:
//!   sigma^2(a)   = kappa - k_a' . (G k_a')
//!   ∇ sigma^2(a) = -2 J_a^T m_a                          (m_a := G k_a')
//!   ∇²sigma^2(a) = -2 J_a^T G J_a - 2 Σ_i (m_a)_i ∇² k_i
//! with `kappa = k(a,a)` constant (stationary), so `∇ k(a,a)=0`.

use ndarray::{Array1, Array2};

use crate::greedy::bordered_inverse_update;
use crate::kernel::Point2;
use crate::rng::Rng;

/// Which representer a point carries: a value representer `phi(x)` or a physics
/// (derivative) representer `sqrt(omega) phi^D(z)`. The kernel between two
/// points depends on the pair of kinds (value/value, physics/physics, or the
/// value/physics cross), each a different radial profile below.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rep {
    Value,
    Physics,
}

/// `(f, f', f'')` w.r.t. `s = ||a-b||^2` of the 2D-flat kernel between a
/// `probe` representer at `a` and an `anchor` representer at `b`, matching --
/// with the same `omega`-scaling `cases::Case2D` applies -- respectively:
/// `pairwise_rbf` (value/value), `pairwise_operator_kernel` (value/physics
/// cross, `D=-Δ`, ×√omega) and `pairwise_operator_operator_kernel`
/// (physics/physics, ×omega), all at `dim=2`.
///
/// Writing `g(s)=exp(-s/2l²)` (so `g'=-g/2l²`, `g''=g/4l⁴`) and each kernel as
/// `P(s) g(s)` with polynomial `P`, the chain rule gives
/// `f'=(P' - P/2l²)g` and `f''=(P'' - P'/l² + P/4l⁴)g`.
fn profile(probe: Rep, anchor: Rep, ell2: f64, omega: f64, s: f64) -> (f64, f64, f64) {
    let g = (-s / (2.0 * ell2)).exp();
    let e4 = ell2 * ell2; // l^4
    match (probe, anchor) {
        (Rep::Value, Rep::Value) => {
            // P = 1
            (g, -g / (2.0 * ell2), g / (4.0 * e4))
        }
        (Rep::Physics, Rep::Physics) => {
            // pairwise_operator_operator_kernel, dim=2:
            // P(s) = s^2/l^8 - 8 s/l^6 + 8/l^4
            let e6 = e4 * ell2;
            let e8 = e4 * e4;
            let p = s * s / e8 - 8.0 * s / e6 + 8.0 / e4;
            let dp = 2.0 * s / e8 - 8.0 / e6;
            let ddp = 2.0 / e8;
            let f = p * g;
            let df = (dp - p / (2.0 * ell2)) * g;
            let ddf = (ddp - dp / ell2 + p / (4.0 * e4)) * g;
            (omega * f, omega * df, omega * ddf)
        }
        (Rep::Value, Rep::Physics) | (Rep::Physics, Rep::Value) => {
            // pairwise_operator_kernel, dim=2:  P(s) = 2/l^2 - s/l^4
            let c = 2.0 / ell2 - s / e4;
            let dc = -1.0 / e4;
            let f = c * g;
            let df = (dc - c / (2.0 * ell2)) * g;
            let ddf = (-dc / ell2 + c / (4.0 * e4)) * g; // P''=0
            let sq = omega.sqrt();
            (sq * f, sq * df, sq * ddf)
        }
    }
}

/// Value, gradient and Hessian (w.r.t. `a`) of the kernel between a `probe`
/// representer at `a` and an `anchor` representer at `b`, from the radial
/// profile via the chain rule. Public for the finite-difference tests.
pub fn kernel_full(
    probe: Rep,
    anchor: Rep,
    ell2: f64,
    omega: f64,
    a: Point2,
    b: Point2,
) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let d = [a[0] - b[0], a[1] - b[1]];
    let s = d[0] * d[0] + d[1] * d[1];
    let (f, df, ddf) = profile(probe, anchor, ell2, omega, s);
    let grad = [df * 2.0 * d[0], df * 2.0 * d[1]];
    let mut hess = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            hess[i][j] = ddf * 4.0 * d[i] * d[j] + if i == j { df * 2.0 } else { 0.0 };
        }
    }
    (f, grad, hess)
}

/// Just the scalar kernel value (used when growing `G`, no derivatives needed).
pub fn kernel_val(probe: Rep, anchor: Rep, ell2: f64, omega: f64, a: Point2, b: Point2) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1]];
    let s = d[0] * d[0] + d[1] * d[1];
    profile(probe, anchor, ell2, omega, s).0
}

/// Newton step direction for *maximisation* of `sigma^2` at a point with
/// gradient `g` and Hessian `h` (2x2). If `h` is negative definite (a concave
/// local model -- `trace<0` and `det>0`), take the Newton step `d = -H^{-1}g`
/// (natural scaling, `alpha0=1`). Otherwise fall back to steepest ascent,
/// rescaled to about half the box so the first trial step is sensible rather
/// than dominated by `g`'s raw magnitude. Returns `(direction, alpha0)`.
fn ascent_direction(g: &[f64; 2], h: &[[f64; 2]; 2], box_len: f64) -> ([f64; 2], f64) {
    let (a, b, c, d) = (h[0][0], h[0][1], h[1][0], h[1][1]);
    let det = a * d - b * c;
    let trace = a + d;
    if det > 1e-12 && trace < 0.0 {
        // -H^{-1} g, with H^{-1} = (1/det)[[d,-b],[-c,a]]
        let hg = [(d * g[0] - b * g[1]) / det, (-c * g[0] + a * g[1]) / det];
        ([-hg[0], -hg[1]], 1.0)
    } else {
        let gnorm = (g[0] * g[0] + g[1] * g[1]).sqrt().max(1e-300);
        ([g[0] / gnorm, g[1] / gnorm], 0.5 * box_len)
    }
}

/// The grid-free greedy engine for one phase of two-phase PIKS on `Case2D`.
///
/// Holds the current set of selected representers (`anchors` + their `Rep`
/// kinds) and the running regularised Gram inverse `g`. Each `select_next`
/// Newton-maximises `sigma^2` over the box, then extends `g` by the exact same
/// bordered inverse update the pool version uses -- so a grid-free run and a
/// (hypothetical, infinitely fine) grid run differ only in *where* each step's
/// argmax lands, never in the linear algebra behind it.
pub struct GreedyFree2D {
    ell2: f64,
    lam: f64,
    omega: f64,
    lo: f64,
    hi: f64,
    restarts: usize,
    newton_iters: usize,
    anchors: Vec<Point2>,
    anchor_types: Vec<Rep>,
    g: Array2<f64>,
    seed: u64,
}

impl GreedyFree2D {
    /// Fresh engine (no data yet). `ell` is the RBF lengthscale, `lam` the
    /// ridge, `omega` the physics weight (1 for `Case2D`), `(lo,hi)` the box
    /// per axis (`(-1,1)`), `restarts`/`newton_iters` the continuous-optimiser
    /// budget, `seed` the PRNG seed for the restart points.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ell: f64,
        lam: f64,
        omega: f64,
        lo: f64,
        hi: f64,
        restarts: usize,
        newton_iters: usize,
        seed: u64,
    ) -> Self {
        GreedyFree2D {
            ell2: ell * ell,
            lam,
            omega,
            lo,
            hi,
            restarts,
            newton_iters,
            anchors: Vec::new(),
            anchor_types: Vec::new(),
            g: Array2::zeros((0, 0)),
            seed,
        }
    }

    /// Warm-start a value phase (fork) from a frozen physics phase: `g_init`
    /// is the physics-only `(m,m)` inverse, `phys_points` the `m` selected
    /// physics locations. Mirrors `sweep::run_one_fork`'s warm start, but the
    /// value points that follow are chosen by Newton rather than pool argmax.
    #[allow(clippy::too_many_arguments)]
    pub fn warm_from_physics(
        ell: f64,
        lam: f64,
        omega: f64,
        lo: f64,
        hi: f64,
        restarts: usize,
        newton_iters: usize,
        seed: u64,
        g_init: Array2<f64>,
        phys_points: Vec<Point2>,
    ) -> Self {
        let anchor_types = vec![Rep::Physics; phys_points.len()];
        GreedyFree2D {
            ell2: ell * ell,
            lam,
            omega,
            lo,
            hi,
            restarts,
            newton_iters,
            anchors: phys_points,
            anchor_types,
            g: g_init,
            seed,
        }
    }

    /// Test-only constructor from an explicit state (arbitrary anchors + a
    /// symmetric matrix in place of `G`), so the finite-difference tests can
    /// exercise `acquisition` on a controlled configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        ell: f64,
        lam: f64,
        omega: f64,
        anchors: Vec<Point2>,
        anchor_types: Vec<Rep>,
        g: Array2<f64>,
    ) -> Self {
        GreedyFree2D { ell2: ell * ell, lam, omega, lo: -1.0, hi: 1.0, restarts: 1, newton_iters: 1, anchors, anchor_types, g, seed: 0 }
    }

    pub fn num_selected(&self) -> usize {
        self.anchors.len()
    }
    pub fn anchors(&self) -> &[Point2] {
        &self.anchors
    }
    pub fn gram_inverse(&self) -> &Array2<f64> {
        &self.g
    }

    fn clamp(&self, p: Point2) -> Point2 {
        [p[0].clamp(self.lo, self.hi), p[1].clamp(self.lo, self.hi)]
    }

    /// `sigma^2(a)` only (no derivatives) -- the cheap evaluation used inside
    /// the line search.
    pub fn acquisition_val(&self, probe: Rep, kappa: f64, a: Point2) -> f64 {
        let t = self.anchors.len();
        if t == 0 {
            return kappa;
        }
        let mut k = Array1::<f64>::zeros(t);
        for i in 0..t {
            k[i] = kernel_val(probe, self.anchor_types[i], self.ell2, self.omega, a, self.anchors[i]);
        }
        let m = self.g.dot(&k);
        kappa - k.dot(&m)
    }

    /// `sigma^2(a)`, its gradient and Hessian w.r.t. `a` (the implementation appendix's lemma).
    pub fn acquisition(&self, probe: Rep, kappa: f64, a: Point2) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        let t = self.anchors.len();
        if t == 0 {
            return (kappa, [0.0, 0.0], [[0.0; 2]; 2]);
        }
        let mut k = Array1::<f64>::zeros(t);
        let mut jmat = Array2::<f64>::zeros((t, 2));
        let mut hess_terms: Vec<[[f64; 2]; 2]> = Vec::with_capacity(t);
        for i in 0..t {
            let (f, grad, hess) =
                kernel_full(probe, self.anchor_types[i], self.ell2, self.omega, a, self.anchors[i]);
            k[i] = f;
            jmat[[i, 0]] = grad[0];
            jmat[[i, 1]] = grad[1];
            hess_terms.push(hess);
        }
        let m = self.g.dot(&k); // (t,)
        let sigma2 = kappa - k.dot(&m);
        // ∇ = -2 J^T m
        let jt_m = jmat.t().dot(&m); // (2,)
        let grad = [-2.0 * jt_m[0], -2.0 * jt_m[1]];
        // ∇² = -2 J^T G J - 2 Σ_i m_i ∇²k_i
        let gj = self.g.dot(&jmat); // (t,2)
        let jtgj = jmat.t().dot(&gj); // (2,2)
        let mut hess = [[0.0; 2]; 2];
        for p in 0..2 {
            for q in 0..2 {
                let mut acc = -2.0 * jtgj[[p, q]];
                for i in 0..t {
                    acc -= 2.0 * m[i] * hess_terms[i][p][q];
                }
                hess[p][q] = acc;
            }
        }
        (sigma2, grad, hess)
    }

    /// Safeguarded projected Newton ascent from one start point: Newton step
    /// where the local model is concave, steepest ascent otherwise, with
    /// Armijo backtracking and box clamping. Returns the converged point and
    /// its `sigma^2`.
    fn newton_ascent(&self, probe: Rep, kappa: f64, start: Point2) -> (Point2, f64) {
        let box_len = self.hi - self.lo;
        let mut x = self.clamp(start);
        let (mut val, mut g, mut h) = self.acquisition(probe, kappa, x);
        for _ in 0..self.newton_iters {
            if (g[0] * g[0] + g[1] * g[1]).sqrt() < 1e-10 {
                break;
            }
            let (dir, alpha0) = ascent_direction(&g, &h, box_len);
            let mut alpha = alpha0;
            let mut moved = false;
            for _ in 0..40 {
                let xn = self.clamp([x[0] + alpha * dir[0], x[1] + alpha * dir[1]]);
                let vn = self.acquisition_val(probe, kappa, xn);
                // Armijo on the actual (post-clamp) move -- clamping can shorten
                // the step, so test the realised displacement, not `alpha*dir`.
                let armijo = 1e-4 * (g[0] * (xn[0] - x[0]) + g[1] * (xn[1] - x[1]));
                if vn > val + armijo {
                    x = xn;
                    val = vn;
                    moved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !moved {
                break;
            }
            let (v2, g2, h2) = self.acquisition(probe, kappa, x);
            val = v2;
            g = g2;
            h = h2;
        }
        (x, val)
    }

    /// Multi-restart continuous maximisation of `sigma^2` over the box. The
    /// article stresses that `sigma^2` is generically multimodal, so several
    /// restarts are needed to target the global max, not a local one. The
    /// restart stream is deterministic in `seed`/`tag` for reproducibility.
    /// Does NOT mutate the engine (a "peek" -- used both to pick the next
    /// point and to read the value-pool sup uncertainty at a physics checkpoint).
    pub fn max_sigma2(&self, probe: Rep, kappa: f64, tag: u64) -> (Point2, f64) {
        // With no data, sigma^2 == kappa everywhere (flat): pick the box centre
        // deterministically rather than an arbitrary restart.
        if self.anchors.is_empty() {
            return ([0.5 * (self.lo + self.hi), 0.5 * (self.lo + self.hi)], kappa);
        }
        let mut rng = Rng::new(self.seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut best_pt = [0.0, 0.0];
        let mut best_val = f64::NEG_INFINITY;
        for _ in 0..self.restarts {
            let start = [
                self.lo + (self.hi - self.lo) * rng.next_f64(),
                self.lo + (self.hi - self.lo) * rng.next_f64(),
            ];
            let (pt, val) = self.newton_ascent(probe, kappa, start);
            if val > best_val {
                best_val = val;
                best_pt = pt;
            }
        }
        (best_pt, best_val)
    }

    /// Maximise `sigma^2`, append the maximiser as a new `probe` representer,
    /// and extend `G` by the bordered inverse update. Returns the selected
    /// point and its `sigma_{t-1}^2` (the "bar sigma" of that step). `tag`
    /// seeds this step's restart stream.
    pub fn select_next(&mut self, probe: Rep, kappa: f64, tag: u64) -> (Point2, f64) {
        let (pt, val) = self.max_sigma2(probe, kappa, tag);
        let t = self.anchors.len();
        let mut k_col = Array1::<f64>::zeros(t);
        for i in 0..t {
            k_col[i] = kernel_val(probe, self.anchor_types[i], self.ell2, self.omega, pt, self.anchors[i]);
        }
        let (g_new, _w, _s) = bordered_inverse_update(&self.g, &k_col, kappa, self.lam);
        self.g = g_new;
        self.anchors.push(pt);
        self.anchor_types.push(probe);
        (pt, val)
    }
}
