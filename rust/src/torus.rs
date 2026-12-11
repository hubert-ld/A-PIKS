//! Matern-7/2 kernel on the 1D and 2D tori -- Rust port of the
//! `matern_torus_*`/`matern_torus2d_*` functions in `src/pikspy/kernel.py`.
//!
//! `src/pikspy/kernel.py` derives these closed forms symbolically at runtime (via
//! sympy) for ANY half-integer `nu`. `scripts/gridsearch_convergence.py`
//! only ever calls it with `NU_TORUS = 3.5` (nu=7/2), so this module hardcodes
//! that one regularity as plain closed-form Rust functions -- a deliberate,
//! documented scoping decision (see the crate's top-level docs), not an
//! oversight. The formulas here were re-derived independently with sympy
//! (`Abs` expressed as `sqrt(s^2)` to get a directly-differentiable
//! expression, common-subexpression-eliminated, then transliterated), and
//! every one is checked against the actual `pikspy.kernel` Python functions in
//! `tests/torus1d_fixture.rs` (36 points, including several exactly-
//! coincident pairs) -- treat that test, not a read-through of the formulas
//! below, as the source of truth for correctness. (An earlier transliteration
//! attempt via sympy's `RustCodePrinter` silently mis-printed
//! `pi*(x-y)/L` as `pi*x - y/L` -- a real printer bug, caught only because
//! this fixture test failed; worked around by pre-expanding the angle into
//! `pi*x/L - pi*y/L` before printing, which sidesteps whatever `Mul`/`Add`
//! case triggers it.)
//!
//! Two points x, y on the circle of period L are compared via the chordal
//! distance `s = 2*sin(pi*(x-y)/L)`, `r = |s|` (matches the Python module's
//! docstring on why chordal rather than wrap-around distance). The physics
//! operator is the Laplacian (second derivative), so the physics/physics
//! block needs the kernel's 4th derivative; nu=7/2 gives a comfortable
//! margin over the nu>2 finiteness requirement for that block.
//!
//! `k`'s closed form is a polynomial in `r` times `exp(-a*r)` and is finite
//! and smooth EVERYWHERE including at `x=y` (`r=0`) -- no special-casing
//! needed. Its 2nd and 4th `y`-derivatives, however, pick up terms that are
//! algebraically finite at `x=y` (a removable singularity: numerator and
//! denominator both vanish) but NOT numerically safe to evaluate naively
//! there -- floating point does not know `0.0/0.0`-shaped subexpressions are
//! supposed to cancel, and this was confirmed to actually produce
//! `inf * 0.0 = NaN` at exact coincidence before the special-casing below was
//! added. Coincident points are common in this codebase (`z_pool`/`x_pool`
//! are literally the same array in `setup_1D_torus`, so a cross-block
//! evaluation routinely lands exactly on a diagonal entry), so this is not an
//! edge case worth skipping: both derivative functions special-case
//! `|x-y| (mod L) ~ 0` using the analytic coincident-point limit instead
//! (independently hand-derived and checked against the same fixture).

// See torus2d.rs's identical attribute for why: these bodies are transcribed
// from a sympy-AST walker's output (one paren per tree node, `Mul(-1, x)`
// printed as `-1.0 * x`), not hand-simplified.
#![allow(unused_parens, clippy::neg_multiply, clippy::double_parens)]

use std::f64::consts::PI;

const SQRT7: f64 = 2.6457513110645907; // sqrt(7), nu=7/2 => a = sqrt(2*nu)/ell = sqrt(7)/ell

/// True iff `x` and `y` are the same point on the period-`l` circle (up to
/// floating-point noise), i.e. `sin(pi*(x-y)/l) ~ 0`.
#[inline]
fn is_coincident_1d(x: f64, y: f64, l: f64) -> bool {
    (PI * (x - y) / l).sin().abs() < 1e-9
}

/// Matern-7/2 Gram value on the 1D torus, matches
/// `matern_torus_kernel_matrix(3.5, ..)`'s per-entry formula. Finite and
/// correct at `x=y` with no special-casing (see module doc).
///
/// Generated (not hand-transcribed) by a small sympy-AST-to-Rust walker that
/// emits one paren per tree node -- see the module doc's note on why: sympy's
/// own `RustCodePrinter` was found to silently mis-distribute a
/// `Mul(coeff, Add(...), exp(...))` pattern, dropping the grouping around the
/// `Add` entirely while still producing syntactically valid, plausible-looking
/// (but numerically wrong) code.
#[allow(non_snake_case)]
pub fn matern_torus_k(x: f64, y: f64, ell: f64, L: f64) -> f64 {
    let x0 = SQRT7;
    let x1 = ((PI * (L).recip() * (x + (-1.0 * y))).sin()).powi(2);
    let x2 = 2.0 * x0 * (x1).powf(0.5) * (ell).recip();
    (1.0 + x2 + ((56.0 / 5.0) * x1 * (ell).powi(-2)) + ((56.0 / 15.0) * x0 * (x1).powf(1.5) * (ell).powi(-3)))
        * (-1.0 * x2).exp()
}

/// `d^2/dy^2 k(x,y)` on the 1D torus, matches `matern_torus_d2_matrix(3.5, ..)`.
/// Value/physics cross block (D on the second argument). See `matern_torus_k`'s
/// doc for how this was generated/verified, and the module doc for why
/// coincident points need the special case below.
#[allow(non_snake_case)]
pub fn matern_torus_d2(x: f64, y: f64, ell: f64, L: f64) -> f64 {
    if is_coincident_1d(x, y, L) {
        // Analytic x->y limit, hand-derived from the general formula's own
        // x->y behaviour and cross-checked against tests/torus1d_fixture.rs.
        return -28.0 * PI.powi(2) / (5.0 * L.powi(2) * ell.powi(2));
    }
    let x0 = (ell).powi(-2);
    let x1 = PI * (L).recip() * (x + (-1.0 * y));
    let x2 = (x1).sin();
    let x3 = (x2).powi(2);
    let x4 = SQRT7;
    let x5 = x4 * (ell).recip();
    let x6 = x5 * (x3).powf(0.5);
    let x7 = ((x1).cos()).powi(2);
    let x8 = (x3).powf(1.5);
    let x9 = x5 * x8;
    (28.0 / 15.0)
        * x0
        * (PI).powi(2)
        * (L).powi(-2)
        * ((-6.0 * x9) + (-3.0 * x7) + (3.0 * x3) + (-18.0 * x6 * x7) + (12.0 * x3 * x6)
            + (28.0 * x0 * (x2).powi(4))
            + (12.0 * x7 * x9 * (x3).recip())
            + (56.0 * x4 * x7 * x8 * (ell).powi(-3)))
        * (-2.0 * x6).exp()
}

/// `d^4/dx^2dy^2 k(x,y)` on the 1D torus, matches
/// `matern_torus_d22_matrix(3.5, ..)`. Physics/physics block (D on both
/// arguments). See `matern_torus_k`'s doc for how this was generated/verified,
/// and the module doc for why coincident points need the special case below.
#[allow(non_snake_case)]
pub fn matern_torus_d22(x: f64, y: f64, ell: f64, L: f64) -> f64 {
    if is_coincident_1d(x, y, L) {
        // Analytic x->y limit, hand-derived from the general formula's own
        // x->y behaviour and cross-checked against tests/torus1d_fixture.rs.
        return 336.0 * PI.powi(4) * (ell.powi(2) + 7.0) / (15.0 * L.powi(4) * ell.powi(4));
    }
    let x0 = (ell).powi(-2);
    let x1 = PI * (L).recip() * (x + (-1.0 * y));
    let x2 = (x1).sin();
    let x3 = (x2).powi(2);
    let x4 = (x3).powf(0.5);
    let x5 = SQRT7;
    let x6 = x5 * (ell).recip();
    let x7 = x4 * x6;
    let x8 = (x1).cos();
    let x9 = (x8).powi(2);
    let x10 = (x2).powi(4);
    let x11 = (x8).powi(4);
    let x12 = (x3).powf(1.5);
    let x13 = x12 * x6;
    let x14 = (784.0 / 5.0) * (ell).powi(-4);
    let x15 = x3 * x9;
    let x16 = x5 * (ell).powi(-3);
    let x17 = x16 * x4;
    let x18 = x12 * x16;
    let x19 = (x3).recip();
    56.0 * x0
        * (PI).powi(4)
        * (L).powi(-4)
        * ((-2.0 / 5.0 * x3) + (2.0 / 5.0 * x9) + (7.0 / 5.0 * x13) + (-1624.0 / 15.0 * x18 * x9)
            + (-308.0 / 5.0 * x11 * x17)
            + (-84.0 / 5.0 * x0 * x15)
            + (-14.0 / 15.0 * x0 * x10)
            + (-11.0 / 5.0 * x3 * x7)
            + (14.0 / 5.0 * x0 * x11)
            + (24.0 / 5.0 * x7 * x9)
            + (28.0 / 5.0 * x18 * x3)
            + (336.0 / 5.0 * x15 * x17)
            + (x10 * x14 * x9)
            + (-1.0 * x11 * x14 * x3)
            + (-4.0 * x13 * x19 * x9)
            + (336.0 / 5.0 * x11 * x18 * x19)
            + (784.0 / 15.0 * x11 * x12 * x5 * (ell).powi(-5)))
        * (-2.0 * x7).exp()
}
