//! Synthetic target functions -- Rust port of `src/pikspy/synthetic.py` (1D) and the
//! target-function part of `src/pikspy/twod.py` (2D), scoped to what
//! `scripts/gridsearch_convergence.py`'s case setups (`setup_1D`, `setup_1D_torus`,
//! `setup_2D`, `setup_2D_torus`) actually use.

use crate::kernel::Point2;

// ============================================================
// 1D (matches pikspy.synthetic, used by setup_1D)
// ============================================================

/// u*(x) = sin(2*pi*x), matches `pikspy.synthetic.u_star`.
pub fn u_star_1d(x: f64) -> f64 {
    (2.0 * std::f64::consts::PI * x).sin()
}

/// du*/dx = 2*pi*cos(2*pi*x), matches `pikspy.synthetic.u_star_prime`.
pub fn u_star_prime_1d(x: f64) -> f64 {
    2.0 * std::f64::consts::PI * (2.0 * std::f64::consts::PI * x).cos()
}

// ============================================================
// 1D torus (matches the inline lambdas in gridsearch_convergence.py's setup_1D_torus)
// ============================================================

pub fn u_star_1d_torus(x: f64) -> f64 {
    (2.0 * std::f64::consts::PI * x).sin()
}

pub fn u_star_prime_1d_torus(x: f64) -> f64 {
    -4.0 * std::f64::consts::PI.powi(2) * (2.0 * std::f64::consts::PI * x).sin()
}

// ============================================================
// 2D (matches pikspy.twod, used by setup_2D)
// ============================================================

/// u(x,y) = sin(pi*x) * sin(pi*y), matches `pikspy.twod.sin_product_solution`.
pub fn sin_product_solution(p: Point2) -> f64 {
    (std::f64::consts::PI * p[0]).sin() * (std::f64::consts::PI * p[1]).sin()
}

/// Harmonic (physics-invisible under the Laplacian used here in the sense
/// that it is what gridsearch adds as an out-of-kernel-image component, see
/// `setup_2D`'s `ALPHA_2D` weight) -- matches `pikspy.twod.harmonic_solution`.
pub fn harmonic_solution(p: Point2) -> f64 {
    (std::f64::consts::PI * p[0]).sinh() * (std::f64::consts::PI * p[1]).sin()
}

/// Laplacian of `sin_product_solution`: -2*pi^2*sin(pi*x)*sin(pi*y), matches
/// `pikspy.twod.laplacian_sin_product`.
pub fn laplacian_sin_product(p: Point2) -> f64 {
    let factor = -2.0 * std::f64::consts::PI.powi(2);
    factor * (std::f64::consts::PI * p[0]).sin() * (std::f64::consts::PI * p[1]).sin()
}

// ============================================================
// 2D disk (Rust-only case, no Python equivalent -- see cases::Case2DDisk)
// ============================================================

/// u(x,y) = xy(1 - x^2 - y^2): vanishes on the unit circle r=1 (homogeneous
/// Dirichlet, automatic), and is not a Laplacian eigenfunction -- unlike
/// `sin_product_solution`, so the physics (Laplacian) and value signals carry
/// genuinely different spatial patterns here.
pub fn u_star_2d_disk(p: Point2) -> f64 {
    let (x, y) = (p[0], p[1]);
    x * y * (1.0 - x * x - y * y)
}

/// Laplacian of `u_star_2d_disk`: d/dx^2[xy(1-x^2-y^2)] = -6xy,
/// d/dy^2[xy(1-x^2-y^2)] = -6xy, sum = -12xy. Checked against finite
/// differences in `rust/tests/disk_case.rs`.
pub fn laplacian_u_star_2d_disk(p: Point2) -> f64 {
    -12.0 * p[0] * p[1]
}

/// D=d^2/dr^2 applied to `u_star_2d_disk` (literal, no (1/r)d/dr term). In
/// polar coordinates u* = (r^2-r^4)/2 * sin(2*theta), so d^2u*/dr^2 =
/// (1-6r^2)*sin(2*theta) = 2xy(1-6r^2)/r^2 (sin(2theta)=2xy/r^2). Checked
/// against finite differences in `rust/tests/disk_operators.rs`.
pub fn d2r_u_star_2d_disk(p: Point2) -> f64 {
    let (x, y) = (p[0], p[1]);
    let r2 = x * x + y * y;
    2.0 * x * y * (1.0 - 6.0 * r2) / r2
}

/// D=d^2/dtheta^2 applied to `u_star_2d_disk` (literal, no 1/r^2 term). u* is
/// proportional to sin(2*theta) angularly, so d^2/dtheta^2 just multiplies by
/// -4 -- collapses to exactly `-4*u_star_2d_disk(p)`.
pub fn d2theta_u_star_2d_disk(p: Point2) -> f64 {
    -4.0 * u_star_2d_disk(p)
}

// ============================================================
// 2D torus (matches the inline closures in gridsearch_convergence.py's setup_2D_torus)
// ============================================================

pub fn u_star_2d_torus(p: Point2) -> f64 {
    let (x, y) = (p[0], p[1]);
    (std::f64::consts::PI * x).cos()
        + 0.5 * (std::f64::consts::PI * y).sin()
        + 0.3 * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin()
}

/// d^2/dx^2 u*, matches `dxx_u_star_torus` (the "partial" operator's target).
pub fn dxx_u_star_2d_torus(p: Point2) -> f64 {
    let (x, y) = (p[0], p[1]);
    let pi2 = std::f64::consts::PI.powi(2);
    -pi2 * (std::f64::consts::PI * x).cos()
        - 0.3 * pi2 * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin()
}

/// Full Laplacian of u*, matches `full_laplacian_u_star_torus` (the "full"
/// operator's target): dxx + dyy.
pub fn full_laplacian_u_star_2d_torus(p: Point2) -> f64 {
    let (x, y) = (p[0], p[1]);
    let pi2 = std::f64::consts::PI.powi(2);
    let dyy = -0.5 * pi2 * (std::f64::consts::PI * y).sin()
        - 0.3 * pi2 * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin();
    dxx_u_star_2d_torus(p) + dyy
}
