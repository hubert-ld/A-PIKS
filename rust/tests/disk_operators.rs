//! Correctness tests for the disk case's Radial/Orthoradial polar operators
//! (`piks::kernel`'s `*_radial`/`*_orthoradial` functions and
//! `piks::cases::Case2DDisk`'s `DiskOperator::Radial`/`Orthoradial`).
//!
//! These closed forms are the delicate part of the disk-operator feature (a
//! Plan-agent derivation pass used sympy + finite differences to derive and
//! cross-check them, and caught a real hand-derivation error in the
//! Orthoradial diagonal along the way -- see `cases::Case2DDisk`'s module
//! doc), so this file re-verifies every one of them independently against
//! finite differences taken directly from the literal, un-normalised polar
//! definitions (`D=d^2/dr^2`, `D=d^2/dtheta^2`) rather than trusting the
//! closed forms' own algebra.

use ndarray::Array1;

use piks::cases::{Case, Case2DDisk, DiskOperator};
use piks::kernel::{
    pairwise_operator_kernel_orthoradial, pairwise_operator_kernel_radial,
    pairwise_operator_operator_kernel_orthoradial, pairwise_operator_operator_kernel_radial, Point2,
};
use piks::synthetic::{d2r_u_star_2d_disk, d2theta_u_star_2d_disk, u_star_2d_disk};

/// Tiny deterministic LCG (matches `rust/tests/grid_free.rs`'s pattern), so
/// this file needs no `rand` dependency.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn unif(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    /// A point away from the origin (and the annulus's excluded inner
    /// region) and the unit circle, so neither the r=0 singularity nor
    /// domain edge effects show up in a finite-difference stencil.
    fn point(&mut self) -> Point2 {
        let r = self.unif(0.2, 0.9);
        let theta = self.unif(0.0, std::f64::consts::TAU);
        [r * theta.cos(), r * theta.sin()]
    }
}

fn k(p: Point2, q: Point2, ell: f64) -> f64 {
    let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
    (-0.5 * (dx * dx + dy * dy) / (ell * ell)).exp()
}

fn dir_radial(p: Point2) -> Point2 {
    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    [p[0] / r, p[1] / r]
}

/// Rotate `p` about the origin by `dtheta`, preserving its radius.
fn rot(p: Point2, dtheta: f64) -> Point2 {
    let (c, s) = (dtheta.cos(), dtheta.sin());
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

/// Central 2nd difference of `f` at `point`, perturbed along `point`'s own
/// FROZEN radial direction -- the literal, direct numerical definition of
/// `d^2/dr^2` at that point (no `(1/r)d/dr` term). Reusable for either
/// argument of a two-point kernel.
fn fd2_radial(f: impl Fn(Point2) -> f64, point: Point2, h: f64) -> f64 {
    let v = dir_radial(point);
    let pp = [point[0] + h * v[0], point[1] + h * v[1]];
    let pm = [point[0] - h * v[0], point[1] - h * v[1]];
    (f(pp) - 2.0 * f(point) + f(pm)) / (h * h)
}

/// Central 2nd difference of `f` at `point`, perturbed by rotating about the
/// origin -- the literal numerical definition of `d^2/dtheta^2` (no `1/r^2`
/// term).
fn fd2_orthoradial(f: impl Fn(Point2) -> f64, point: Point2, h: f64) -> f64 {
    let pp = rot(point, h);
    let pm = rot(point, -h);
    (f(pp) - 2.0 * f(point) + f(pm)) / (h * h)
}

const H: f64 = 1e-3;
const N_SAMPLES: usize = 30;

#[test]
fn cross_kernel_radial_matches_finite_difference() {
    let mut rng = Lcg::new(1);
    for _ in 0..N_SAMPLES {
        let ell = rng.unif(0.3, 1.5);
        let p = rng.point();
        let q = rng.point();
        let fd = fd2_radial(|qq| k(p, qq, ell), q, H);
        let closed = pairwise_operator_kernel_radial(&[p], &[q], ell)[[0, 0]];
        assert!(
            (fd - closed).abs() < 1e-3 * closed.abs().max(1.0),
            "p={p:?} q={q:?} ell={ell}: fd={fd} closed={closed}"
        );
    }
}

#[test]
fn cross_kernel_orthoradial_matches_finite_difference() {
    let mut rng = Lcg::new(2);
    for _ in 0..N_SAMPLES {
        let ell = rng.unif(0.3, 1.5);
        let p = rng.point();
        let q = rng.point();
        let fd = fd2_orthoradial(|qq| k(p, qq, ell), q, H);
        let closed = pairwise_operator_kernel_orthoradial(&[p], &[q], ell)[[0, 0]];
        assert!(
            (fd - closed).abs() < 1e-3 * closed.abs().max(1.0),
            "p={p:?} q={q:?} ell={ell}: fd={fd} closed={closed}"
        );
    }
}

/// Nested nested finite difference for D_p D_q[k]: fix q, take D_p at p
/// (inner), then vary q and take D_q of that (outer) -- approximates the
/// physics/physics kernel without assuming its closed form.
#[test]
fn physics_physics_radial_matches_finite_difference() {
    let mut rng = Lcg::new(3);
    for _ in 0..N_SAMPLES {
        let ell = rng.unif(0.3, 1.5);
        let p = rng.point();
        let q = rng.point();
        let g = |qq: Point2| fd2_radial(|pp: Point2| k(pp, qq, ell), p, H);
        let fd = fd2_radial(g, q, H);
        let closed = pairwise_operator_operator_kernel_radial(&[p], &[q], ell)[[0, 0]];
        assert!(
            (fd - closed).abs() < 5e-2 * closed.abs().max(1.0),
            "p={p:?} q={q:?} ell={ell}: fd={fd} closed={closed}"
        );
    }
}

#[test]
fn physics_physics_orthoradial_matches_finite_difference() {
    let mut rng = Lcg::new(4);
    for _ in 0..N_SAMPLES {
        let ell = rng.unif(0.3, 1.5);
        let p = rng.point();
        let q = rng.point();
        let g = |qq: Point2| fd2_orthoradial(|pp: Point2| k(pp, qq, ell), p, H);
        let fd = fd2_orthoradial(g, q, H);
        let closed = pairwise_operator_operator_kernel_orthoradial(&[p], &[q], ell)[[0, 0]];
        assert!(
            (fd - closed).abs() < 5e-2 * closed.abs().max(1.0),
            "p={p:?} q={q:?} ell={ell}: fd={fd} closed={closed}"
        );
    }
}

#[test]
fn physics_physics_kernels_are_symmetric_in_p_q() {
    let mut rng = Lcg::new(5);
    for _ in 0..N_SAMPLES {
        let ell = rng.unif(0.3, 1.5);
        let p = rng.point();
        let q = rng.point();
        let r_pq = pairwise_operator_operator_kernel_radial(&[p], &[q], ell)[[0, 0]];
        let r_qp = pairwise_operator_operator_kernel_radial(&[q], &[p], ell)[[0, 0]];
        assert!((r_pq - r_qp).abs() < 1e-9 * r_pq.abs().max(1.0), "radial not symmetric: {r_pq} vs {r_qp}");
        let o_pq = pairwise_operator_operator_kernel_orthoradial(&[p], &[q], ell)[[0, 0]];
        let o_qp = pairwise_operator_operator_kernel_orthoradial(&[q], &[p], ell)[[0, 0]];
        assert!((o_pq - o_qp).abs() < 1e-9 * o_pq.abs().max(1.0), "orthoradial not symmetric: {o_pq} vs {o_qp}");
    }
}

/// The one test that would have caught the hand-derivation error (claimed
/// `4R^4/ell^4+R^2/ell^2`, actually `3R^4/ell^4+R^2/ell^2`): pins the
/// coincident-point (p=q=a) diagonal against the closed general formula, AND
/// against `Case2DDisk::physics_diag_col`'s per-pool-point values directly.
#[test]
fn diagonal_matches_derived_closed_form() {
    let ell = 0.6;
    let ell2 = ell * ell;
    for &r in &[0.15, 0.3, 0.5, 0.7, 0.95] {
        let a: Point2 = [r, 0.0]; // angle is irrelevant by rotational symmetry
        let radial_diag = pairwise_operator_operator_kernel_radial(&[a], &[a], ell)[[0, 0]];
        assert!(
            (radial_diag - 3.0 / (ell2 * ell2)).abs() < 1e-9,
            "radial diag at r={r}: got {radial_diag}, want 3/ell^4={}",
            3.0 / (ell2 * ell2)
        );
        let ortho_diag = pairwise_operator_operator_kernel_orthoradial(&[a], &[a], ell)[[0, 0]];
        let want = 3.0 * r.powi(4) / (ell2 * ell2) + r * r / ell2;
        assert!(
            (ortho_diag - want).abs() < 1e-9 * want.abs().max(1.0),
            "orthoradial diag at r={r}: got {ortho_diag}, want {want}"
        );
    }

    // Case2DDisk::physics_diag_col must reproduce the same formula pointwise
    // for every pool point.
    let case = Case2DDisk::new(ell, 1e-3, 30, DiskOperator::Orthoradial);
    let diag_col = case.physics_diag_col();
    let expected: Array1<f64> = Array1::from_iter(case.z_pool().iter().map(|&p| {
        let r2 = p[0] * p[0] + p[1] * p[1];
        3.0 * r2 * r2 / (ell2 * ell2) + r2 / ell2
    }));
    for (got, want) in diag_col.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-9 * want.abs().max(1.0), "physics_diag_col mismatch: {got} vs {want}");
    }
}

#[test]
fn target_derivatives_match_finite_difference() {
    let mut rng = Lcg::new(6);
    for _ in 0..N_SAMPLES {
        let p = rng.point();
        let fd_r = fd2_radial(u_star_2d_disk, p, H);
        let closed_r = d2r_u_star_2d_disk(p);
        assert!((fd_r - closed_r).abs() < 1e-3 * closed_r.abs().max(1.0), "p={p:?}: fd_r={fd_r} closed_r={closed_r}");

        let fd_theta = fd2_orthoradial(u_star_2d_disk, p, H);
        let closed_theta = d2theta_u_star_2d_disk(p);
        assert!(
            (fd_theta - closed_theta).abs() < 1e-3 * closed_theta.abs().max(1.0),
            "p={p:?}: fd_theta={fd_theta} closed_theta={closed_theta}"
        );
    }
}
