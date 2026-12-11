//! Kernel functions -- Rust port of `src/pikspy/kernel.py` and the kernel-building
//! blocks of `src/pikspy/twod.py`, scoped to what `scripts/gridsearch_convergence.py`
//! uses: the 1D flat RBF kernel and its derivatives, the 2D flat (isotropic
//! Gaussian) kernel and its Laplacian derivatives, and their `Kernel1D`/
//! `Kernel2D` wrappers below.
//!
//! The two torus (Matern-nu) kernel families -- `matern_torus_*` and
//! `matern_torus2d_*` in the Python source -- are NOT yet ported here: the
//! Python versions derive their closed-form derivatives symbolically via
//! sympy (including a coincident-point limit for the 2D case), and porting
//! them by hand without that symbolic derivation to check against risks a
//! silent, hard-to-catch sign or coefficient error in a physics-informed
//! kernel. They will be added once that derivation can be run and verified
//! (see `torus.rs`, currently a stub).

use ndarray::{Array1, Array2};

// ============================================================
// 1D flat RBF kernel, D = d/dx (matches pikspy.kernel.rbf_*)
// ============================================================

/// k(x,y) = exp(-(x-y)^2 / (2*ell^2)).
#[inline]
fn rbf_scalar(x: f64, y: f64, ell: f64) -> f64 {
    let diff = x - y;
    (-0.5 * diff * diff / (ell * ell)).exp()
}

/// Vectorised RBF Gram matrix, matches `rbf_kernel_matrix`.
pub fn rbf_kernel_matrix(x: &[f64], y: &[f64], ell: f64) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| rbf_scalar(x[i], y[j], ell))
}

/// d/dz k(x,z) = (x-z)/ell^2 * k(x,z), matches `rbf_d2_matrix`
/// (X: value locations, Z: physics/derivative locations).
pub fn rbf_d2_matrix(x: &[f64], z: &[f64], ell: f64) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), z.len()), |(i, j)| {
        let diff = x[i] - z[j];
        (diff / (ell * ell)) * rbf_scalar(x[i], z[j], ell)
    })
}

/// d^2/(dz1 dz2) k(z1,z2) = (1/ell^2 - (z1-z2)^2/ell^4) * k(z1,z2), matches
/// `rbf_d12_matrix` (physics/physics block, D on both sides).
pub fn rbf_d12_matrix(z1: &[f64], z2: &[f64], ell: f64) -> Array2<f64> {
    Array2::from_shape_fn((z1.len(), z2.len()), |(i, j)| {
        let diff = z1[i] - z2[j];
        let sq = diff * diff;
        (1.0 / (ell * ell) - sq / (ell.powi(4))) * rbf_scalar(z1[i], z2[j], ell)
    })
}

/// Single-column version of `rbf_kernel_matrix`: k(a, pool[idx]) for every a
/// in `pool` -- the O(n) per-step evaluation `greedy_piks` needs (matches
/// `make_pool_kernel`'s `kernel_col_fn` for a value pool).
pub fn rbf_col(pool: &[f64], idx: usize, ell: f64) -> Array1<f64> {
    let xi = pool[idx];
    Array1::from_iter(pool.iter().map(|&x| rbf_scalar(x, xi, ell)))
}

/// Column version of `rbf_d12_matrix`: physics/physics kernel column against
/// `pool[idx]` -- the per-step evaluation `greedy_piks` needs during Phase I.
pub fn rbf_d12_col(pool: &[f64], idx: usize, ell: f64) -> Array1<f64> {
    let zi = pool[idx];
    Array1::from_iter(pool.iter().map(|&z| {
        let diff = z - zi;
        (1.0 / (ell * ell) - diff * diff / (ell.powi(4))) * rbf_scalar(z, zi, ell)
    }))
}

// ============================================================
// 2D flat isotropic Gaussian kernel, D = -Laplacian (matches pikspy.twod.pairwise_*)
// ============================================================

pub type Point2 = [f64; 2];

#[inline]
fn sq_dist2(p: Point2, q: Point2) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    dx * dx + dy * dy
}

#[inline]
fn rbf2_scalar(p: Point2, q: Point2, ell: f64) -> f64 {
    (-0.5 * sq_dist2(p, q) / (ell * ell)).exp()
}

/// Vectorised 2D isotropic-Gaussian Gram matrix, matches `pairwise_rbf`.
pub fn pairwise_rbf(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| rbf2_scalar(x[i], y[j], ell))
}

/// Value/physics cross kernel, D = -Laplacian applied to the second argument,
/// matches `pairwise_operator_kernel` (dim=2 fixed, the only case gridsearch uses).
pub fn pairwise_operator_kernel(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    const DIM: f64 = 2.0;
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
        let r2 = sq_dist2(x[i], y[j]);
        ((DIM / (ell * ell)) - (r2 / (ell.powi(4)))) * rbf2_scalar(x[i], y[j], ell)
    })
}

/// Physics/physics kernel, D = -Laplacian on both sides, matches
/// `pairwise_operator_operator_kernel` (dim=2 fixed).
pub fn pairwise_operator_operator_kernel(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    const DIM: f64 = 2.0;
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
        let r2 = sq_dist2(x[i], y[j]);
        ((r2 * r2) / ell.powi(8) - (2.0 * (DIM + 2.0) * r2) / ell.powi(6)
            + (DIM * (DIM + 2.0)) / ell.powi(4))
            * rbf2_scalar(x[i], y[j], ell)
    })
}

/// Column version of `pairwise_rbf`.
pub fn pairwise_rbf_col(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64> {
    let pi = pool[idx];
    Array1::from_iter(pool.iter().map(|&p| rbf2_scalar(p, pi, ell)))
}

/// Column version of `pairwise_operator_operator_kernel`.
pub fn pairwise_operator_operator_col(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64> {
    const DIM: f64 = 2.0;
    let pi = pool[idx];
    Array1::from_iter(pool.iter().map(|&p| {
        let r2 = sq_dist2(p, pi);
        ((r2 * r2) / ell.powi(8) - (2.0 * (DIM + 2.0) * r2) / ell.powi(6)
            + (DIM * (DIM + 2.0)) / ell.powi(4))
            * rbf2_scalar(p, pi, ell)
    }))
}

// ============================================================
// 2D disk polar operators, D = d^2/dr^2 ("radial") and D = d^2/dtheta^2
// ("orthoradial") on the same flat isotropic Gaussian -- literal, raw polar
// second partials (no (1/r)d/dr or 1/r^2 normalisation), anchored at the
// ORIGIN (not translation invariant: unlike the functions above, these
// depend on p and q's absolute position, not just p-q). Closed forms derived
// via chain rule + sympy, cross-checked against finite differences in
// rust/tests/disk_operators.rs -- see cases::Case2DDisk's module doc for the
// polar-coordinate singularity at r=0 this implies for the candidate pool.
// ============================================================

/// Value/physics cross kernel, D=d^2/dr^2 applied to q ONLY (q's own radial
/// direction). Matches `pairwise_operator_kernel`'s role for the Full case.
pub fn pairwise_operator_kernel_radial(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    let ell2 = ell * ell;
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
        let (p, q) = (x[i], y[j]);
        let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
        let rq2 = q[0] * q[0] + q[1] * q[1];
        let num = q[0] * q[0] * (dx * dx - ell2) + 2.0 * q[0] * q[1] * dx * dy
            + q[1] * q[1] * (dy * dy - ell2);
        (num / (rq2 * ell2 * ell2)) * rbf2_scalar(p, q, ell)
    })
}

/// Value/physics cross kernel, D=d^2/dtheta^2 applied to q ONLY.
pub fn pairwise_operator_kernel_orthoradial(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    let ell2 = ell * ell;
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| {
        let (p, q) = (x[i], y[j]);
        let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
        let quad = q[0] * q[0] * (dy * dy - ell2) - 2.0 * q[0] * q[1] * dx * dy
            + q[1] * q[1] * (dx * dx - ell2);
        let lin = q[0] * dx + q[1] * dy;
        (quad / (ell2 * ell2) - lin / ell2) * rbf2_scalar(p, q, ell)
    })
}

/// D=d^2/dr^2 applied to BOTH p (its own radial direction) and q (its own).
/// A degree-4 polynomial in `dot=p.q` with coefficients in `rp2=|p|^2,
/// rq2=|q|^2, ell^2` -- messy but closed form, no runtime derivative. At
/// coincidence (p=q, rp2=rq2=dot=R^2) reduces to the constant 3/ell^4.
fn radial_radial_scalar(p: Point2, q: Point2, ell: f64) -> f64 {
    let ell2 = ell * ell;
    let rp2 = p[0] * p[0] + p[1] * p[1];
    let rq2 = q[0] * q[0] + q[1] * q[1];
    let dot = p[0] * q[0] + p[1] * q[1];
    let a3 = 2.0 * (2.0 * ell2 - rp2 - rq2);
    let a2 = 2.0 * ell2 * ell2 - 5.0 * ell2 * (rp2 + rq2) + rp2 * rp2 + 4.0 * rp2 * rq2 + rq2 * rq2;
    let a1 = -2.0 * rp2 * rq2 * (rp2 + rq2 - 4.0 * ell2);
    let a0 = rp2 * rq2 * (ell2 - rp2) * (ell2 - rq2);
    let num = (((dot + a3) * dot + a2) * dot + a1) * dot + a0;
    (num / ell.powi(8) / (rp2 * rq2)) * rbf2_scalar(p, q, ell)
}

/// D=d^2/dtheta^2 applied to BOTH p and q. Same shape as
/// `radial_radial_scalar` but with no `1/(rp2*rq2)` prefactor -- the
/// rotation generator carries no 1/r normalisation. At coincidence reduces
/// to `3*R^4/ell^4 + R^2/ell^2` (R=|p|=|q|) -- position-DEPENDENT, unlike
/// every other diagonal in this crate (see cases::Case2DDisk::physics_diag_col).
fn ortho_ortho_scalar(p: Point2, q: Point2, ell: f64) -> f64 {
    let ell2 = ell * ell;
    let rp2 = p[0] * p[0] + p[1] * p[1];
    let rq2 = q[0] * q[0] + q[1] * q[1];
    let dot = p[0] * q[0] + p[1] * q[1];
    let b3 = 6.0 * ell2;
    let b2 = 7.0 * ell2 * ell2 - 2.0 * rp2 * rq2;
    let b1 = ell2 * (ell2 * ell2 - 6.0 * rp2 * rq2);
    let b0 = -4.0 * ell2 * ell2 * rp2 * rq2 + rp2 * rp2 * rq2 * rq2;
    let num = (((dot + b3) * dot + b2) * dot + b1) * dot + b0;
    (num / ell.powi(8)) * rbf2_scalar(p, q, ell)
}

/// Physics/physics kernel, D=d^2/dr^2 on both sides, general (p, q).
pub fn pairwise_operator_operator_kernel_radial(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| radial_radial_scalar(x[i], y[j], ell))
}

/// Physics/physics kernel, D=d^2/dtheta^2 on both sides, general (p, q).
pub fn pairwise_operator_operator_kernel_orthoradial(x: &[Point2], y: &[Point2], ell: f64) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| ortho_ortho_scalar(x[i], y[j], ell))
}

/// Column version of `pairwise_operator_operator_kernel_radial`.
pub fn pairwise_operator_operator_col_radial(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64> {
    let qi = pool[idx];
    Array1::from_iter(pool.iter().map(|&p| radial_radial_scalar(p, qi, ell)))
}

/// Column version of `pairwise_operator_operator_kernel_orthoradial`.
pub fn pairwise_operator_operator_col_orthoradial(pool: &[Point2], idx: usize, ell: f64) -> Array1<f64> {
    let qi = pool[idx];
    Array1::from_iter(pool.iter().map(|&p| ortho_ortho_scalar(p, qi, ell)))
}
