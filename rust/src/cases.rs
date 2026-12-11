//! The four case setups -- Rust port of `setup_1D`/`setup_1D_torus`/
//! `setup_2D`/`setup_2D_torus` in `scripts/gridsearch_convergence.py`.
//!
//! Python represents a case as a `dict` of pools + kernel closures (`cfg`);
//! here the same role is played by the `Case` trait, implemented once per
//! case, so `sweep::physics_prefix_and_forks` (the port of Python's function
//! of the same name) is written ONCE, generically over `Case`, instead of
//! once per case as `pikspy.greedy`'s `greedy_piks` itself already is
//! (unchanged between phases/cases in both languages -- "it never assumed a
//! dimension", see `greedy_piks_2D.ipynb`).

use ndarray::{Array1, Array2};

use crate::kernel::{
    pairwise_operator_kernel, pairwise_operator_kernel_orthoradial, pairwise_operator_kernel_radial,
    pairwise_operator_operator_col, pairwise_operator_operator_col_orthoradial,
    pairwise_operator_operator_col_radial, pairwise_rbf, pairwise_rbf_col, rbf_col, rbf_d12_col,
    rbf_d2_matrix, rbf_kernel_matrix, Point2,
};
use crate::synthetic::{
    d2r_u_star_2d_disk, d2theta_u_star_2d_disk, dxx_u_star_2d_torus, full_laplacian_u_star_2d_torus,
    harmonic_solution, laplacian_sin_product, laplacian_u_star_2d_disk, sin_product_solution,
    u_star_1d, u_star_1d_torus, u_star_2d_disk, u_star_2d_torus, u_star_prime_1d,
    u_star_prime_1d_torus,
};
use crate::torus::{matern_torus_d2, matern_torus_d22, matern_torus_k};
use crate::torus2d::{matern_torus2d_d2, matern_torus2d_d22, matern_torus2d_k};

const L_TORUS: f64 = 2.0;
const PHYSICS_DIAG_CONST_2D_TORUS: f64 = 16.0;
const ALPHA_2D: f64 = 0.3;

/// Everything a sweep needs for one `(case, ell, lam)` config: pools, kernel
/// evaluation (both single-column, for `greedy_piks`'s per-step scan, and
/// full-matrix, for cross/value blocks the sweep needs directly), and target
/// functions. `Point` differs per case (`f64` for the 1D cases, `Point2` for
/// the 2D ones) -- `greedy_piks` itself never needs to know it, only `Case`'s
/// own methods do.
pub trait Case {
    type Point: Copy;

    fn z_pool(&self) -> &[Self::Point]; // physics candidate pool
    fn x_pool(&self) -> &[Self::Point]; // value candidate pool (same array as z_pool in every case, as in Python)
    fn eval_grid(&self) -> &[Self::Point] {
        self.x_pool()
    }

    fn physics_diag(&self) -> f64;
    /// Per-candidate physics/physics diagonal over `z_pool()`, for the rare
    /// case whose physics kernel isn't stationary (currently only
    /// `Case2DDisk`'s `DiskOperator::Orthoradial` -- see its doc). Default
    /// broadcasts the scalar `physics_diag()`, exact (not an approximation)
    /// for every other case.
    fn physics_diag_col(&self) -> Array1<f64> {
        Array1::from_elem(self.z_pool().len(), self.physics_diag())
    }
    fn value_diag(&self) -> f64;
    fn omega(&self) -> f64;
    fn lam(&self) -> f64;

    /// physics/physics kernel column against `z_pool[idx]`, for `greedy_piks`'s
    /// Phase I per-step scan.
    fn physics_col(&self, idx: usize) -> Array1<f64>;
    /// value/value kernel column against `x_pool[idx]`, for `greedy_piks`'s
    /// Phase II per-step scan.
    fn value_col(&self, idx: usize) -> Array1<f64>;
    /// physics/value cross-Gram block, `cross_gram(eval, selected_physics)`
    /// in Python's naming -- `<phi(eval[i]), psi(selected[j])>`.
    fn cross_gram(&self, eval: &[Self::Point], selected: &[Self::Point]) -> Array2<f64>;
    /// value/value Gram block, `<phi(eval[i]), phi(selected[j])>`.
    fn value_gram(&self, eval: &[Self::Point], selected: &[Self::Point]) -> Array2<f64>;

    fn target_val(&self, pts: &[Self::Point]) -> Array1<f64>;
    /// Physics-representer-scaled target: `sqrt(omega) * D[u*](pts)`, matches
    /// `Y_phys = np.sqrt(cfg["omega"]) * cfg["target_phys"](z_sel)` at every
    /// call site in `gridsearch_convergence.py` -- folded in here so callers
    /// never have to remember the `sqrt(omega)` scaling themselves.
    fn target_phys_scaled(&self, pts: &[Self::Point]) -> Array1<f64>;
}

fn linspace(lo: f64, hi: f64, n: usize, endpoint: bool) -> Vec<f64> {
    if n == 1 {
        return vec![lo];
    }
    let denom = if endpoint { (n - 1) as f64 } else { n as f64 };
    (0..n).map(|i| lo + (hi - lo) * (i as f64) / denom).collect()
}

fn grid2(lo: f64, hi: f64, n_side: usize, endpoint: bool) -> Vec<Point2> {
    let xs = linspace(lo, hi, n_side, endpoint);
    let mut out = Vec::with_capacity(n_side * n_side);
    for &yv in &xs {
        for &xv in &xs {
            out.push([xv, yv]);
        }
    }
    out
}

/// Inner exclusion radius for `Case2DDisk`'s annulus pool: the Radial/
/// Orthoradial operators' Cartesian forms divide by `r^2` (see
/// `kernel::pairwise_operator_kernel_radial`/`_orthoradial`'s docs), so they
/// blow up as `r -> 0`. All three `DiskOperator` variants share this same
/// pool for comparability (mirrors `Case2DTorus`'s `Operator2D::Partial`/
/// `Full` sharing one pool), even though `Full` alone has no singularity.
const DISK_R_MIN: f64 = 0.1;

/// The annulus pool for `Case2DDisk`: `grid2`'s square grid filtered to
/// `r_min^2 <= x^2+y^2 <= 1`. Deterministic, no RNG -- same spacing
/// convention as the square case, just clipped to a ring instead of a full
/// disk (drops the square's corners AND a small neighbourhood of the origin).
fn disk_annulus_grid(n_side: usize, r_min: f64) -> Vec<Point2> {
    let r_min2 = r_min * r_min;
    grid2(-1.0, 1.0, n_side, true)
        .into_iter()
        .filter(|&[x, y]| {
            let r2 = x * x + y * y;
            r2 >= r_min2 && r2 <= 1.0
        })
        .collect()
}

// ============================================================
// 1D (matches setup_1D)
// ============================================================

pub struct Case1D {
    pool: Vec<f64>,
    ell: f64,
    lam: f64,
    omega: f64,
}

impl Case1D {
    pub fn new(ell: f64, lam: f64, n_pool: usize) -> Self {
        Case1D { pool: linspace(-1.0, 1.0, n_pool, true), ell, lam, omega: 1.0 }
    }
}

impl Case for Case1D {
    type Point = f64;
    fn z_pool(&self) -> &[f64] {
        &self.pool
    }
    fn x_pool(&self) -> &[f64] {
        &self.pool
    }
    fn physics_diag(&self) -> f64 {
        self.omega / (self.ell * self.ell)
    }
    fn value_diag(&self) -> f64 {
        1.0
    }
    fn omega(&self) -> f64 {
        self.omega
    }
    fn lam(&self) -> f64 {
        self.lam
    }
    fn physics_col(&self, idx: usize) -> Array1<f64> {
        rbf_d12_col(&self.pool, idx, self.ell).mapv(|v| self.omega * v)
    }
    fn value_col(&self, idx: usize) -> Array1<f64> {
        rbf_col(&self.pool, idx, self.ell)
    }
    fn cross_gram(&self, eval: &[f64], selected: &[f64]) -> Array2<f64> {
        rbf_d2_matrix(eval, selected, self.ell).mapv(|v| self.omega.sqrt() * v)
    }
    fn value_gram(&self, eval: &[f64], selected: &[f64]) -> Array2<f64> {
        rbf_kernel_matrix(eval, selected, self.ell)
    }
    fn target_val(&self, pts: &[f64]) -> Array1<f64> {
        Array1::from_iter(pts.iter().map(|&x| u_star_1d(x)))
    }
    fn target_phys_scaled(&self, pts: &[f64]) -> Array1<f64> {
        let s = self.omega.sqrt();
        Array1::from_iter(pts.iter().map(|&x| s * u_star_prime_1d(x)))
    }
}

// ============================================================
// 1D torus (matches setup_1D_torus)
// ============================================================

pub struct Case1DTorus {
    pool: Vec<f64>,
    ell: f64,
    lam: f64,
    omega: f64,
    raw_diag: f64,
}

impl Case1DTorus {
    pub fn new(ell: f64, lam: f64, n_pool: usize) -> Self {
        let raw_diag = matern_torus_d22(0.0, 0.0, ell, L_TORUS);
        let omega = 16.0 / raw_diag;
        Case1DTorus { pool: linspace(-1.0, 1.0, n_pool, false), ell, lam, omega, raw_diag }
    }
}

impl Case for Case1DTorus {
    type Point = f64;
    fn z_pool(&self) -> &[f64] {
        &self.pool
    }
    fn x_pool(&self) -> &[f64] {
        &self.pool
    }
    fn physics_diag(&self) -> f64 {
        self.omega * self.raw_diag // == 16.0 by construction, matches setup_1D_torus
    }
    fn value_diag(&self) -> f64 {
        1.0
    }
    fn omega(&self) -> f64 {
        self.omega
    }
    fn lam(&self) -> f64 {
        self.lam
    }
    fn physics_col(&self, idx: usize) -> Array1<f64> {
        let zi = self.pool[idx];
        Array1::from_iter(self.pool.iter().map(|&z| self.omega * matern_torus_d22(z, zi, self.ell, L_TORUS)))
    }
    fn value_col(&self, idx: usize) -> Array1<f64> {
        let xi = self.pool[idx];
        Array1::from_iter(self.pool.iter().map(|&x| matern_torus_k(x, xi, self.ell, L_TORUS)))
    }
    fn cross_gram(&self, eval: &[f64], selected: &[f64]) -> Array2<f64> {
        let s = self.omega.sqrt();
        Array2::from_shape_fn((eval.len(), selected.len()), |(i, j)| {
            s * matern_torus_d2(eval[i], selected[j], self.ell, L_TORUS)
        })
    }
    fn value_gram(&self, eval: &[f64], selected: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn((eval.len(), selected.len()), |(i, j)| {
            matern_torus_k(eval[i], selected[j], self.ell, L_TORUS)
        })
    }
    fn target_val(&self, pts: &[f64]) -> Array1<f64> {
        Array1::from_iter(pts.iter().map(|&x| u_star_1d_torus(x)))
    }
    fn target_phys_scaled(&self, pts: &[f64]) -> Array1<f64> {
        let s = self.omega.sqrt();
        Array1::from_iter(pts.iter().map(|&x| s * u_star_prime_1d_torus(x)))
    }
}

// ============================================================
// 2D (matches setup_2D)
// ============================================================

pub struct Case2D {
    pool: Vec<Point2>,
    ell: f64,
    lam: f64,
    omega: f64,
}

impl Case2D {
    pub fn new(ell: f64, lam: f64, n_side: usize) -> Self {
        Case2D { pool: grid2(-1.0, 1.0, n_side, true), ell, lam, omega: 1.0 }
    }
}

impl Case for Case2D {
    type Point = Point2;
    fn z_pool(&self) -> &[Point2] {
        &self.pool
    }
    fn x_pool(&self) -> &[Point2] {
        &self.pool
    }
    fn physics_diag(&self) -> f64 {
        const DIM: f64 = 2.0;
        self.omega * DIM * (DIM + 2.0) / self.ell.powi(4)
    }
    fn value_diag(&self) -> f64 {
        1.0
    }
    fn omega(&self) -> f64 {
        self.omega
    }
    fn lam(&self) -> f64 {
        self.lam
    }
    fn physics_col(&self, idx: usize) -> Array1<f64> {
        pairwise_operator_operator_col(&self.pool, idx, self.ell).mapv(|v| self.omega * v)
    }
    fn value_col(&self, idx: usize) -> Array1<f64> {
        pairwise_rbf_col(&self.pool, idx, self.ell)
    }
    fn cross_gram(&self, eval: &[Point2], selected: &[Point2]) -> Array2<f64> {
        pairwise_operator_kernel(eval, selected, self.ell).mapv(|v| self.omega.sqrt() * v)
    }
    fn value_gram(&self, eval: &[Point2], selected: &[Point2]) -> Array2<f64> {
        pairwise_rbf(eval, selected, self.ell)
    }
    fn target_val(&self, pts: &[Point2]) -> Array1<f64> {
        Array1::from_iter(pts.iter().map(|&p| sin_product_solution(p) + ALPHA_2D * harmonic_solution(p)))
    }
    fn target_phys_scaled(&self, pts: &[Point2]) -> Array1<f64> {
        let s = self.omega.sqrt();
        Array1::from_iter(pts.iter().map(|&p| s * -laplacian_sin_product(p)))
    }
}

// ============================================================
// 2D disk (Rust-only, no Python setup_* equivalent -- unit disk, isotropic
// Gaussian kernel; see synthetic::u_star_2d_disk). Three operators sharing
// one annulus pool (see DISK_R_MIN's doc): Full (D=-Delta, the original,
// stationary), Radial (D=+d^2/dr^2, stationary), Orthoradial (D=+d^2/dtheta^2,
// NOT stationary -- see physics_diag_col below). Radial/Orthoradial are the
// raw polar second partials the user asked for, not the properly-scaled
// Laplace-Beltrami pieces (which would need an extra (1/r)d/dr or 1/r^2 term
// and would sum back to Full) -- so Radial+Orthoradial != Full here, by
// design. Sign convention: Full keeps the pre-existing D=-Delta (the minus is
// baked into kernel::pairwise_operator_kernel/_operator_operator_kernel
// already); Radial/Orthoradial are D=+d^2/dr^2 / +d^2/dtheta^2 literally, no
// extra minus -- baked into kernel::pairwise_operator_kernel_radial/
// _orthoradial and synthetic::d2r_u_star_2d_disk/d2theta_u_star_2d_disk
// consistently (verified together via sympy + finite differences).
// ============================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskOperator {
    Full,
    Radial,
    Orthoradial,
}

pub struct Case2DDisk {
    pool: Vec<Point2>,
    ell: f64,
    lam: f64,
    omega: f64,
    operator: DiskOperator,
}

impl Case2DDisk {
    pub fn new(ell: f64, lam: f64, n_side: usize, operator: DiskOperator) -> Self {
        Case2DDisk { pool: disk_annulus_grid(n_side, DISK_R_MIN), ell, lam, omega: 1.0, operator }
    }
}

impl Case for Case2DDisk {
    type Point = Point2;
    fn z_pool(&self) -> &[Point2] {
        &self.pool
    }
    fn x_pool(&self) -> &[Point2] {
        &self.pool
    }
    fn physics_diag(&self) -> f64 {
        const DIM: f64 = 2.0;
        match self.operator {
            DiskOperator::Full => self.omega * DIM * (DIM + 2.0) / self.ell.powi(4),
            DiskOperator::Radial => self.omega * 3.0 / self.ell.powi(4),
            // Position-dependent (see physics_diag_col) -- no single scalar
            // is correct, so fail loudly rather than let a stale/wrong value
            // reach a call site the array-diagonal refactor missed.
            DiskOperator::Orthoradial => panic!(
                "Case2DDisk::physics_diag is position-dependent for DiskOperator::Orthoradial; use physics_diag_col"
            ),
        }
    }
    fn physics_diag_col(&self) -> Array1<f64> {
        match self.operator {
            DiskOperator::Full | DiskOperator::Radial => {
                Array1::from_elem(self.pool.len(), self.physics_diag())
            }
            // D_p D_q[k] at coincidence p=q=a, R=|a|: 3*R^4/ell^4 + R^2/ell^2
            // (sympy-derived, finite-difference cross-checked -- see
            // kernel::ortho_ortho_scalar's doc for the general, non-coincident
            // formula this specializes).
            DiskOperator::Orthoradial => {
                let ell2 = self.ell * self.ell;
                Array1::from_iter(self.pool.iter().map(|&p| {
                    let r2 = p[0] * p[0] + p[1] * p[1];
                    self.omega * (3.0 * r2 * r2 / (ell2 * ell2) + r2 / ell2)
                }))
            }
        }
    }
    fn value_diag(&self) -> f64 {
        1.0
    }
    fn omega(&self) -> f64 {
        self.omega
    }
    fn lam(&self) -> f64 {
        self.lam
    }
    fn physics_col(&self, idx: usize) -> Array1<f64> {
        let v = match self.operator {
            DiskOperator::Full => pairwise_operator_operator_col(&self.pool, idx, self.ell),
            DiskOperator::Radial => pairwise_operator_operator_col_radial(&self.pool, idx, self.ell),
            DiskOperator::Orthoradial => {
                pairwise_operator_operator_col_orthoradial(&self.pool, idx, self.ell)
            }
        };
        v.mapv(|x| self.omega * x)
    }
    fn value_col(&self, idx: usize) -> Array1<f64> {
        pairwise_rbf_col(&self.pool, idx, self.ell)
    }
    fn cross_gram(&self, eval: &[Point2], selected: &[Point2]) -> Array2<f64> {
        let m = match self.operator {
            DiskOperator::Full => pairwise_operator_kernel(eval, selected, self.ell),
            DiskOperator::Radial => pairwise_operator_kernel_radial(eval, selected, self.ell),
            DiskOperator::Orthoradial => pairwise_operator_kernel_orthoradial(eval, selected, self.ell),
        };
        m.mapv(|v| self.omega.sqrt() * v)
    }
    fn value_gram(&self, eval: &[Point2], selected: &[Point2]) -> Array2<f64> {
        pairwise_rbf(eval, selected, self.ell)
    }
    fn target_val(&self, pts: &[Point2]) -> Array1<f64> {
        Array1::from_iter(pts.iter().map(|&p| u_star_2d_disk(p)))
    }
    fn target_phys_scaled(&self, pts: &[Point2]) -> Array1<f64> {
        let s = self.omega.sqrt();
        let d: fn(Point2) -> f64 = match self.operator {
            DiskOperator::Full => |p| -laplacian_u_star_2d_disk(p),
            DiskOperator::Radial => d2r_u_star_2d_disk,
            DiskOperator::Orthoradial => d2theta_u_star_2d_disk,
        };
        Array1::from_iter(pts.iter().map(|&p| s * d(p)))
    }
}

// ============================================================
// 2D torus (matches setup_2D_torus)
// ============================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operator2D {
    Partial,
    Full,
}

pub struct Case2DTorus {
    pool: Vec<Point2>,
    ell: f64,
    lam: f64,
    omega: f64,
    operator: Operator2D,
}

impl Case2DTorus {
    pub fn new(ell: f64, lam: f64, n_side: usize, operator: Operator2D) -> Self {
        let origin = [0.0, 0.0];
        let raw_diag = match operator {
            Operator2D::Partial => matern_torus2d_d22(0, 0, origin, origin, ell, L_TORUS),
            Operator2D::Full => {
                (0..2).flat_map(|a1| (0..2).map(move |a2| (a1, a2)))
                    .map(|(a1, a2)| matern_torus2d_d22(a1, a2, origin, origin, ell, L_TORUS))
                    .sum()
            }
        };
        let omega = PHYSICS_DIAG_CONST_2D_TORUS / raw_diag;
        Case2DTorus { pool: grid2(-1.0, 1.0, n_side, false), ell, lam, omega, operator }
    }

    fn physics_raw(&self, p: Point2, q: Point2) -> f64 {
        match self.operator {
            Operator2D::Partial => matern_torus2d_d22(0, 0, p, q, self.ell, L_TORUS),
            Operator2D::Full => {
                (0..2).flat_map(|a1| (0..2).map(move |a2| (a1, a2)))
                    .map(|(a1, a2)| matern_torus2d_d22(a1, a2, p, q, self.ell, L_TORUS))
                    .sum()
            }
        }
    }

    fn cross_raw(&self, p: Point2, q: Point2) -> f64 {
        // value/physics cross: D on the SECOND point only (q), matches
        // matern_torus2d_d2_matrix's role in setup_2D_torus's cross_gram.
        match self.operator {
            Operator2D::Partial => matern_torus2d_d2(0, p, q, self.ell, L_TORUS),
            Operator2D::Full => matern_torus2d_d2(0, p, q, self.ell, L_TORUS) + matern_torus2d_d2(1, p, q, self.ell, L_TORUS),
        }
    }
}

impl Case for Case2DTorus {
    type Point = Point2;
    fn z_pool(&self) -> &[Point2] {
        &self.pool
    }
    fn x_pool(&self) -> &[Point2] {
        &self.pool
    }
    fn physics_diag(&self) -> f64 {
        PHYSICS_DIAG_CONST_2D_TORUS
    }
    fn value_diag(&self) -> f64 {
        1.0
    }
    fn omega(&self) -> f64 {
        self.omega
    }
    fn lam(&self) -> f64 {
        self.lam
    }
    fn physics_col(&self, idx: usize) -> Array1<f64> {
        let qi = self.pool[idx];
        Array1::from_iter(self.pool.iter().map(|&p| self.omega * self.physics_raw(p, qi)))
    }
    fn value_col(&self, idx: usize) -> Array1<f64> {
        let qi = self.pool[idx];
        Array1::from_iter(self.pool.iter().map(|&p| matern_torus2d_k(p, qi, self.ell, L_TORUS)))
    }
    fn cross_gram(&self, eval: &[Point2], selected: &[Point2]) -> Array2<f64> {
        let s = self.omega.sqrt();
        Array2::from_shape_fn((eval.len(), selected.len()), |(i, j)| s * self.cross_raw(eval[i], selected[j]))
    }
    fn value_gram(&self, eval: &[Point2], selected: &[Point2]) -> Array2<f64> {
        Array2::from_shape_fn((eval.len(), selected.len()), |(i, j)| {
            matern_torus2d_k(eval[i], selected[j], self.ell, L_TORUS)
        })
    }
    fn target_val(&self, pts: &[Point2]) -> Array1<f64> {
        Array1::from_iter(pts.iter().map(|&p| u_star_2d_torus(p)))
    }
    fn target_phys_scaled(&self, pts: &[Point2]) -> Array1<f64> {
        let s = self.omega.sqrt();
        let target_phys = match self.operator {
            Operator2D::Partial => dxx_u_star_2d_torus,
            Operator2D::Full => full_laplacian_u_star_2d_torus,
        };
        Array1::from_iter(pts.iter().map(|&p| s * target_phys(p)))
    }
}
