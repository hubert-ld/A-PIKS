//! Tests for the `2D_disk` case (piks::cases::Case2DDisk): no Python reference
//! fixture exists for it (Rust-only case, see cases.rs's module doc), so
//! verification is self-contained -- a finite-difference check of the test
//! function's closed-form Laplacian, a pool-membership check for the
//! disk-filtered grid, and a smoke end-to-end sweep.

use piks::cases::{Case, Case2DDisk, DiskOperator};
use piks::cli::{sizes_for, Size};
use piks::kernel::Point2;
use piks::sweep::ForkBudget;
use piks::synthetic::{laplacian_u_star_2d_disk, u_star_2d_disk};

const R_MIN: f64 = 0.1; // must match cases::DISK_R_MIN (private -- kept in sync by hand + this file's own assertions)

#[test]
fn laplacian_matches_finite_difference() {
    let h = 1e-3;
    let pts: [Point2; 5] = [[0.3, 0.4], [-0.5, 0.2], [0.1, -0.6], [-0.4, -0.4], [0.0, 0.7]];
    for p in pts {
        let [x, y] = p;
        let uxx = (u_star_2d_disk([x + h, y]) - 2.0 * u_star_2d_disk([x, y]) + u_star_2d_disk([x - h, y])) / (h * h);
        let uyy = (u_star_2d_disk([x, y + h]) - 2.0 * u_star_2d_disk([x, y]) + u_star_2d_disk([x, y - h])) / (h * h);
        let fd_laplacian = uxx + uyy;
        let closed_form = laplacian_u_star_2d_disk(p);
        assert!(
            (fd_laplacian - closed_form).abs() < 1e-6,
            "at {p:?}: finite-diff Laplacian {fd_laplacian} != closed form {closed_form}"
        );
    }
}

#[test]
fn u_star_vanishes_on_boundary() {
    // u = xy(1-r^2) is exactly 0 wherever r=1, regardless of angle.
    for i in 0..8 {
        let theta = std::f64::consts::TAU * (i as f64) / 8.0;
        let p: Point2 = [theta.cos(), theta.sin()];
        assert!(u_star_2d_disk(p).abs() < 1e-12, "u_star_2d_disk({p:?}) = {}", u_star_2d_disk(p));
    }
}

#[test]
fn pool_stays_inside_annulus_and_drops_corners_and_origin() {
    let case = Case2DDisk::new(0.5, 1e-3, 12, DiskOperator::Full);
    for &[x, y] in case.z_pool() {
        let r2 = x * x + y * y;
        assert!(r2 <= 1.0 + 1e-9, "point ({x},{y}) outside unit disk");
        assert!(r2 >= R_MIN * R_MIN - 1e-9, "point ({x},{y}) inside the excluded r<{R_MIN} region");
    }
    assert!(
        !case.z_pool().iter().any(|&[x, y]| (x - 1.0).abs() < 1e-9 && (y - 1.0).abs() < 1e-9),
        "square corner (1,1) should have been filtered out of the disk pool"
    );
    // Sanity: filtering should retain roughly pi/4 of the square grid (minus
    // a small central bite for the annulus), not (accidentally) all of it or
    // almost none of it.
    let n_side = 12;
    let square_count = n_side * n_side;
    let frac = case.z_pool().len() as f64 / square_count as f64;
    assert!(frac > 0.5 && frac < 0.95, "disk pool retained {frac} of the square grid, expected ~pi/4");
}

// Disk filtering drops ~1-pi/4 of the square grid (plus a small central
// bite for the annulus), so a pool sized to match Case2D's n_side at the
// same preset can end up SMALLER than the preset's own selection budget --
// greedy_piks then indexes past the end of the pool. This pins the fix:
// every size preset's filtered pool must stay strictly larger than what it
// asks the sweep to select. Pool doesn't depend on the operator, so one
// (Full) suffices.
#[test]
fn every_size_preset_pool_exceeds_its_own_budget() {
    for size in [Size::Small, Size::Medium, Size::Big, Size::Extra] {
        let sizes = sizes_for("2D_disk", size);
        let case = Case2DDisk::new(0.5, 1e-3, sizes.n, DiskOperator::Full);
        let pool_len = case.z_pool().len();
        let budget = sizes.t_physics_max.max(sizes.t_fork_total);
        assert!(
            pool_len > budget,
            "{size:?}: disk pool ({pool_len} pts, n_side={}) must exceed the selection budget ({budget})",
            sizes.n
        );
    }
}

#[test]
fn smoke_end_to_end_sweep_is_finite_and_converges() {
    for operator in [DiskOperator::Full, DiskOperator::Radial, DiskOperator::Orthoradial] {
        let case = Case2DDisk::new(0.5, 1e-3, 12, operator);
        let result = piks::sweep::physics_prefix_and_forks(&case, 8, ForkBudget::Total(15), 5, 3, 1);
        let pp = &result.physics_prefix;
        assert!(!pp.sigma_d.is_empty());
        for &v in &pp.sigma_d {
            assert!(v.is_finite() && v >= 0.0, "{operator:?}: sigma_D must stay finite and non-negative, got {v}");
        }
        for &v in &pp.sigma_v {
            assert!(v.is_finite() && v >= 0.0, "{operator:?}: sigma_V must stay finite and non-negative, got {v}");
        }
        for &v in &pp.error {
            assert!(v.is_finite(), "{operator:?}: error must stay finite, got {v}");
        }
        // sigma_D is the sup posterior variance over the pool as more physics
        // points get selected -- it must not increase, for any valid kernel.
        for w in pp.sigma_d.windows(2) {
            assert!(w[1] <= w[0] + 1e-9, "{operator:?}: sigma_D increased: {} -> {}", w[0], w[1]);
        }
        assert!(!result.forks.is_empty());
    }
}
