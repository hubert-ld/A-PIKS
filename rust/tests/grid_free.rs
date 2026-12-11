//! Correctness tests for the grid-free (Newton) 2D greedy PIKS
//! (`piks::greedy_free` / `piks::sweep_free`).
//!
//! The analytic kernel point-derivatives are the delicate part, so they are
//! pinned two ways: (1) the kernel *values* must match `Case2D`'s own Gram
//! functions exactly, and (2) the acquisition's gradient/Hessian must match
//! central finite differences. Plus the bordered-update wiring is checked
//! (`G (K+lambda I) = I`) and the full sweep is smoke-tested for finite, sane,
//! monotone output.

use ndarray::Array2;

use piks::greedy_free::{kernel_val, GreedyFree2D, Rep};
use piks::kernel::{pairwise_operator_kernel, pairwise_operator_operator_kernel, pairwise_rbf, Point2};
use piks::sweep::ForkBudget;
use piks::sweep_free::{physics_prefix_and_forks_2d_free, NewtonOpts};

/// Tiny deterministic LCG, so the tests need no `rand` dependency.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    /// Uniform in [lo, hi).
    fn unif(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

#[test]
fn profiles_match_case2d_grams() {
    let ell = 0.7;
    let ell2 = ell * ell;
    let mut rng = Lcg::new(1);
    for _ in 0..200 {
        let a: Point2 = [rng.unif(-1.0, 1.0), rng.unif(-1.0, 1.0)];
        let b: Point2 = [rng.unif(-1.0, 1.0), rng.unif(-1.0, 1.0)];
        let vv = kernel_val(Rep::Value, Rep::Value, ell2, 1.0, a, b);
        let pp = kernel_val(Rep::Physics, Rep::Physics, ell2, 1.0, a, b);
        let vp = kernel_val(Rep::Value, Rep::Physics, ell2, 1.0, a, b);

        let vv_ref = pairwise_rbf(&[a], &[b], ell)[[0, 0]];
        let pp_ref = pairwise_operator_operator_kernel(&[a], &[b], ell)[[0, 0]];
        // value at a, D=-Delta on the physics point b: matches pairwise_operator_kernel(value, physics).
        let vp_ref = pairwise_operator_kernel(&[a], &[b], ell)[[0, 0]];

        assert!((vv - vv_ref).abs() < 1e-12, "value/value {vv} vs {vv_ref}");
        assert!((pp - pp_ref).abs() < 1e-10, "physics/physics {pp} vs {pp_ref}");
        assert!((vp - vp_ref).abs() < 1e-11, "cross {vp} vs {vp_ref}");
    }
}

/// Build a controlled acquisition state: `t` random anchors of mixed kind and a
/// random *symmetric* matrix in place of G (the gradient/Hessian identities
/// hold for any symmetric G, not only a genuine inverse).
fn random_engine(rng: &mut Lcg, t: usize, ell: f64) -> (GreedyFree2D, Vec<Rep>) {
    let anchors: Vec<Point2> = (0..t).map(|_| [rng.unif(-0.8, 0.8), rng.unif(-0.8, 0.8)]).collect();
    let types: Vec<Rep> = (0..t).map(|_| if rng.next_f64() < 0.5 { Rep::Value } else { Rep::Physics }).collect();
    // symmetric G = B + B^T
    let mut b = Array2::<f64>::zeros((t, t));
    for i in 0..t {
        for j in 0..t {
            b[[i, j]] = rng.unif(-1.0, 1.0);
        }
    }
    let g = &b + &b.t();
    (GreedyFree2D::from_state(ell, 1e-3, 1.0, anchors, types.clone(), g), types)
}

#[test]
fn gradient_matches_finite_differences() {
    let ell = 0.6;
    let mut rng = Lcg::new(7);
    for _ in 0..60 {
        let (eng, _types) = random_engine(&mut rng, 5, ell);
        for &probe in &[Rep::Value, Rep::Physics] {
            let kappa = 1.0;
            let a: Point2 = [rng.unif(-0.7, 0.7), rng.unif(-0.7, 0.7)];
            let (_v, grad, _h) = eng.acquisition(probe, kappa, a);
            let h = 1e-6;
            for k in 0..2 {
                let mut ap = a;
                ap[k] += h;
                let mut am = a;
                am[k] -= h;
                let fd = (eng.acquisition_val(probe, kappa, ap) - eng.acquisition_val(probe, kappa, am)) / (2.0 * h);
                assert!((grad[k] - fd).abs() < 1e-4 + 1e-4 * grad[k].abs(), "grad[{k}]={} fd={}", grad[k], fd);
            }
        }
    }
}

#[test]
fn hessian_matches_finite_differences() {
    let ell = 0.6;
    let mut rng = Lcg::new(11);
    for _ in 0..60 {
        let (eng, _types) = random_engine(&mut rng, 5, ell);
        for &probe in &[Rep::Value, Rep::Physics] {
            let kappa = 1.0;
            let a: Point2 = [rng.unif(-0.7, 0.7), rng.unif(-0.7, 0.7)];
            let (_v, _g, hess) = eng.acquisition(probe, kappa, a);
            // FD the (already value-FD-validated) analytic gradient.
            let h = 1e-6;
            for k in 0..2 {
                let mut ap = a;
                ap[k] += h;
                let mut am = a;
                am[k] -= h;
                let gp = eng.acquisition(probe, kappa, ap).1;
                let gm = eng.acquisition(probe, kappa, am).1;
                for row in 0..2 {
                    let fd = (gp[row] - gm[row]) / (2.0 * h);
                    assert!(
                        (hess[row][k] - fd).abs() < 1e-3 + 1e-3 * hess[row][k].abs(),
                        "hess[{row}][{k}]={} fd={}",
                        hess[row][k],
                        fd
                    );
                }
            }
        }
    }
}

/// The bordered inverse update must maintain a true regularised inverse: after
/// a pure value-phase run, G (K + lambda I) = I where K is the value Gram over
/// the selected points.
#[test]
fn bordered_update_maintains_inverse() {
    let ell = 0.5;
    let lam = 1e-2;
    let mut eng = GreedyFree2D::new(ell, lam, 1.0, -1.0, 1.0, 6, 40, 42);
    let value_diag = 1.0;
    for step in 0..8 {
        eng.select_next(Rep::Value, value_diag, step as u64);
    }
    let anchors = eng.anchors().to_vec();
    let t = anchors.len();
    // A = K + lambda I, K[i][j] = value kernel between anchors.
    let mut a = Array2::<f64>::zeros((t, t));
    for i in 0..t {
        for j in 0..t {
            a[[i, j]] = kernel_val(Rep::Value, Rep::Value, ell * ell, 1.0, anchors[i], anchors[j]);
        }
        a[[i, i]] += lam;
    }
    let prod = eng.gram_inverse().dot(&a);
    for i in 0..t {
        for j in 0..t {
            let expect = if i == j { 1.0 } else { 0.0 };
            assert!((prod[[i, j]] - expect).abs() < 1e-7, "G A [{i}][{j}] = {} != {expect}", prod[[i, j]]);
        }
    }
}

#[test]
fn smoke_sweep_runs_and_is_sane() {
    let opts = NewtonOpts { restarts: 6, newton_iters: 40, seed: 123 };
    let result = physics_prefix_and_forks_2d_free(
        0.5,               // ell
        1e-3,              // lam
        15,                // n_side_eval
        8,                 // t_physics_max
        ForkBudget::Total(15),
        6,                 // n_ckpt
        3,                 // n_forks
        opts,
    );

    let pp = &result.physics_prefix;
    assert!(!pp.steps.is_empty());
    let all_finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    assert!(all_finite(&pp.sigma_d) && all_finite(&pp.sigma_v) && all_finite(&pp.error));
    assert!(pp.sigma_d.iter().all(|&x| x > 0.0) && pp.sigma_v.iter().all(|&x| x > 0.0));
    // Physics selection uncertainty must decrease overall.
    assert!(pp.sigma_d.last().unwrap() < pp.sigma_d.first().unwrap(), "sigma_D did not decrease");

    assert!(!result.forks.is_empty());
    for fork in &result.forks {
        assert!(all_finite(&fork.sigma_v) && all_finite(&fork.error));
        assert!(fork.sigma_v.iter().all(|&x| x > 0.0));
        // A value phase can only reduce value uncertainty from its anchor.
        assert!(
            *fork.sigma_v.last().unwrap() <= *fork.sigma_v.first().unwrap() + 1e-9,
            "fork m={} sigma_V rose",
            fork.m
        );
    }
    // m=0 (plain KRR) fork must be present.
    assert!(result.forks.iter().any(|f| f.m == 0));
}

/// Sanity that the value-phase joint fit actually drives the error down for at
/// least the plain-KRR fork (m=0): a coarse but end-to-end check that the
/// prediction wiring (coefficients, cross/value grams on the eval grid) is right.
#[test]
fn value_phase_reduces_error_m0() {
    let opts = NewtonOpts { restarts: 8, newton_iters: 50, seed: 5 };
    let result =
        physics_prefix_and_forks_2d_free(0.5, 1e-3, 20, 6, ForkBudget::Total(30), 6, 3, opts);
    let m0 = result.forks.iter().find(|f| f.m == 0).expect("m=0 fork");
    assert!(
        m0.error.last().unwrap() < m0.error.first().unwrap(),
        "m=0 value phase did not reduce error: {:?}",
        m0.error
    );
}
