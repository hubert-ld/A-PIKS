//! Numerical cross-check of rust/src/torus2d.rs against the actual Python
//! pikspy.kernel Matern-2D-torus functions at nu=3.5, ell=0.9, L=2.0. See
//! torus2d.rs's doc for provenance -- this is the source of truth.

const ELL: f64 = 0.9;
const L: f64 = 2.0;
const TOL: f64 = 1e-8;

// (px, py, qx, qy, k, d2x[axis=0], d22xx[0,0], d22xy[0,1])
const FIXTURE_2D: [(f64, f64, f64, f64, f64, f64, f64, f64); 25] = [
    (-0.8, 0.2, -0.8, 0.2, 1.0, -17.058575508055682, 1623.3363837308073, 484.9916639400619),
    (-0.8, 0.2, -0.1, 0.4, 0.11804751213970806, 1.4806192214987777, 22.63126330549852, -5.472697083085382),
    (-0.8, 0.2, 0.0, 0.0, 0.09579095248044567, 1.0367576297664178, 20.128599618408057, -4.050186365449929),
    (-0.8, 0.2, -0.55, 0.1, 0.5939602829364591, 1.6851275100974523, -471.08556549807616, -39.20682741564466),
    (-0.8, 0.2, 0.2, 0.3, 0.09155031593934457, 0.8329271223476064, 18.108313298861695, -7.304832775215214),
    (0.1, -0.3, -0.8, 0.2, 0.041803433905337445, 0.35301950152228156, 5.9431929480683445, 3.5374348263073996),
    (0.1, -0.3, -0.1, 0.4, 0.11804751213970806, -0.47145220848145003, -8.269241540041609, -5.472697083085381),
    (0.1, -0.3, 0.0, 0.0, 0.5057100244331539, -5.180326064795774, 189.76662479813783, -59.75937188571824),
    (0.1, -0.3, -0.55, 0.1, 0.08384549339601345, 0.9688230966012716, 5.749168523699088, 10.166241518571669),
    (0.1, -0.3, 0.2, 0.3, 0.17954660257701865, -1.5293602838744635, 51.80116232285492, -28.8766351067321),
    (0.0, 0.0, -0.8, 0.2, 0.09579095248044567, 1.0367576297664178, 20.128599618408057, -4.050186365449929),
    (0.0, 0.0, -0.1, 0.4, 0.3565252053370611, -3.411973922410825, 123.08347894442579, -61.6216805944862),
    (0.0, 0.0, 0.0, 0.0, 1.0, -17.058575508055682, 1623.3363837308073, 484.9916639400619),
    (0.0, 0.0, -0.55, 0.1, 0.21079676037996134, 3.126141003829162, 7.5799303523821395, -36.33440652293887),
    (0.0, 0.0, 0.2, 0.3, 0.42149735679570993, -1.3673067042132485, -136.54278722913776, 17.483645638338125),
    (0.55, 0.55, -0.8, 0.2, 0.0957909524804456, 1.148993815200852, 8.410817620917332, 8.93469104977999),
    (0.55, 0.55, -0.1, 0.4, 0.14579527638548798, 1.988132240179594, 25.47988437539095, -14.644467258828815),
    (0.55, 0.55, 0.0, 0.0, 0.07210171732607218, 0.7290933786707138, -8.709669411001983, 12.239880613916409),
    (0.55, 0.55, -0.55, 0.1, 0.04759824608120064, 0.4098232598105214, 7.161287449448897, 3.5833297952520797),
    (0.55, 0.55, 0.2, 0.3, 0.31715097972953066, 2.50592227796437, -184.10682079683804, 27.082625046350724),
    (0.999, -0.999, -0.8, 0.2, 0.09546313425632406, -0.3778220311404576, -5.422792102006001, -3.963744021751322),
    (0.999, -0.999, -0.1, 0.4, 0.0324531031599577, 0.26409776110371197, 4.1483328462811215, 2.930975462637186),
    (0.999, -0.999, 0.0, 0.0, 0.01843679202406914, 0.1351723400030008, 1.9845636477181472, 1.1062313078456503),
    (0.999, -0.999, -0.55, 0.1, 0.047436375856996726, 0.3040198017432822, -12.37619131757979, 3.5761571540941133),
    (0.999, -0.999, 0.2, 0.3, 0.02920361032822829, 0.2523955840353034, 2.8971948983436557, 2.8857644260851134),
];

#[test]
fn matern_torus_2d_matches_python() {
    for &(px, py, qx, qy, k_exp, d2x_exp, d22xx_exp, d22xy_exp) in FIXTURE_2D.iter() {
        let p = [px, py];
        let q = [qx, qy];
        let k = piks::torus2d::matern_torus2d_k(p, q, ELL, L);
        let d2x = piks::torus2d::matern_torus2d_d2(0, p, q, ELL, L);
        let d22xx = piks::torus2d::matern_torus2d_d22(0, 0, p, q, ELL, L);
        let d22xy = piks::torus2d::matern_torus2d_d22(0, 1, p, q, ELL, L);
        assert!((k - k_exp).abs() < TOL, "k mismatch at p=({px},{py}) q=({qx},{qy}): got {k} want {k_exp}");
        assert!((d2x - d2x_exp).abs() < TOL * d2x_exp.abs().max(1.0), "d2x mismatch at p=({px},{py}) q=({qx},{qy}): got {d2x} want {d2x_exp}");
        assert!((d22xx - d22xx_exp).abs() < TOL * d22xx_exp.abs().max(1.0), "d22xx mismatch at p=({px},{py}) q=({qx},{qy}): got {d22xx} want {d22xx_exp}");
        assert!((d22xy - d22xy_exp).abs() < TOL * d22xy_exp.abs().max(1.0), "d22xy mismatch at p=({px},{py}) q=({qx},{qy}): got {d22xy} want {d22xy_exp}");
    }
}

#[test]
fn matern_torus_2d_axis_and_swap_symmetry() {
    // axis=1 / (1,1) / (1,0) go through coordinate swaps not directly covered
    // by FIXTURE_2D (generated only for axis=0/(0,0)/(0,1)); sanity-check them
    // against the invariances the Python source documents instead: k invariant
    // under swapping (x,y)<->(y,x) in both points, and d22 invariant under
    // swapping which point is p vs q (K_yx'(p,q) = K_xy'(q,p)).
    let p = [0.1_f64, -0.3_f64];
    let q = [-0.55_f64, 0.2_f64];
    let p_swapped = [p[1], p[0]];
    let q_swapped = [q[1], q[0]];
    let d2_axis1 = piks::torus2d::matern_torus2d_d2(1, p, q, ELL, L);
    let d2_axis0_swapped = piks::torus2d::matern_torus2d_d2(0, p_swapped, q_swapped, ELL, L);
    assert!((d2_axis1 - d2_axis0_swapped).abs() < TOL, "axis=1 should equal axis=0 with coords swapped");
    let d22_11 = piks::torus2d::matern_torus2d_d22(1, 1, p, q, ELL, L);
    let d22_00_swapped = piks::torus2d::matern_torus2d_d22(0, 0, p_swapped, q_swapped, ELL, L);
    assert!((d22_11 - d22_00_swapped).abs() < TOL, "(1,1) should equal (0,0) with coords swapped");
    let d22_10 = piks::torus2d::matern_torus2d_d22(1, 0, p, q, ELL, L);
    let d22_01_pq_swapped = piks::torus2d::matern_torus2d_d22(0, 1, q, p, ELL, L);
    assert!((d22_10 - d22_01_pq_swapped).abs() < TOL, "(1,0) at (p,q) should equal (0,1) at (q,p)");
}
