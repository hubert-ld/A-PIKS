//! Matern-7/2 kernel on the 2D torus (period L in each coordinate) -- Rust
//! port of the `matern_torus2d_*` functions in `src/pikspy/kernel.py`, scoped to
//! `NU_TORUS = 3.5` for the same reason as `torus.rs` (see that module's doc
//! -- gridsearch never calls this with any other `nu`). Same generation
//! method as `torus.rs`: differentiate raw (no simplify), CSE, then walk the
//! sympy AST directly into Rust rather than trust sympy's own code printers
//! (which were found to silently mis-parenthesize `Mul(coeff, Add(...),
//! exp(...))` -- see `torus.rs`'s doc). Verified against the actual
//! `pikspy.kernel` Python functions in `tests/torus2d_fixture.rs` (25 point
//! pairs, including 5 exactly-coincident ones).
//!
//! Two points `p=(x,y)`, `q=(xp,yp)` are compared via the isotropic chordal
//! distance `r = sqrt(sx^2+sy^2)`, `sx = 2*sin(pi*(x-xp)/L)`,
//! `sy = 2*sin(pi*(y-yp)/L)` (matches the Python module's docstring on why:
//! the natural 2D generalisation of the 1D torus kernel in `torus.rs`).
//!
//! Only two independent derivative blocks are derived here -- `d2x`
//! (`d^2/dxp^2 k`, D on the second point's x only) and `d22xx`/`d22xy`
//! (`d^4/dx^2dxp^2 k`, `d^4/dx^2dyp^2 k`, D on both points, same- and
//! cross-axis) -- every other block (`d2y`, `d22yy`, `d22yx`) is obtained by
//! swapping which coordinate/point is passed where, exploiting `k`'s exact
//! invariance under swapping `(x,y)<->(y,x)` in both points at once and under
//! swapping which point is "first" vs "second", exactly matching
//! `matern_torus2d_d2_matrix`/`matern_torus2d_d22_matrix`'s own dispatch in
//! the Python source (see `matern_torus2d_d2`/`matern_torus2d_d22` below).
//!
//! `k` is finite and smooth everywhere including at `p=q` (r=0), no special-
//! casing needed. The derivative blocks have removable singularities at
//! `p=q` for the same reason as the 1D case (differentiating `r=sqrt(...)`
//! introduces terms that are individually unbounded but cancel in the true
//! limit) -- the coincident-point constants below were obtained via
//! `sympy.limit` with `ell`/`L` kept symbolic (fast in practice, seconds, not
//! the "minutes" the Python module's docstring warns about for a full
//! `simplify()` of the general block -- the limit itself was never the slow
//! part) and cross-checked against `d2x`/`d22xx`'s known 1D-torus limits
//! (`torus.rs`'s own coincident constants), which they must reduce to along
//! a single axis, and did, exactly.

// The generated function bodies below are emitted by a sympy-AST walker that
// parenthesizes every node unconditionally (see the module doc) rather than
// track Rust operator precedence, and prints Mul(-1, x) as `-1.0 * x` rather
// than `-x` -- correct, just visually noisy.
#![allow(unused_parens, clippy::neg_multiply, clippy::double_parens)]

use std::f64::consts::PI;

use crate::kernel::Point2;

/// True iff `p=(x,y)` and `q=(xp,yp)` are the same point on the period-`l`
/// torus (up to floating-point noise).
#[inline]
fn is_coincident_2d(x: f64, y: f64, xp: f64, yp: f64, l: f64) -> bool {
    (PI * (x - xp) / l).sin().abs() < 1e-9 && (PI * (y - yp) / l).sin().abs() < 1e-9
}

/// Matern-7/2 Gram value on the 2D torus, matches
/// `matern_torus2d_kernel_matrix(3.5, ..)`'s per-entry formula. Finite and
/// correct at `p=q` with no special-casing (see module doc).
#[allow(non_snake_case)]
fn matern_torus2d_k_raw(x: f64, y: f64, xp: f64, yp: f64, ell: f64, L: f64) -> f64 {
    let x0 = (PI * (L).recip());
    let x1 = (((x0 * (x + (-1_f64 * xp)))).sin()).powi(2);
    let x2 = (((x0 * (y + (-1_f64 * yp)))).sin()).powi(2);
    let x3 = ((7_f64).powf((1_f64/2_f64)) * ((x1 + x2)).powf((1_f64/2_f64)));
    let x4 = (2_f64 * x3 * (ell).recip());
    let x5 = ((56_f64/5_f64) * (ell).powi(-2));
    let x6 = ((56_f64/15_f64) * x3 * (ell).powi(-3));
    ((1_f64 + x4 + (x1 * x5) + (x1 * x6) + (x2 * x5) + (x2 * x6)) * ((-1_f64 * x4)).exp())
}

/// `d^2/dxp^2 k`, matches the `'d2x'` block of `_matern_torus2d_symbolic`
/// (raw, not coincident-point-safe -- use `matern_torus2d_d2` instead).
#[allow(non_snake_case)]
fn matern_torus2d_d2x_raw(x: f64, y: f64, xp: f64, yp: f64, ell: f64, L: f64) -> f64 {
    let x0 = (ell).powi(-2);
    let x1 = (PI * (L).recip());
    let x2 = (x1 * (x + (-1_f64 * xp)));
    let x3 = (x2).sin();
    let x4 = (x3).powi(2);
    let x5 = (((x1 * (y + (-1_f64 * yp)))).sin()).powi(2);
    let x6 = (x4 + x5);
    let x7 = (x6).powf((1_f64/2_f64));
    let x8 = (7_f64).powf((1_f64/2_f64));
    let x9 = (x8 * (ell).recip());
    let x10 = (x7 * x9);
    let x11 = ((x2).cos()).powi(2);
    let x12 = (x3).powi(4);
    let x13 = (28_f64 * x0);
    let x14 = (x13 * x5);
    let x15 = (x11 * x4);
    let x16 = (196_f64 * x0);
    let x17 = (x15 * x16);
    let x18 = (x7).recip();
    let x19 = (x18 * x9);
    let x20 = (12_f64 * x19);
    let x21 = (6_f64 * x10);
    let x22 = (x6).recip();
    let x23 = (x11 * x12);
    let x24 = (56_f64 * x18 * x8 * (ell).powi(-3));
    let x25 = (12_f64 * x9 * (x6).powf((-3_f64/2_f64)));
    let x26 = (x20 * x5);
    let x27 = (x15 * x5);
    ((28_f64/15_f64) * x0 * (PI).powi(2) * (L).powi(-2) * ((-1_f64 * x17) + (-3_f64 * x11) + (3_f64 * x4) + (x11 * x21) + (x12 * x13) + (x12 * x20) + (x14 * x4) + (x23 * x24) + (x23 * x25) + (x24 * x27) + (x25 * x27) + (x26 * x4) + (-1_f64 * x11 * x14) + (-1_f64 * x11 * x26) + (-1_f64 * x21 * x4) + (-24_f64 * x15 * x19) + (x16 * x22 * x23) + (x17 * x22 * x5)) * ((-2_f64 * x10)).exp())
}

/// `d^4/dx^2dxp^2 k`, matches the `'d22xx'` block (raw, not coincident-point-safe).
#[allow(non_snake_case)]
fn matern_torus2d_d22xx_raw(x: f64, y: f64, xp: f64, yp: f64, ell: f64, L: f64) -> f64 {
    let x0 = (ell).powi(-2);
    let x1 = (PI * (L).recip());
    let x2 = (x1 * (x + (-1_f64 * xp)));
    let x3 = (x2).sin();
    let x4 = (x3).powi(2);
    let x5 = ((x1 * (y + (-1_f64 * yp)))).sin();
    let x6 = (x5).powi(2);
    let x7 = (x4 + x6);
    let x8 = (x7).powf((1_f64/2_f64));
    let x9 = (7_f64).powf((1_f64/2_f64));
    let x10 = (x9 * (ell).recip());
    let x11 = (x10 * x8);
    let x12 = (x2).cos();
    let x13 = (x12).powi(2);
    let x14 = (x3).powi(4);
    let x15 = (x0 * x14);
    let x16 = (x12).powi(4);
    let x17 = (x0 * x16);
    let x18 = (x4 * x6);
    let x19 = ((112_f64/15_f64) * x0);
    let x20 = (x0 * x13);
    let x21 = (x13 * x6);
    let x22 = (x7).recip();
    let x23 = ((196_f64/5_f64) * x22);
    let x24 = (x3).powi(6);
    let x25 = (x0 * x24);
    let x26 = (x8).recip();
    let x27 = (x9 * (ell).powi(-3));
    let x28 = (x26 * x27);
    let x29 = ((56_f64/5_f64) * x28);
    let x30 = (x7).powf((-3_f64/2_f64));
    let x31 = (x10 * x30);
    let x32 = ((12_f64/5_f64) * x31);
    let x33 = (x10 * x26);
    let x34 = ((12_f64/5_f64) * x16);
    let x35 = ((8_f64/5_f64) * x11);
    let x36 = (ell).powi(-4);
    let x37 = (x22 * x36);
    let x38 = (x14 * x16);
    let x39 = ((1568_f64/5_f64) * x37);
    let x40 = (x13 * x24);
    let x41 = (x23 * x6);
    let x42 = (x27 * x30);
    let x43 = ((2464_f64/15_f64) * x42);
    let x44 = (x16 * x4);
    let x45 = (x14 * x6);
    let x46 = (x13 * x14);
    let x47 = (x16 * x6);
    let x48 = ((16_f64/5_f64) * x33);
    let x49 = (x13 * x33);
    let x50 = (x16 * x18);
    let x51 = (x13 * x45);
    let x52 = (x13 * x18);
    let x53 = (x5).powi(4);
    let x54 = ((x14 + x53 + (2_f64 * x18))).recip();
    let x55 = (x16 * x54);
    let x56 = (x24 * x55);
    let x57 = ((3136_f64/5_f64) * x36);
    let x58 = ((1176_f64/5_f64) * x54);
    let x59 = (x45 * x55);
    let x60 = ((x24 + (x5).powi(6) + (3_f64 * x45) + (3_f64 * x4 * x53))).recip();
    let x61 = (196_f64 * x60);
    let x62 = ((1568_f64/15_f64) * x8 * x9 * (ell).powi(-5));
    let x63 = ((784_f64/5_f64) * x28);
    let x64 = (x38 * x54);
    let x65 = (x27 * x8);
    let x66 = (x40 * x54);
    let x67 = ((112_f64/3_f64) * x65);
    let x68 = ((72_f64/5_f64) * x33);
    let x69 = (20_f64 * x11);
    let x70 = (x18 * x55);
    let x71 = (x16 * x60);
    let x72 = (x24 * x71);
    let x73 = ((168_f64/5_f64) * x65);
    let x74 = (12_f64 * x33);
    let x75 = (x45 * x71);
    (28_f64 * x0 * (PI).powi(4) * (L).powi(-4) * (((-616_f64/15_f64) * x15) + ((-168_f64/5_f64) * x17) + ((-4_f64/5_f64) * x4) + ((4_f64/5_f64) * x13) + (x15 * x41) + (x17 * x41) + (x19 * x21) + (x21 * x48) + (x23 * x25) + (x24 * x29) + (x24 * x32) + (x29 * x45) + (x29 * x47) + (x32 * x45) + (x35 * x4) + (x39 * x40) + (x39 * x51) + (x40 * x43) + (x43 * x51) + (x56 * x57) + (x56 * x62) + (x56 * x63) + (x57 * x59) + (x59 * x62) + (x59 * x63) + (x66 * x67) + (x66 * x68) + (x72 * x73) + (x72 * x74) + (x73 * x75) + (x74 * x75) + (-1_f64 * x13 * x35) + (-1_f64 * x18 * x19) + (-1_f64 * x18 * x48) + (-1_f64 * x33 * x34) + (-1_f64 * x39 * x50) + (-1_f64 * x43 * x50) + (-1_f64 * x67 * x70) + (-1_f64 * x68 * x70) + (-52_f64 * x31 * x46) + ((-5488_f64/15_f64) * x38 * x42) + ((-4704_f64/5_f64) * x37 * x38) + ((-4256_f64/15_f64) * x28 * x46) + ((-2156_f64/5_f64) * x15 * x55) + ((-1232_f64/15_f64) * x28 * x52) + ((-392_f64/15_f64) * x64 * x65) + ((-222_f64/5_f64) * x33 * x64) + ((-88_f64/5_f64) * x31 * x52) + ((-28_f64/5_f64) * x14 * x33) + ((104_f64/5_f64) * x4 * x49) + ((184_f64/5_f64) * x31 * x44) + ((1064_f64/5_f64) * x28 * x44) + ((3808_f64/15_f64) * x20 * x4) + (x13 * x25 * x58) + (x15 * x21 * x58) + (x15 * x47 * x61) + (x17 * x24 * x61) + (x31 * x34 * x6) + (x46 * x54 * x69) + (x51 * x54 * x67) + (-1_f64 * x17 * x18 * x58) + (-1_f64 * x4 * x55 * x69) + (18_f64 * x11 * x38 * x60) + ((-4312_f64/15_f64) * x18 * x20 * x22) + ((-1568_f64/3_f64) * x13 * x15 * x22) + ((72_f64/5_f64) * x45 * x49 * x54) + ((1372_f64/5_f64) * x17 * x22 * x4)) * ((-2_f64 * x11)).exp())
}

/// `d^4/dx^2dyp^2 k`, matches the `'d22xy'` block (raw, not coincident-point-safe).
#[allow(non_snake_case)]
fn matern_torus2d_d22xy_raw(x: f64, y: f64, xp: f64, yp: f64, ell: f64, L: f64) -> f64 {
    let x0 = (ell).powi(-2);
    let x1 = (PI * (L).recip());
    let x2 = (x1 * (x + (-1_f64 * xp)));
    let x3 = (x2).sin();
    let x4 = (x3).powi(2);
    let x5 = (x1 * (y + (-1_f64 * yp)));
    let x6 = (x5).sin();
    let x7 = (x6).powi(2);
    let x8 = (x4 + x7);
    let x9 = (x8).powf((1_f64/2_f64));
    let x10 = (7_f64).powf((1_f64/2_f64));
    let x11 = (x10 * (ell).recip());
    let x12 = (x11 * x9);
    let x13 = (x4 * x7);
    let x14 = ((56_f64/5_f64) * x0);
    let x15 = ((x5).cos()).powi(2);
    let x16 = (x15 * x4);
    let x17 = ((x2).cos()).powi(2);
    let x18 = (x17 * x7);
    let x19 = (x15 * x17);
    let x20 = (x8).recip();
    let x21 = (x6).powi(4);
    let x22 = (x21 * x4);
    let x23 = (x20 * x22);
    let x24 = ((196_f64/15_f64) * x0);
    let x25 = (x3).powi(4);
    let x26 = (x25 * x7);
    let x27 = (x20 * x26);
    let x28 = (x20 * x25);
    let x29 = (x0 * x15);
    let x30 = (x20 * x21);
    let x31 = (x0 * x17);
    let x32 = (x9).recip();
    let x33 = (x10 * (ell).powi(-3));
    let x34 = (x32 * x33);
    let x35 = ((56_f64/15_f64) * x34);
    let x36 = (x15 * x25);
    let x37 = (x17 * x21);
    let x38 = (x8).powf((-3_f64/2_f64));
    let x39 = ((4_f64/5_f64) * x11);
    let x40 = (x38 * x39);
    let x41 = (x32 * x39);
    let x42 = (ell).powi(-4);
    let x43 = ((784_f64/15_f64) * x42);
    let x44 = (x17 * x43);
    let x45 = (x15 * x43);
    let x46 = (x19 * x43);
    let x47 = ((784_f64/15_f64) * x20);
    let x48 = (x13 * x47);
    let x49 = (x0 * x19);
    let x50 = (x47 * x49);
    let x51 = (x17 * x22);
    let x52 = (x33 * x38);
    let x53 = ((168_f64/5_f64) * x52);
    let x54 = (x15 * x22);
    let x55 = ((392_f64/15_f64) * x52);
    let x56 = (x17 * x26);
    let x57 = (x15 * x26);
    let x58 = (x19 * x38);
    let x59 = (x33 * x58);
    let x60 = (x13 * x17);
    let x61 = ((112_f64/3_f64) * x34);
    let x62 = (x13 * x15);
    let x63 = (x19 * x61);
    let x64 = (x11 * x38);
    let x65 = (x11 * x58);
    let x66 = (x19 * x42);
    let x67 = ((x21 + x25 + (2_f64 * x13))).recip();
    let x68 = ((196_f64/5_f64) * x67);
    let x69 = (x31 * x68);
    let x70 = (x29 * x68);
    let x71 = (x49 * x68);
    let x72 = (x22 * x67);
    let x73 = ((3136_f64/5_f64) * x66);
    let x74 = (x26 * x67);
    let x75 = (x13 * x67);
    let x76 = (x33 * x9);
    let x77 = ((112_f64/15_f64) * x76);
    let x78 = (x67 * x77);
    let x79 = (x19 * x67);
    let x80 = (x21 * x79);
    let x81 = (x11 * x32);
    let x82 = ((12_f64/5_f64) * x81);
    let x83 = (x67 * x82);
    let x84 = (4_f64 * x12);
    let x85 = (((x3).powi(6) + (x6).powi(6) + (3_f64 * x22) + (3_f64 * x26))).recip();
    let x86 = (x22 * x85);
    let x87 = (196_f64 * x49);
    let x88 = (x26 * x85);
    let x89 = (x19 * x72);
    let x90 = ((1568_f64/15_f64) * x10 * x9 * (ell).powi(-5));
    let x91 = (x19 * x74);
    let x92 = ((784_f64/5_f64) * x34);
    let x93 = (x19 * x76);
    let x94 = (x19 * x81);
    let x95 = ((168_f64/5_f64) * x93);
    let x96 = (12_f64 * x94);
    (28_f64 * x0 * (PI).powi(4) * (L).powi(-4) * ((x14 * x16) + (x14 * x18) + (x16 * x41) + (x18 * x41) + (x22 * x35) + (x22 * x40) + (x22 * x69) + (x22 * x70) + (x23 * x24) + (x23 * x44) + (x23 * x45) + (x24 * x27) + (x26 * x35) + (x26 * x40) + (x26 * x69) + (x26 * x70) + (x27 * x44) + (x27 * x45) + (x4 * x50) + (x4 * x63) + (x50 * x7) + (x51 * x53) + (x51 * x83) + (x53 * x56) + (x54 * x55) + (x54 * x78) + (x54 * x83) + (x55 * x57) + (x56 * x83) + (x57 * x78) + (x57 * x83) + (x63 * x7) + (x72 * x73) + (x73 * x74) + (x86 * x87) + (x86 * x95) + (x86 * x96) + (x87 * x88) + (x88 * x95) + (x88 * x96) + (x89 * x90) + (x89 * x92) + (x90 * x91) + (x91 * x92) + (-1_f64 * x13 * x14) + (-1_f64 * x13 * x41) + (-1_f64 * x14 * x19) + (-1_f64 * x19 * x41) + (-1_f64 * x21 * x71) + (-1_f64 * x25 * x71) + (-1_f64 * x28 * x46) + (-1_f64 * x29 * x48) + (-1_f64 * x30 * x46) + (-1_f64 * x31 * x48) + (-1_f64 * x35 * x36) + (-1_f64 * x35 * x37) + (-1_f64 * x36 * x40) + (-1_f64 * x37 * x40) + (-1_f64 * x60 * x61) + (-1_f64 * x61 * x62) + (-1_f64 * x77 * x80) + (-1_f64 * x80 * x82) + ((-1372_f64/5_f64) * x49 * x75) + ((-784_f64/3_f64) * x13 * x59) + ((-392_f64/15_f64) * x21 * x59) + ((-196_f64/15_f64) * x28 * x29) + ((-196_f64/15_f64) * x30 * x31) + ((-174_f64/5_f64) * x75 * x94) + ((-168_f64/5_f64) * x25 * x59) + ((-36_f64/5_f64) * x62 * x64) + ((-16_f64/5_f64) * x60 * x64) + ((16_f64/5_f64) * x4 * x65) + ((36_f64/5_f64) * x65 * x7) + ((56_f64/15_f64) * x75 * x93) + (x15 * x75 * x84) + (-1_f64 * x25 * x79 * x82) + (-1_f64 * x7 * x79 * x84) + ((-10976_f64/15_f64) * x13 * x20 * x66) + (18_f64 * x12 * x13 * x19 * x85)) * ((-2_f64 * x12)).exp())
}

/// Matern-7/2 Gram value on the 2D torus, matches `matern_torus2d_kernel_matrix(3.5, ..)`.
#[allow(non_snake_case)]
pub fn matern_torus2d_k(p: Point2, q: Point2, ell: f64, L: f64) -> f64 {
    matern_torus2d_k_raw(p[0], p[1], q[0], q[1], ell, L)
}

/// Value/physics cross kernel, `D = d^2/dq_axis^2` (a single-axis Laplacian
/// component, applied to the second point only), matches
/// `matern_torus2d_d2_matrix(3.5, axis, ..)`. `axis=0` for `d^2/dxp^2`,
/// `axis=1` for `d^2/dyp^2` (obtained by swapping coordinates, see module doc).
#[allow(non_snake_case)]
pub fn matern_torus2d_d2(axis: usize, p: Point2, q: Point2, ell: f64, L: f64) -> f64 {
    let (x, y, xp, yp) = match axis {
        0 => (p[0], p[1], q[0], q[1]),
        1 => (p[1], p[0], q[1], q[0]),
        _ => panic!("axis must be 0 (x) or 1 (y)"),
    };
    if is_coincident_2d(x, y, xp, yp, L) {
        return -28.0 * PI.powi(2) / (5.0 * L.powi(2) * ell.powi(2));
    }
    matern_torus2d_d2x_raw(x, y, xp, yp, ell, L)
}

/// Physics/physics kernel, `D = d^2/dp_axis1^2 (*) d^2/dq_axis2^2` (a single
/// same/cross-axis Laplacian component, applied to both points), matches
/// `matern_torus2d_d22_matrix(3.5, axis1, axis2, ..)`. `axis1`/`axis2` in
/// `{0,1}` select which axis of `p`/`q` the Laplacian component acts on
/// (obtained by coordinate/point swaps, see module doc).
#[allow(non_snake_case)]
pub fn matern_torus2d_d22(axis1: usize, axis2: usize, p: Point2, q: Point2, ell: f64, L: f64) -> f64 {
    let (x, y, xp, yp, coincident_const) = match (axis1, axis2) {
        (0, 0) => (p[0], p[1], q[0], q[1], 336.0 * PI.powi(4) * (ell.powi(2) + 7.0) / (15.0 * L.powi(4) * ell.powi(4))),
        (1, 1) => (p[1], p[0], q[1], q[0], 336.0 * PI.powi(4) * (ell.powi(2) + 7.0) / (15.0 * L.powi(4) * ell.powi(4))),
        (0, 1) => (p[0], p[1], q[0], q[1], 784.0 * PI.powi(4) / (15.0 * L.powi(4) * ell.powi(4))),
        (1, 0) => (q[0], q[1], p[0], p[1], 784.0 * PI.powi(4) / (15.0 * L.powi(4) * ell.powi(4))),
        _ => panic!("axis1, axis2 must each be 0 (x) or 1 (y)"),
    };
    if is_coincident_2d(x, y, xp, yp, L) {
        return coincident_const;
    }
    match (axis1, axis2) {
        (0, 0) | (1, 1) => matern_torus2d_d22xx_raw(x, y, xp, yp, ell, L),
        (0, 1) | (1, 0) => matern_torus2d_d22xy_raw(x, y, xp, yp, ell, L),
        _ => unreachable!(),
    }
}
