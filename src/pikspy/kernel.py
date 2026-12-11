"""
Kernel functions for Kernel Ridge Regression.

This module provides kernel functions and their derivatives for both
simple KRR and physics-informed KRR applications.
"""

import numpy as np


def rbf_kernel(X: np.ndarray, Y: np.ndarray, ell: float = 0.2) -> np.ndarray:
    """
    Multidimensional RBF (Radial Basis Function) kernel.
    
    Computes the Gaussian kernel: K(X, Y) = exp(-||X - Y||^2 / (2 * ell^2))
    
    This kernel is commonly used in kernel ridge regression for its smoothness
    properties and ability to capture non-linear relationships.
    
    Parameters
    ----------
    X : np.ndarray
        First input point(s). Can be 1D (single point) or multi-dimensional.
    Y : np.ndarray
        Second input point(s). Same dimensionality as X.
    ell : float, optional
        Bandwidth/lengthscale parameter controlling kernel width.
        Default is 0.2. Larger values result in smoother functions.
        
    Returns
    -------
    np.ndarray
        Kernel value(s). Returns a scalar if both X and Y are single points,
        or an array of kernel values for multiple points.
        
    Examples
    --------
    >>> rbf_kernel(0.5, 1.0, ell=0.2)
    >>> rbf_kernel(np.array([0.5]), np.array([[0.0, 1.0, 2.0]]), ell=0.2)
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    
    # RBF kernel
    return np.exp(-0.5 * np.sum((X - Y)**2) / (ell**2))


def rbf_d1(X: np.ndarray, Y: np.ndarray, ell: float) -> np.ndarray:
    """
    First derivative of RBF kernel with respect to first variable.
    
    Computes: ∂/∂x K(x,y) = -(x - y) / (ell^2) * K(x,y)
    
    This is used in physics-informed KRR for incorporating derivative constraints.
    
    Parameters
    ----------
    X : np.ndarray
        First input point(s).
    Y : np.ndarray
        Second input point(s).
    ell : float
        Bandwidth/lengthscale parameter.
        
    Returns
    -------
    np.ndarray
        Derivative of kernel with respect to X.
        
    Notes
    -----
    Currently does not properly handle vector inputs - returns scalar for vector inputs.
    This limitation should be addressed for multi-dimensional problems.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    k = rbf_kernel(X, Y, ell)
    return -((X - Y) / (ell**2)) * k


def rbf_d2(X: np.ndarray, Y: np.ndarray, ell: float) -> np.ndarray:
    """
    First derivative of RBF kernel with respect to second variable.
    
    Computes: ∂/∂y K(x,y) = (x - y) / (ell^2) * K(x,y)
    
    This is used when evaluating kernel derivatives at different points.
    
    Parameters
    ----------
    X : np.ndarray
        First input point(s).
    Y : np.ndarray
        Second input point(s).
    ell : float
        Bandwidth/lengthscale parameter.
        
    Returns
    -------
    np.ndarray
        Derivative of kernel with respect to Y.
    """
    return rbf_d1(Y, X, ell)


def rbf_kernel_matrix(X: np.ndarray, Y: np.ndarray, ell: float) -> np.ndarray:
    """
    Vectorised RBF Gram matrix for 1D points.

    Computes K[i, j] = k(X[i], Y[j]) = exp(-(X[i]-Y[j])^2 / (2*ell^2)) for
    every pair, unlike `rbf_kernel` above which collapses its inputs to a
    single scalar. Used by the greedy PIKS engine (`pikspy.greedy`), which needs
    whole kernel columns rather than one pair at a time.

    Parameters
    ----------
    X : np.ndarray, shape (n,)
    Y : np.ndarray, shape (m,)
    ell : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    X = np.asarray(X, dtype=float).reshape(-1, 1)
    Y = np.asarray(Y, dtype=float).reshape(-1, 1)
    diff = X[:, None, :] - Y[None, :, :]
    sq = np.sum(diff**2, axis=-1)
    return np.exp(-0.5 * sq / (ell**2))


def rbf_d1_matrix(X: np.ndarray, Z: np.ndarray, ell: float) -> np.ndarray:
    """
    Vectorised derivative/value cross kernel for 1D points, D = d/dx.

    Computes K[i, j] = d/dx k(x, z) evaluated at (X[i], Z[j])
    = -(X[i]-Z[j])/ell^2 * k(X[i], Z[j]), the whole-array version of
    `rbf_d1`. This is <phi_D(x), phi(z)> up to the physics weight
    sqrt(omega): the derivative representer prediction at x against a
    value observation at z. Related to `rbf_d2_matrix` by
    rbf_d1_matrix(X, Z, ell) == rbf_d2_matrix(Z, X, ell).T (symmetry of k).

    Parameters
    ----------
    X : np.ndarray, shape (n,)
        Derivative-evaluation locations.
    Z : np.ndarray, shape (m,)
        Value locations.
    ell : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    X = np.asarray(X, dtype=float).reshape(-1, 1)
    Z = np.asarray(Z, dtype=float).reshape(-1, 1)
    diff = X[:, None, :] - Z[None, :, :]
    sq = np.sum(diff**2, axis=-1)
    k = np.exp(-0.5 * sq / (ell**2))
    return -(diff[..., 0] / (ell**2)) * k


def rbf_d2_matrix(X: np.ndarray, Z: np.ndarray, ell: float) -> np.ndarray:
    """
    Vectorised value/physics cross kernel for 1D points, D = d/dz.

    Computes K[i, j] = d/dz k(x, z) evaluated at (X[i], Z[j])
    = (X[i]-Z[j])/ell^2 * k(X[i], Z[j]), i.e. the same quantity as
    `rbf_d2` but for whole arrays of value points X and physics points Z at
    once. This is <phi(x), phi_D(z)> up to the physics weight sqrt(omega).

    Parameters
    ----------
    X : np.ndarray, shape (n,)
        Value locations.
    Z : np.ndarray, shape (m,)
        Physics (derivative-observation) locations.
    ell : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    X = np.asarray(X, dtype=float).reshape(-1, 1)
    Z = np.asarray(Z, dtype=float).reshape(-1, 1)
    diff = X[:, None, :] - Z[None, :, :]
    sq = np.sum(diff**2, axis=-1)
    k = np.exp(-0.5 * sq / (ell**2))
    return (diff[..., 0] / (ell**2)) * k


def rbf_d12_matrix(Z1: np.ndarray, Z2: np.ndarray, ell: float) -> np.ndarray:
    """
    Vectorised physics/physics kernel for 1D points, D = d/dz on both sides.

    Computes K[i, j] = d^2/(dz1 dz2) k(z1, z2) evaluated at (Z1[i], Z2[j])
    = (1/ell^2 - (Z1[i]-Z2[j])^2/ell^4) * k(Z1[i], Z2[j]), the whole-array
    version of `rbf_d12`. This is <phi_D(z1), phi_D(z2)> up to omega.

    Parameters
    ----------
    Z1 : np.ndarray, shape (n,)
    Z2 : np.ndarray, shape (m,)
    ell : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    Z1 = np.asarray(Z1, dtype=float).reshape(-1, 1)
    Z2 = np.asarray(Z2, dtype=float).reshape(-1, 1)
    diff = Z1[:, None, :] - Z2[None, :, :]
    sq = np.sum(diff**2, axis=-1)
    k = np.exp(-0.5 * sq / (ell**2))
    return (1.0 / (ell**2) - sq / (ell**4)) * k


def rbf_d12(X: np.ndarray, Y: np.ndarray, ell: float) -> np.ndarray:
    """
    Second derivative of RBF kernel (mixed partial derivative).
    
    Computes: ∂²/∂x∂y K(x,y) = (1 - (x-y)²/ell²) / ell² * K(x,y)
    
    This is used in physics-informed KRR for higher-order derivative constraints.
    
    Parameters
    ----------
    X : np.ndarray
        First input point(s).
    Y : np.ndarray
        Second input point(s).
    ell : float
        Bandwidth/lengthscale parameter.
        
    Returns
    -------
    np.ndarray
        Second derivative of kernel.
        
    Notes
    -----
    Currently does not properly handle vector inputs - returns scalar for vector inputs.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    k = rbf_kernel(X, Y, ell)
    return ((1 / (ell**2)) - ((X - Y)**2 / (ell**4))) * k


# ============================================================
# Matern-nu kernel on the 1D torus (period L), for a Laplacian physics
# operator D = d^2/dx^2 -- used by Notebook 1-bis. The regularity `nu` is a
# runtime parameter (half-integer only: nu = p + 1/2, p a non-negative
# integer -- the only Matern family with an elementary, Bessel-free closed
# form), not baked into the function name.
#
# Two points on the circle are compared via the *chordal* distance
# s(x,y) = 2*sin(pi*(x-y)/L): smooth and periodic in (x,y), with a single
# non-smooth locus at x=y (matching the ordinary |x-y| case on the line),
# unlike the wrap-around distance min(|x-y| mod L, L-|x-y| mod L), which
# has an *extra* kink at the antipodal point x-y=L/2.
#
# The physics operator here is second-order (the Laplacian), so the
# physics/physics block needs *four* derivatives of the base kernel (two on
# each side). A stationary process is m-times mean-square differentiable iff
# its smoothness parameter nu > m, so nu=5/2 (m=2) is the theoretical
# minimum for a Laplacian-Laplacian block to be finite at all; the default
# used in the notebook, nu=7/2 (m=3), gives a comfortable margin instead of
# sitting exactly on that boundary -- but any half-integer nu is valid here.
#
# The closed-form derivatives are obtained via sympy at first use for a
# given `nu` (cached by `_matern_torus_lambdified`, so repeated calls with
# the same nu do not re-derive), treating the sign of sin(pi*(x-y)/L) as a
# locally-constant bookkeeping symbol during differentiation, since |.|
# itself is not directly differentiable. This was verified (for nu=7/2, and
# spot-checked at other half-integers) against finite differences and
# against evaluation at repeated points (self-comparisons), where every
# `sign(...)` factor turns out to multiply a vanishing sin(...) power, so no
# special-casing of the x=y diagonal is needed despite the final formula
# containing sign(sin(...)).

def _matern_half_integer_covariance_expr(p: int, r, ell):
    """
    Symbolic half-integer Matern covariance (nu = p + 1/2) as a function of a
    symbolic distance ``r``. Standard closed form (Rasmussen & Williams,
    *Gaussian Processes for Machine Learning*, eq. 4.16):
    k(r) = exp(-a r) * (p!/(2p)!) * sum_{i=0}^p (p+i)!/(i!(p-i)!) * (2 a r)^{p-i},
    a = sqrt(2 nu)/ell. Verified against the named low-order cases (nu=1/2,
    3/2, 5/2) by hand.
    """
    import sympy as sp
    nu = sp.Rational(2 * p + 1, 2)
    a = sp.sqrt(2 * nu) / ell
    if p == 0:
        poly = sp.Integer(1)
    else:
        prefactor = sp.factorial(p) / sp.factorial(2 * p)
        poly = prefactor * sum(
            sp.factorial(p + i) / (sp.factorial(i) * sp.factorial(p - i)) * (2 * a * r) ** (p - i)
            for i in range(p + 1)
        )
    return poly * sp.exp(-a * r)


def _matern_torus_lambdified(nu: float):
    """
    Symbolically build and lambdify (k, d^2k/dy^2, d^4k/dx^2dy^2) for a
    Matern-``nu`` kernel on the 1D torus, as functions of (x, y, ell, L).
    Cached (keyed on ``nu``) so the symbolic differentiation, the slow part,
    only runs once per distinct regularity requested.
    """
    p_float = nu - 0.5
    p = round(p_float)
    if abs(p_float - p) > 1e-9 or p < 0:
        raise ValueError(
            f"nu={nu} must be a half-integer p+1/2 with integer p>=0 "
            "(nu=1/2, 3/2, 5/2, 7/2, ... -- the only Matern family with an "
            "elementary, Bessel-free closed form)."
        )

    cache = _matern_torus_lambdified._cache
    if nu in cache:
        return cache[nu]

    import sympy as sp

    x, y, ell, L, sigma = sp.symbols('x y ell L sigma', real=True)
    s = 2 * sp.sin(sp.pi * (x - y) / L)
    r = sigma * s
    k = _matern_half_integer_covariance_expr(p, r, ell)

    def _simp_sigma(expr):
        # sigma^2 = 1 everywhere; reduce powers of sigma mod 2 (see module note above).
        expr = sp.expand(expr).subs(sigma**2, 1)
        expr = sp.expand(expr).subs(sigma**2, 1)
        return sp.simplify(expr)

    k_y = _simp_sigma(sp.diff(k, y))
    k_yy = _simp_sigma(sp.diff(k_y, y))
    k_yyx = _simp_sigma(sp.diff(k_yy, x))
    k_yyxx = _simp_sigma(sp.diff(k_yyx, x))

    sign_s = sp.sign(s)
    funcs = (
        sp.lambdify((x, y, ell, L), k.subs(sigma, sign_s), 'numpy'),
        sp.lambdify((x, y, ell, L), k_yy.subs(sigma, sign_s), 'numpy'),
        sp.lambdify((x, y, ell, L), k_yyxx.subs(sigma, sign_s), 'numpy'),
    )
    cache[nu] = funcs
    return funcs


_matern_torus_lambdified._cache = {}


def matern_torus_kernel_matrix(nu: float, X: np.ndarray, Y: np.ndarray, ell: float, L: float = 2.0) -> np.ndarray:
    """
    Vectorised Matern-``nu`` Gram matrix on the 1D torus of period ``L``.

    Computes K[i, j] = k(X[i], Y[j]) with k a function of the chordal
    distance s = 2*sin(pi*(x-y)/L) alone (stationary and periodic).

    Parameters
    ----------
    nu : float
        Matern regularity; must be a half-integer (1/2, 3/2, 5/2, 7/2, ...).
    X : np.ndarray, shape (n,)
    Y : np.ndarray, shape (m,)
    ell : float
        Lengthscale.
    L : float
        Period of the torus (default 2, matching domain=(-1,1)).

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    f_k, _, _ = _matern_torus_lambdified(nu)
    x = np.asarray(X, dtype=float).reshape(-1, 1)
    y = np.asarray(Y, dtype=float).reshape(1, -1)
    return f_k(x, y, ell, L)


def matern_torus_d2_matrix(nu: float, X: np.ndarray, Z: np.ndarray, ell: float, L: float = 2.0) -> np.ndarray:
    """
    Vectorised value/physics cross kernel on the 1D torus, D = d^2/dz^2.

    Computes K[i, j] = (d^2/dz^2) k(x, z) evaluated at (X[i], Z[j]): the
    Laplacian applied to the *second* argument only. This is
    ``<phi(x), phi_D(z)>`` up to the physics weight ``sqrt(omega)``, the
    torus/Matern analogue of `rbf_d2_matrix`.

    Parameters
    ----------
    nu : float
        Matern regularity; must satisfy nu > 2 for this block to be finite
        (see module note above).
    X : np.ndarray, shape (n,)
        Value locations.
    Z : np.ndarray, shape (m,)
        Physics (Laplacian-observation) locations.
    ell : float
    L : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    _, f_d2, _ = _matern_torus_lambdified(nu)
    x = np.asarray(X, dtype=float).reshape(-1, 1)
    z = np.asarray(Z, dtype=float).reshape(1, -1)
    return f_d2(x, z, ell, L)


def matern_torus_d22_matrix(nu: float, Z1: np.ndarray, Z2: np.ndarray, ell: float, L: float = 2.0) -> np.ndarray:
    """
    Vectorised physics/physics kernel on the 1D torus, D = d^2/dz^2 on both sides.

    Computes K[i, j] = (d^2/dz1^2)(d^2/dz2^2) k(z1, z2) evaluated at
    (Z1[i], Z2[j]): the Laplacian applied on *both* arguments. This is
    ``<phi_D(z1), phi_D(z2)>`` up to the physics weight ``omega``, the
    torus/Matern analogue of `rbf_d12_matrix`.

    Parameters
    ----------
    nu : float
        Matern regularity; must satisfy nu > 2 for this block to be finite
        (see module note above).
    Z1 : np.ndarray, shape (n,)
    Z2 : np.ndarray, shape (m,)
    ell : float
    L : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    _, _, f_d22 = _matern_torus_lambdified(nu)
    z1 = np.asarray(Z1, dtype=float).reshape(-1, 1)
    z2 = np.asarray(Z2, dtype=float).reshape(1, -1)
    return f_d22(z1, z2, ell, L)


# ============================================================
# Matern-nu kernel on the 2D torus (period L in each coordinate), for a
# *partial* Laplacian D = d^2/dx^2 or the *full* Laplacian D = d^2/dx^2 +
# d^2/dy^2 -- used by Notebook 2-bis.
#
# Points are compared via the isotropic chordal distance
# r(p,q) = sqrt(sx^2+sy^2), sx = 2*sin(pi*(x-x')/L), sy = 2*sin(pi*(y-y')/L):
# the natural 2D generalisation of the 1D torus kernel above (equivalently,
# the Euclidean distance between the two points' images under the flat-torus
# embedding into R^4, (cos,sin) x (cos,sin)). Matern covariance functions are
# valid (positive-definite) radial kernels on R^m for every m, so k(r) with
# this r is a valid stationary kernel on the 2D torus.
#
# Unlike the 1D case, the raw symbolic derivatives here are NOT safe to
# evaluate directly at coincident points (p=q, i.e. r=0): differentiating
# sqrt(sx^2+sy^2) repeatedly introduces genuine 1/r-type terms that a full
# `sympy.simplify()` can cancel but which is too slow to run for the
# fourth-order (physics/physics) block (minutes, not seconds). Instead, the
# raw (unsimplified, fast-to-derive) expression is evaluated everywhere
# except at exactly-coincident points, which are overwritten with a
# separately precomputed limit (`sympy.limit`, fast: a few seconds, cached
# per (nu, ell, L)). Verified against finite differences at generic
# (non-coincident) points and against repeated-point self-comparisons for
# nu=7/2; see the notebook's correctness check for nu-specific verification.
#
# Only two independent derivative blocks need deriving: d^2/dq_x^2 k (D on
# the second point's x-coordinate only) and d^4/dp_x^2 dq_x^2 k, d^4/dp_x^2
# dq_y^2 k (D on both points, same- and cross-axis). Every other block used
# below (d^2/dq_y^2, d^4/dp_y^2 dq_y^2, d^4/dp_y^2 dq_x^2) is obtained by
# relabelling coordinates in these three, exploiting k's exact invariance
# under swapping (x,y)<->(y,x) in both points at once, and under swapping
# which point is "first" vs "second" -- both immediate from r's symmetry --
# rather than deriving (and re-verifying) three more expressions from
# scratch.

def _matern_torus2d_symbolic(nu: float):
    """
    Cached (per ``nu``): raw lambdified (x, y, xp, yp, ell, L) -> value
    functions for the 2D torus Matern-``nu`` kernel and its ``d2x``
    (:math:`\\partial_{x'}^2 k`), ``d22xx`` (:math:`\\partial_x^2\\partial_{x'}^2 k`)
    and ``d22xy`` (:math:`\\partial_x^2\\partial_{y'}^2 k`) blocks, plus the
    underlying sympy expressions (needed by `_matern_torus2d_diag_consts` to
    take the coincident-point limit). Fast (~1s): does not include the
    diagonal-limit computation, which depends on the numeric ``ell``/``L``
    and is cached separately.
    """
    cache = _matern_torus2d_symbolic._cache
    if nu in cache:
        return cache[nu]

    p_float = nu - 0.5
    p = round(p_float)
    if abs(p_float - p) > 1e-9 or p < 0:
        raise ValueError(
            f"nu={nu} must be a half-integer p+1/2 with integer p>=0 "
            "(nu=1/2, 3/2, 5/2, 7/2, ... -- the only Matern family with an "
            "elementary, Bessel-free closed form)."
        )

    import sympy as sp

    x, y, xp, yp, ell, L = sp.symbols('x y xp yp ell L', real=True)
    sx = 2 * sp.sin(sp.pi * (x - xp) / L)
    sy = 2 * sp.sin(sp.pi * (y - yp) / L)
    r = sp.sqrt(sx**2 + sy**2)
    k = _matern_half_integer_covariance_expr(p, r, ell)

    k_xpxp = sp.diff(k, xp, 2)
    k_xx_xpxp = sp.diff(k_xpxp, x, 2)
    k_ypyp = sp.diff(k, yp, 2)
    k_xx_ypyp = sp.diff(k_ypyp, x, 2)

    exprs = {'k': k, 'd2x': k_xpxp, 'd22xx': k_xx_xpxp, 'd22xy': k_xx_ypyp}
    funcs = {name: sp.lambdify((x, y, xp, yp, ell, L), expr, 'numpy')
             for name, expr in exprs.items()}
    symbols = (x, y, xp, yp, ell, L)

    cache[nu] = (funcs, exprs, symbols)
    return cache[nu]


_matern_torus2d_symbolic._cache = {}


def _matern_torus2d_diag_consts(nu: float, ell: float, L: float):
    """
    Cached (per ``(nu, ell, L)``): the coincident-point (``p=q``) limit of
    each 2D-torus derivative block, via nested sympy limits at these
    specific numeric ``ell``, ``L`` (keeping them symbolic makes the limit
    too slow; substituting first keeps each block to a few seconds).
    """
    key = (float(nu), float(ell), float(L))
    cache = _matern_torus2d_diag_consts._cache
    if key in cache:
        return cache[key]

    import sympy as sp

    _, exprs, (x, y, xp, yp, ell_s, L_s) = _matern_torus2d_symbolic(nu)
    ell_r = sp.nsimplify(float(ell), rational=True).limit_denominator(10**6)
    L_r = sp.nsimplify(float(L), rational=True).limit_denominator(10**6)

    consts = {'k': 1.0}
    for name in ('d2x', 'd22xx', 'd22xy'):
        e = exprs[name].subs({ell_s: ell_r, L_s: L_r})
        lim = sp.limit(sp.limit(e, xp, x), yp, y)
        consts[name] = float(lim)

    cache[key] = consts
    return consts


_matern_torus2d_diag_consts._cache = {}


def _eval_torus2d_block(nu: float, block: str,
                         X1: np.ndarray, Y1: np.ndarray, X2: np.ndarray, Y2: np.ndarray,
                         ell: float, L: float) -> np.ndarray:
    """Evaluate a raw 2D-torus derivative block on broadcast coordinate
    arrays, replacing exactly-coincident-point entries with the precomputed
    limit (the raw formula is NaN/Inf there)."""
    funcs, _, _ = _matern_torus2d_symbolic(nu)
    with np.errstate(all='ignore'):
        vals = funcs[block](X1, Y1, X2, Y2, ell, L)
    out_shape = np.broadcast(X1, Y1, X2, Y2).shape
    vals = np.broadcast_to(np.asarray(vals, dtype=float), out_shape).copy()
    coincide = np.isclose(X1, X2, atol=1e-10) & np.isclose(Y1, Y2, atol=1e-10)
    if np.any(coincide):
        diag_val = _matern_torus2d_diag_consts(nu, ell, L)[block]
        vals[np.broadcast_to(coincide, out_shape)] = diag_val
    return vals


def matern_torus2d_kernel_matrix(nu: float, P: np.ndarray, Q: np.ndarray,
                                  ell: float, L: float = 2.0) -> np.ndarray:
    """
    Vectorised Matern-``nu`` Gram matrix on the 2D torus of period ``L`` in
    each coordinate.

    Parameters
    ----------
    nu : float
        Matern regularity; must be a half-integer (1/2, 3/2, 5/2, 7/2, ...).
    P : np.ndarray, shape (n, 2)
    Q : np.ndarray, shape (m, 2)
    ell : float
        Lengthscale.
    L : float
        Period of the torus in each coordinate (default 2, matching
        domain=(-1,1)).

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    X1, Y1 = P[:, 0][:, None], P[:, 1][:, None]
    X2, Y2 = Q[:, 0][None, :], Q[:, 1][None, :]
    return _eval_torus2d_block(nu, 'k', X1, Y1, X2, Y2, ell, L)


def matern_torus2d_d2_matrix(nu: float, axis: int, P: np.ndarray, Q: np.ndarray,
                              ell: float, L: float = 2.0) -> np.ndarray:
    """
    Vectorised value/physics cross kernel on the 2D torus,
    D = d^2/dq_axis^2 (a single-axis Laplacian *component*, applied to the
    *second* point only).

    Building a full-Laplacian cross term is a two-line sum at the call site
    (see Notebook 2-bis): ``matern_torus2d_d2_matrix(nu, 0, P, Q, ell, L) +
    matern_torus2d_d2_matrix(nu, 1, P, Q, ell, L)``.

    Parameters
    ----------
    nu : float
        Matern regularity; must satisfy nu > 2 for this block to be finite.
    axis : int
        0 for d^2/dx'^2, 1 for d^2/dy'^2.
    P : np.ndarray, shape (n, 2)
        Value locations.
    Q : np.ndarray, shape (m, 2)
        Physics (Laplacian-observation) locations.
    ell : float
    L : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if axis == 0:
        X1, Y1 = P[:, 0][:, None], P[:, 1][:, None]
        X2, Y2 = Q[:, 0][None, :], Q[:, 1][None, :]
    elif axis == 1:
        X1, Y1 = P[:, 1][:, None], P[:, 0][:, None]
        X2, Y2 = Q[:, 1][None, :], Q[:, 0][None, :]
    else:
        raise ValueError("axis must be 0 (x) or 1 (y)")
    return _eval_torus2d_block(nu, 'd2x', X1, Y1, X2, Y2, ell, L)


def matern_torus2d_d22_matrix(nu: float, axis1: int, axis2: int, P: np.ndarray, Q: np.ndarray,
                               ell: float, L: float = 2.0) -> np.ndarray:
    """
    Vectorised physics/physics kernel on the 2D torus,
    D = d^2/dp_axis1^2 (\\*) d^2/dq_axis2^2 (a single same/cross-axis
    Laplacian *component*, applied to *both* points).

    Building the full-Laplacian physics term is a four-line sum at the call
    site (see Notebook 2-bis): sum over ``axis1, axis2`` in ``{0,1}x{0,1}``.

    Parameters
    ----------
    nu : float
        Matern regularity; must satisfy nu > 2 for this block to be finite.
    axis1 : int
        0 or 1: which axis of the *first* point (``P``) the Laplacian
        component acts on.
    axis2 : int
        0 or 1: which axis of the *second* point (``Q``) the Laplacian
        component acts on.
    P : np.ndarray, shape (n, 2)
    Q : np.ndarray, shape (m, 2)
    ell : float
    L : float

    Returns
    -------
    np.ndarray, shape (n, m)
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if (axis1, axis2) == (0, 0):
        block = 'd22xx'
        X1, Y1 = P[:, 0][:, None], P[:, 1][:, None]
        X2, Y2 = Q[:, 0][None, :], Q[:, 1][None, :]
    elif (axis1, axis2) == (1, 1):
        block = 'd22xx'  # swap x<->y in both points: k invariant under this swap
        X1, Y1 = P[:, 1][:, None], P[:, 0][:, None]
        X2, Y2 = Q[:, 1][None, :], Q[:, 0][None, :]
    elif (axis1, axis2) == (0, 1):
        block = 'd22xy'
        X1, Y1 = P[:, 0][:, None], P[:, 1][:, None]
        X2, Y2 = Q[:, 0][None, :], Q[:, 1][None, :]
    elif (axis1, axis2) == (1, 0):
        block = 'd22xy'  # K_{yx'}(p,q) = K_{xy'}(q,p): swap which point is "first"
        X1, Y1 = Q[:, 0][None, :], Q[:, 1][None, :]
        X2, Y2 = P[:, 0][:, None], P[:, 1][:, None]
    else:
        raise ValueError("axis1, axis2 must each be 0 (x) or 1 (y)")
    return _eval_torus2d_block(nu, block, X1, Y1, X2, Y2, ell, L)
