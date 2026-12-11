"""
Helpers for 2D Kernel Ridge Regression experiments.

This module contains small utilities for the 2D diffusion notebook:
- harmonic ground truth and boundary condition
- square boundary / interior sampling
- exact RBF kernel blocks for values and Laplacian observations
- exact KRR training loops for standard and physics-informed variants
- uncertainty estimation using the same push-through style formula as the 1D notebooks
"""

from __future__ import annotations

import numpy as np

from .solver import solve_inversion_problem

from .uncertainty import uncertainty_estimate_3_simple, uncertainty_estimate_3_physics_informed

# =============== TARGETS ===============


def harmonic_solution(points: np.ndarray) -> np.ndarray:
    """Exact harmonic solution used in the notebook.

    Parameters
    ----------
    points : array-like, shape (n, 2) or (2,)
        2D coordinates.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        x, y = points
        return np.sinh(np.pi * x) * np.sin(np.pi * y)
    x = points[:, 0]
    y = points[:, 1]
    return np.sinh(np.pi * x) * np.sin(np.pi * y)


def sin_product_solution(points: np.ndarray) -> np.ndarray:
    """Target function u(x,y) = sin(pi x) * sin(pi y)."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        x, y = points
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    x = points[:, 0]
    y = points[:, 1]
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def laplacian_sin_product(points: np.ndarray) -> np.ndarray:
    """Laplacian of u(x,y) = sin(pi x) * sin(pi y): Δu = -2π^2 sin(pi x) sin(pi y)."""
    points = np.asarray(points, dtype=float)
    factor = -2 * (np.pi ** 2)
    if points.ndim == 1:
        x, y = points
        return factor * np.sin(np.pi * x) * np.sin(np.pi * y)
    x = points[:, 0]
    y = points[:, 1]
    return factor * np.sin(np.pi * x) * np.sin(np.pi * y)


boundary_condition = harmonic_solution

# ============== GRID DEFINITION & SAMPLING ===============

def make_evaluation_grid(n_side: int = 80, domain: tuple[float, float] = (-1.0, 1.0)):
    """Return a regular 2D grid for visualisation and evaluation."""
    x = np.linspace(domain[0], domain[1], n_side)
    y = np.linspace(domain[0], domain[1], n_side)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    return x, y, xx, yy, grid


def sample_square_boundary(n_points: int, domain: tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """Sample approximately uniformly along the square boundary."""
    lo, hi = domain
    t = np.linspace(0.0, 4.0, n_points, endpoint=False)
    points = np.zeros((n_points, 2), dtype=float)

    for i, s in enumerate(t):
        if s < 1.0:
            u = s
            points[i] = [lo + (hi - lo) * u, lo]
        elif s < 2.0:
            u = s - 1.0
            points[i] = [hi, lo + (hi - lo) * u]
        elif s < 3.0:
            u = s - 2.0
            points[i] = [hi - (hi - lo) * u, hi]
        else:
            u = s - 3.0
            points[i] = [lo, hi - (hi - lo) * u]
    return points


def sample_square_boundary_values(n_points: int, domain: tuple[float, float] = (-1.0, 1.0), target_fn=None):
    """Sample square boundary and optionally evaluate a target function on the points.

    If `target_fn` is None the function returns only the coordinates array (same as
    `sample_square_boundary`). If `target_fn` is provided it returns a tuple
    `(points, values)` where `values = target_fn(points)`.
    """
    pts = sample_square_boundary(n_points, domain=domain)
    if target_fn is None:
        return pts
    return pts, target_fn(pts)


def sample_square_interior(n_points: int, domain: tuple[float, float] = (-1.0, 1.0), seed: int | None = None) -> np.ndarray:
    """Sample random interior points away from the boundary."""
    rng = np.random.default_rng(seed)
    lo, hi = domain
    eps = 1e-6
    return rng.uniform(lo + eps, hi - eps, size=(n_points, 2))


def sample_square_interior_values(n_points: int, domain: tuple[float, float] = (-1.0, 1.0), seed: int | None = None,
                                  target_fn=None, target_lap_fn=None):
    """Sample random interior points and optionally return function and/or Laplacian values.

    Returns:
    - points if neither target_fn nor target_lap_fn provided
    - (points, values) if only target_fn provided
    - (points, lap_values) if only target_lap_fn provided
    - (points, values, lap_values) if both provided
    """
    pts = sample_square_interior(n_points, domain=domain, seed=seed)
    val = lap = None
    if target_fn is not None:
        val = target_fn(pts)
    if target_lap_fn is not None:
        lap = target_lap_fn(pts)

    if (target_fn is None) and (target_lap_fn is None):
        return pts
    if (target_fn is not None) and (target_lap_fn is None):
        return pts, val
    if (target_fn is None) and (target_lap_fn is not None):
        return pts, lap
    return pts, val, lap

# ============== KERNELS ===============


def pairwise_rbf(X: np.ndarray, Y: np.ndarray, ell: float) -> np.ndarray:
    """Exact pairwise RBF kernel matrix."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    diff = X[:, None, :] - Y[None, :, :]
    sq_norm = np.sum(diff**2, axis=-1)
    return np.exp(-0.5 * sq_norm / (ell**2))


def pairwise_operator_kernel(X: np.ndarray, Y: np.ndarray, ell: float, dim: int = 2) -> np.ndarray:
    """Kernel between values and D = -Δ observations.

    The notebook writes the Laplacian representer as
    D_x K(x, y) = (dim / ell^2 - ||x - y||^2 / ell^4) K(x, y),
    which corresponds to using D = -Δ.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    r2 = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    k = np.exp(-0.5 * r2 / (ell**2))
    return ((dim / (ell**2)) - (r2 / (ell**4))) * k


def pairwise_operator_operator_kernel(X: np.ndarray, Y: np.ndarray, ell: float, dim: int = 2) -> np.ndarray:
    """Kernel between two D = -Δ observations.

    Uses the closed form for Δ_x Δ_y K for the isotropic Gaussian kernel.
    Since D = -Δ, the sign cancels and the same expression applies.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    r2 = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    k = np.exp(-0.5 * r2 / (ell**2))
    return ((r2**2) / (ell**8) - (2 * (dim + 2) * r2) / (ell**6) + (dim * (dim + 2)) / (ell**4)) * k


# ============== TRAINING & UNCERTAINTY ===============

def train_standard_krr_2d(X_train: np.ndarray, y_train: np.ndarray, grid_points: np.ndarray,
                           ell: float, lambdas: np.ndarray, target_fn=harmonic_solution):
    """Train exact standard KRR on value observations only."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    grid_points = np.asarray(grid_points, dtype=float)
    n = len(X_train)

    K_XX = pairwise_rbf(X_train, X_train, ell)
    K_xX = pairwise_rbf(grid_points, X_train, ell)
    k_xx = 1
    L = K_XX / n

    models = []
    for lamb in lambdas:
        L_lambda = L + lamb * np.eye(n)
        inv_L_lambda = solve_inversion_problem(L_lambda, np.eye(n))
        alpha = inv_L_lambda @ y_train
        y_pred = (K_xX @ alpha) / n
        y_true = target_fn(grid_points)
        rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
        rkhs_norm = np.sqrt(alpha @ K_XX @ alpha) / n
        
        sigma = uncertainty_estimate_3_simple(
            rkhs_norm,
            k_xx,
            K_xX,
            inv_L_lambda,
            n,
        )
        models.append({
            "lambda": lamb,
            "alpha": alpha,
            "y_pred": y_pred,
            "rmse": rmse,
            "rkhs_norm": rkhs_norm,
            "sigma": sigma,
            "inverse_L_lambda": inv_L_lambda,
            "K_XX": K_XX,
            "K_xX": K_xX,
        })

    return models, {"K_XX": K_XX, "K_xX": K_xX}


def train_pi_krr_2d(X_value: np.ndarray, y_value: np.ndarray,
                    X_lap: np.ndarray, y_lap: np.ndarray,
                    grid_points: np.ndarray, ell: float,
                    lambdas: np.ndarray, gammas: np.ndarray,
                    target_fn=harmonic_solution):
    """Train exact 2D physics-informed KRR.

    Supports both the Laplacian-only case (X_value empty) and the hybrid case
    where boundary values and interior Laplacian observations are combined.
    """
    X_value = np.asarray(X_value, dtype=float)
    y_value = np.asarray(y_value, dtype=float)
    X_lap = np.asarray(X_lap, dtype=float)
    y_lap = np.asarray(y_lap, dtype=float)
    grid_points = np.asarray(grid_points, dtype=float)

    n_value = len(X_value)
    n_lap = len(X_lap)
    n_total = n_value + n_lap

    K_vv = pairwise_rbf(X_value, X_value, ell) if n_value else np.zeros((0, 0), dtype=float)
    K_vl = pairwise_operator_kernel(X_value, X_lap, ell) if (n_value and n_lap) else np.zeros((n_value, n_lap), dtype=float)
    K_ll = pairwise_operator_operator_kernel(X_lap, X_lap, ell) if n_lap else np.zeros((0, 0), dtype=float)

    K_eval_v = pairwise_rbf(grid_points, X_value, ell) if n_value else np.zeros((len(grid_points), 0), dtype=float)
    K_eval_l = pairwise_operator_kernel(X_lap, grid_points, ell).T if n_lap else np.zeros((len(grid_points), 0), dtype=float)

    models = []
    for lamb in lambdas:
        for gamma in gammas:
            L = np.block([
                [K_vv / n_value, np.sqrt(gamma) * K_vl / np.sqrt(n_value * n_lap)],
                [np.sqrt(gamma) * K_vl.T / np.sqrt(n_value * n_lap), gamma * K_ll / n_lap],
            ])
            Y = np.concatenate([y_value / np.sqrt(n_value), np.sqrt(gamma) * y_lap / np.sqrt(n_lap)])
            
            
            S_adj = np.block([K_eval_v / np.sqrt(n_value), np.sqrt(gamma) * K_eval_l / np.sqrt(n_lap)])

            L_lambda = L + lamb * np.eye(n_total if n_total else L.shape[0])
            # inv_L_lambda = solve_inversion_problem(L_lambda, np.eye(L_lambda.shape[0]))
            inv_L_lambda = np.linalg.lstsq(L_lambda, np.eye(L_lambda.shape[0]), rcond=None)[0]
            coeffs = inv_L_lambda @ Y
            y_pred = S_adj @ coeffs
            y_true = target_fn(grid_points)
            rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
            rkhs_norm = np.sqrt(coeffs @ L @ coeffs)
            sigma = uncertainty_estimate_3_physics_informed(
                rkhs_norm,
                1,  # k_xx is 1 for the RBF kernel on the diagonal
                K_eval_v.T,
                K_eval_l.T,
                inv_L_lambda,
                n_value,
                n_lap,
                gamma
            )

            models.append({
                "lambda": lamb,
                "gamma": gamma,
                "coeffs": coeffs,
                "y_pred": y_pred,
                "rmse": rmse,
                "rkhs_norm": rkhs_norm,
                "sigma": sigma,
                "inverse_L_lambda": inv_L_lambda,
                "L": L,
                "S_adj": S_adj,
                "K_vv": K_vv,
                "K_vl": K_vl,
                "K_ll": K_ll,
                "K_eval_v": K_eval_v,
                "K_eval_l": K_eval_l,
                "n_value": n_value,
                "n_lap": n_lap,
            })

    return models, {"K_vv": K_vv, "K_vl": K_vl, "K_ll": K_ll, "K_eval_v": K_eval_v, "K_eval_l": K_eval_l}
