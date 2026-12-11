"""
Selection utilities for active learning using uncertainty estimates.

Provides functions to select new input points based on uncertainty maps
computed on a fixed evaluation grid `x_eval`.

Two selection strategies are implemented:
- `global_top_b`: choose top-b points with highest uncertainty excluding
  points too close to existing data.
- `interval_maxima_top_b`: split the domain by current data `X_existing` and
  pick interval maxima, then take the top-b among those maxima.

Also provides `active_learning_simple`, a helper that runs a simple
active-learning loop using the exact KRR and uncertainty computations from
the notebooks. It keeps the original formulas and outputs so downstream
plotting remains unchanged.
"""

from typing import Tuple, List
import numpy as np
from tqdm import tqdm
from .solver import solve_inversion_problem
from .uncertainty import uncertainty_estimate_1_simple, uncertainty_estimate_3_simple
from .kernel import rbf_kernel


def _is_far_from_existing(x_val: float, X_existing: np.ndarray, min_distance: float) -> bool:
    return np.all(np.abs(X_existing - x_val) > min_distance)


def global_top_b(x_eval: np.ndarray, sigma: np.ndarray, X_existing: np.ndarray,
                 b: int = 1, min_distance: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Select the top-b points globally by uncertainty, excluding existing points.

    Returns (selected_x, indices_in_x_eval).
    """
    x_eval = np.asarray(x_eval)
    sigma = np.asarray(sigma)
    X_existing = np.asarray(X_existing)

    # Mask out indices too close to existing X
    mask = np.array([_is_far_from_existing(xi, X_existing, min_distance) for xi in x_eval])
    if not np.any(mask):
        return np.array([]), np.array([], dtype=int)

    # Consider only allowed indices
    allowed_idx = np.where(mask)[0]
    allowed_sigma = sigma[allowed_idx]

    # Pick top-b among allowed
    order = np.argsort(-allowed_sigma)
    pick_idx = allowed_idx[order[:b]]
    return x_eval[pick_idx], pick_idx


def interval_maxima_top_b(x_eval: np.ndarray, sigma: np.ndarray, X_existing: np.ndarray,
                          b: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Split domain by existing X and select interval maxima.

    For sorted X_existing = [x0 < x1 < ...], intervals are:
    (-inf, x0], (x0, x1], ..., (x_{k-1}, +inf)

    The maximum uncertainty point in each interval is identified; then the
    top-b among these maxima are returned.

    Returns (selected_x, indices_in_x_eval).
    """
    x_eval = np.asarray(x_eval)
    sigma = np.asarray(sigma)
    X_existing = np.asarray(X_existing)

    # If no existing points, fallback to global selection
    if len(X_existing) == 0:
        return global_top_b(x_eval, sigma, X_existing, b=b)

    # Sort existing X
    Xs = np.sort(X_existing)

    # Assign each evaluation point to interval index
    # intervals: 0 -> (-inf, Xs[0]], 1 -> (Xs[0], Xs[1]], ..., k -> (Xs[-1], +inf)
    idx_interval = np.searchsorted(Xs, x_eval, side='right')

    candidates = []  # list of tuples (sigma, x_val, idx)
    for interval in np.unique(idx_interval):
        indices = np.where(idx_interval == interval)[0]
        if indices.size == 0:
            continue
        # choose the point with max sigma in this interval
        local_idx = indices[np.argmax(sigma[indices])]
        candidates.append((sigma[local_idx], x_eval[local_idx], local_idx))

    if len(candidates) == 0:
        return np.array([]), np.array([], dtype=int)

    # Sort candidates by sigma desc and pick top b
    candidates.sort(key=lambda t: -t[0])
    picked = candidates[:b]
    picked_x = np.array([t[1] for t in picked])
    picked_idx = np.array([t[2] for t in picked], dtype=int)
    return picked_x, picked_idx


def active_learning_simple(X_init: np.ndarray,
                           y_init: np.ndarray,
                           x_eval: np.ndarray,
                           f_true,
                           ell: float = 0.2,
                           lamb: float = 1e-3,
                           b: int = 1,
                           n_steps: int = 5,
                           strategy: str = 'global'):
    """Run a simple active-learning loop using the notebook's KRR formulas.

    Parameters
    ----------
    X_init, y_init : arrays
        Initial training data points and values.
    x_eval : array
        Evaluation grid where uncertainties are computed.
    f_true : callable
        Ground-truth function to evaluate newly selected points.
    ell : float
        Kernel lengthscale.
    lamb : float
        Regularization parameter used for the KRR solver each iteration.
    b : int
        Number of points to select per iteration.
    n_steps : int
        Number of selection iterations.
    strategy : {'global', 'interval'}
        Selection strategy: 'global' uses `global_top_b`, 'interval' uses
        `interval_maxima_top_b`.

    Returns
    -------
    history : dict
        Contains lists per iteration: 
        'X', 'Y', # lists of training data after each iteration,
        'y_pred', # list of predictions on x_eval after each iteration,
        'sigma', # list of uncertainty estimates on x_eval after each iteration,
        'rmse', 
        'max_sigma'
    """
    X = np.asarray(X_init).tolist()
    y = np.asarray(y_init).tolist()
    x_eval = np.asarray(x_eval)

    history = {
        'X': [],
        'Y': [],
        'y_pred': [],
        'rmse': [],
        'sigma': [],
        'max_sigma': [],
        'selected_points': []
    }

    for step in tqdm(range(n_steps), desc="Active Learning Steps"):
        # Build kernel matrices as in notebook
        n = len(X)
        k_XX = np.array([[rbf_kernel(p1, p2, ell) for p2 in X] for p1 in X])
        k_xX = np.array([[rbf_kernel(p1, p2, ell) for p2 in X] for p1 in x_eval])
        L = k_XX / n

        L_lambda = L + lamb * np.eye(n)
        inv_L_lambda = solve_inversion_problem(L_lambda, np.eye(n))

        y_arr = np.asarray(y)
        alpha = inv_L_lambda @ y_arr
        y_pred = (k_xX @ alpha) / n
        
        rkhs_norm =  np.sqrt(alpha @ k_XX @ alpha) / n

        # uncertainty
        # For the RBF kernel, k(x, x) = 1 for every x.
        sigma = uncertainty_estimate_3_simple(
            norm_u_star=rkhs_norm,
            k_xx=1.0,
            k_xX=k_xX,
            L_lambda_inv=inv_L_lambda,
            n=n,
        )

        # pick points
        if strategy == 'interval':
            sel_x, sel_idx = interval_maxima_top_b(x_eval, sigma, np.asarray(X), b=b)
        else:
            sel_x, sel_idx = global_top_b(x_eval, sigma, np.asarray(X), b=b)

        # evaluate true function at selected points and append
        sel_x = np.asarray(sel_x)
        if sel_x.size == 0:
            break
        sel_y = np.asarray([f_true(xi) for xi in sel_x])
        for xi, yi in zip(sel_x.tolist(), sel_y.tolist()):
            X.append(xi)
            y.append(yi)

        # record history
        history['X'].append(np.asarray(X).copy())
        history['Y'].append(np.asarray(y).copy())
        history['rmse'].append(np.sqrt(np.mean((y_pred - np.asarray([f_true(xx) for xx in x_eval])) ** 2)))
        history['y_pred'].append(y_pred.copy())
        history['sigma'].append(sigma.copy())
        history['max_sigma'].append(np.max(sigma))
        history['selected_points'].append(sel_x)

    return history
