"""
Solvers for linear systems in Kernel Ridge Regression.

This module provides numerical methods for solving the linear systems
that arise in KRR optimization, including Cholesky decomposition with
fallback strategies.
"""

import numpy as np


def solve_inversion_problem(M: np.ndarray, b: np.ndarray, jitter: float = 1e-12, max_attempts: int = 5) -> np.ndarray:
    """
    Solve the linear system Mx = b using Cholesky decomposition.
    
    Attempts Cholesky decomposition for efficient solving of positive definite
    systems. If the matrix is not positive definite, adds numerical jitter to
    the diagonal and retries. Falls back to least squares if all attempts fail.
    
    Parameters
    ----------
    M : np.ndarray
        Coefficient matrix. Should be symmetric and ideally positive definite.
    b : np.ndarray
        Right-hand side vector or matrix.
    jitter : float, optional
        Initial jitter value to add to diagonal. Default is 1e-12.
        Increased by 10x on each retry attempt.
    max_attempts : int, optional
        Maximum number of Cholesky attempts before falling back to least squares.
        Default is 5.
        
    Returns
    -------
    np.ndarray
        Solution vector x such that M @ x ≈ b.
        
    Notes
    -----
    The jitter strategy helps maintain numerical stability when matrices are
    nearly singular or have small negative eigenvalues due to numerical errors.
    
    Least squares fallback ensures the function always returns a solution,
    though it may not satisfy the linear system exactly.
    
    Examples
    --------
    >>> M = np.array([[2., 1.], [1., 2.]])
    >>> b = np.array([3., 4.])
    >>> x = solve_inversion_problem(M, b)
    >>> np.allclose(M @ x, b)
    True
    """
    for attempt in range(max_attempts):
        try:
            # Attempt Cholesky decomposition
            L = np.linalg.cholesky(M)
            # Solve Ly = b for y
            y = np.linalg.solve(L, b)
            # Solve L^T x = y for x
            x = np.linalg.solve(L.T, y)
            return x
        except np.linalg.LinAlgError:
            # If M is not positive definite, add jitter to the diagonal and retry
            print(f"Matrix not positive definite, adding jitter (attempt {attempt + 1}/{max_attempts})")
            M = M + jitter * np.eye(M.shape[0])
            jitter *= 10  # Increase jitter for the next attempt if needed
    
    # If all attempts fail, fall back to least squares solution
    print("Falling back to least squares solution")
    return np.linalg.lstsq(M, b, rcond=None)[0]
