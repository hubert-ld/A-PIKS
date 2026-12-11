"""
Uncertainty estimation for Kernel Ridge Regression predictions.

This module provides methods for computing uncertainty bounds on KRR predictions
based on the RKHS theory and regularization analysis.
"""

import numpy as np


def uncertainty_estimate_1_simple(alpha: np.ndarray, inverse_L_lambda: np.ndarray, 
                                   k_xX: np.ndarray, lambda_reg: float) -> np.ndarray:
    """
    Uncertainty estimate for simple KRR using first method.
    
    Estimates uncertainty through: σ₁(x) = λ * |⟨ũ, L̃⁻¹ Kₓ ⟩|
    
    where ũ is the estimated solution and L̃ is the data-dependent operator.
    This is the most direct uncertainty estimate based on the learned function.
    
    Parameters
    ----------
    alpha : np.ndarray
        Coefficient vector from KRR solution of shape (n,).
    inverse_L_lambda : np.ndarray
        Inverse of regularized data operator (L̃ᵢ + λI)⁻¹ of shape (n, n).
    k_xX : np.ndarray
        Kernel matrix between evaluation points and training data of shape (m, n).
    lambda_reg : float
        Regularization parameter λ.
        
    Returns
    -------
    np.ndarray
        Uncertainty estimates at evaluation points of shape (m,).
        
    Theory
    ------
    Based on:
    |û_λ(x) - u*(x)| ≤ λ |⟨u*, T̃ᵢ⁻¹ Kₓ ⟩| ≈ λ |⟨û_λ, L̃ᵢ⁻¹ Kₓ ⟩|
    
    where T̃ᵢ⁻¹ ̃S_n = ̃S_n* L̃ᵢ⁻¹ (push-through property).
    
    Examples
    --------
    >>> alpha = np.array([0.1, 0.2])
    >>> inv_L = np.eye(2) * 0.5
    >>> k_xX = np.array([[0.9, 0.1], [0.7, 0.3]])
    >>> sigma = uncertainty_estimate_1_simple(alpha, inv_L, k_xX, lambda_reg=0.01)
    >>> sigma.shape
    (2,)
    """
    right = inverse_L_lambda @ k_xX.T
    prod = alpha @ right
    return lambda_reg * np.abs(prod)


def uncertainty_estimate_3_simple(norm_u_star: float, k_xx: np.ndarray, k_xX: np.ndarray, L_lambda_inv: np.ndarray, n: int) -> np.ndarray:
    """
    Uncertainty estimate for simple KRR using third method.
    
    Estimates uncertainty through: σ3(x) = sqrt(λ) * |u*| * ||T⁻¹/² Kₓ||_H
    
    
    Parameters
    ----------
    norm_u_star : float
        RKHS norm used as a (possibly loose) upper bound on the unknown true
        solution norm ``||u*||_H``. In the notebooks this is often taken as the
        fitted RKHS norm.
    k_xx : float or array-like
        Kernel diagonal term ``k(x, x)``. For the RBF kernel this is always 1.
        You may pass a scalar (recommended) or a vector of shape (m,).
    k_xX : np.ndarray
        Kernel matrix between evaluation points and training points, shape
        (m, n).
    L_lambda_inv : np.ndarray
        Inverse of the regularized operator ``(L + lambda * I)^-1``, shape
        (n, n).
    n : int
        Number of training points.

    Returns
    -------
    np.ndarray
        Uncertainty estimate at each evaluation point, shape (m,).
    """
    # We could do that more properly with an einstein summation but we want to keep simple parameters here
    right = (k_xX @ L_lambda_inv @ k_xX.T).diagonal() / n # We want the same x for k_(x, X) and k_(X, x)
    # print(right.shape)
    # print(np.max(right))
    return norm_u_star * np.sqrt(k_xx - right)





def uncertainty_estimate_1_physics_informed(alphabeta: np.ndarray, inverse_L_lambda: np.ndarray,
                                            k_xX: np.ndarray, k_xDZ: np.ndarray, 
                                            lambda_reg: float, gamma: float) -> np.ndarray:
    """
    Uncertainty estimate for physics-informed KRR using first method.
    
    Extends the basic uncertainty estimate to include physics-informed constraints.
    Estimates uncertainty through: σ₁(x) = λ * |⟨ũ, L̃ᵢ⁻¹ (Kₓ, √γ J_z) ⟩|
    
    Parameters
    ----------
    alphabeta : np.ndarray
        Combined coefficient vector [α, β] from physics-informed KRR solution.
        Shape (n + m,).
    inverse_L_lambda : np.ndarray
        Inverse of regularized physics-informed operator of shape (n+m, n+m).
    k_xX : np.ndarray
        Kernel matrix for function values at evaluation points, shape (len(x), n).
    k_xDZ : np.ndarray
        Derivative kernel matrix at evaluation points, shape (len(x), m).
    lambda_reg : float
        Regularization parameter λ.
    gamma : float
        Physics-informed weighting parameter γ.
        
    Returns
    -------
    np.ndarray
        Uncertainty estimates at evaluation points.
        
    Theory
    ------
    Extends the sampling operator formalism to include derivative constraints:
    
    |û_λ(x) - u*(x)| ≤ λ |⟨û_λ, T̃ᵢ⁻¹ Kₓ ⟩|
    
    where T̃ᵢ now includes both function value and derivative terms, weighted by γ.
    
    Examples
    --------
    >>> alphabeta = np.array([0.1, 0.2, 0.15])
    >>> inv_L = np.eye(3) * 0.5
    >>> k_xX = np.array([[0.9, 0.1, 0.05]])
    >>> k_xDZ = np.array([[0.1, 0.2]])
    >>> sigma = uncertainty_estimate_1_physics_informed(alphabeta, inv_L, k_xX, k_xDZ, 0.01, 0.5)
    >>> sigma.shape
    (1,)
    """
    KJ = np.block([[k_xX], [np.sqrt(gamma) * k_xDZ]])
    
    # Apply the inverse operator
    right = inverse_L_lambda @ KJ
    
    # Compute the inner product with the solution coefficients
    prod = alphabeta @ right
    
    return lambda_reg * np.abs(prod)


def uncertainty_estimate_3_physics_informed(norm_u_star: float, k_xx: np.ndarray, k_xX: np.ndarray, k_xDZ: np.ndarray, L_lambda_inv: np.ndarray, n: int, m: int, gamma: float) -> np.ndarray:
    """
    Uncertainty estimate for physics-informed KRR using third method.
    
    Extends the RKHS norm-based uncertainty estimate to include physics-informed constraints.
    Estimates uncertainty through: σ₃(x) = sqrt(λ) * |u*| * ||T⁻¹/² (Kₓ, √γ J_z)||_H
    
    Parameters
    ----------
    norm_u_star : float
        RKHS norm of the true solution u*.
    k_xx : np.ndarray
        Kernel value at evaluation points, shape (len(x),).
    k_xX : np.ndarray
        Kernel matrix for function values at evaluation points, shape (len(x), n).  
    k_xDZ : np.ndarray
        Derivative kernel matrix at evaluation points, shape (len(x), m).   
    L_lambda_inv : np.ndarray
        Inverse of regularized physics-informed operator of shape (n+m, n+m).   
    n : int
        Number of training data points.
    m : int
        Number of derivative constraints.
    gamma : float
        Physics-informed weighting parameter.
        
    Returns
    -------
    np.ndarray
        Uncertainty estimates at evaluation points.
        
    Theory
    ------
    Extends the sampling operator formalism to include derivative constraints:
    
    |û_λ(x) - u*(x)| ≤ λ |⟨û_λ, T̃ᵢ⁻¹ Kₓ ⟩|
    
    where T̃ᵢ now includes both function value and derivative terms, weighted by γ.
    
    Examples
    --------
    >>> norm_u_star = 1.0
    >>> k_xx = np.array([0.9])
    >>> k_xX = np.array([[0.9, 0.1, 0.05]])
    >>> k_xDZ = np.array([[0.1, 0.2]])
    >>> L_lambda_inv = np.eye(3) * 0.5
    >>> sigma = uncertainty_estimate_3_physics_informed(norm_u_star, k_xx, k_xX, k_xDZ, L_lambda_inv, 3, 2, 0.5)
    >>> sigma.shape
    (1,)
    """
    # Uncertainty 3 - calculation
    k_block = np.block([k_xX.T/np.sqrt(n), np.sqrt(gamma) * k_xDZ.T/np.sqrt(m)]).T

    return  norm_u_star * np.sqrt(k_xx - (k_block.T @ L_lambda_inv @ k_block).diagonal())
