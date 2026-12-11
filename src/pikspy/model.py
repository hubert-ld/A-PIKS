"""
High-level model helpers for training and evaluating KRR models.

This module implements the exact algorithms used in the notebooks for:
- training simple KRR across a grid of `lambda` values
- training physics-informed KRR across grids of `lambda` and `gamma`

These functions keep the same numerical formulas and outputs as in the
original notebooks so that doWnstream analysis and plotting remains identical.
"""

import numpy as np
from .kernel import rbf_kernel, rbf_d2, rbf_d12
from .solver import solve_inversion_problem
from .synthetic import f as _default_f
from .uncertainty import uncertainty_estimate_1_simple, uncertainty_estimate_3_simple, uncertainty_estimate_1_physics_informed, uncertainty_estimate_3_physics_informed


def kernel_blocks_krr(x, X, ell):
    k_XX = np.array([[rbf_kernel(p1, p2, ell) for p1 in X] for p2 in X])

    k_xX = np.array([[rbf_kernel(p1, p2, ell) for p1 in x] for p2 in X])

    k_xx = 1 # 1 because k(p,p) = 1 for RBF kernel
    
    return k_XX, k_xX, k_xx

def kernel_blocks_pi(x, X, Z, ell):
    k_XX = np.array([[rbf_kernel(p1, p2, ell) for p1 in X] for p2 in X])
    k_XDZ = np.array([[rbf_d2(p1, p2, ell) for p1 in X] for p2 in Z])
    k_DZDZ = np.array([[rbf_d12(p1, p2, ell) for p1 in Z] for p2 in Z])

    k_xX = np.array([[rbf_kernel(p1, p2, ell) for p1 in x] for p2 in X])
    k_xDZ = np.array([[rbf_d2(p1, p2, ell) for p1 in x] for p2 in Z])

    k_xx = 1 # 1 because k(p,p) = 1 for RBF kernel
    
    return k_XX, k_XDZ, k_DZDZ, k_xX, k_xDZ, k_xx

def perform_krr(x, y, X, Y, lamb, ell):
    nb_samples = len(X)
    KB = kernel_blocks_krr(x, X, ell)
    k_XX, k_xX, k_xx  = KB
    
    L = k_XX / nb_samples
    
    L_lambda = L + lamb * np.eye(nb_samples)
    inv_L_lambda = solve_inversion_problem(L_lambda, np.eye(nb_samples))
    # print(f"Shape of L_lambda: {L_lambda.shape}, shape of inv_L_lambda: {inv_L_lambda.shape}")
    # print(f"Shape of k_xX: {k_xX.shape}, shape of Y: {Y.shape}")
    alpha = inv_L_lambda @ Y
    # print(f"Shape of alpha: {alpha.shape}")
    y_pred = (k_xX.T @ alpha) / nb_samples
    rmse = np.sqrt(np.mean((y_pred - y)**2))
    
    return {
        'n': nb_samples,
        'lambda': lamb,
        'ell': ell,
        'alpha': alpha,
        'y_pred': y_pred,
        'rmse': rmse,
        'rkhs_norm': np.sqrt(alpha @ k_XX @ alpha) / nb_samples,
        'inverse_L_lambda': inv_L_lambda, 
        'k_xx': k_xx,
        'k_xX': k_xX,
        'k_XX': k_XX
    }

def perform_pi(x, y, X, Y, Z, W, lamb, gamma, ell):
    N, M = len(X), len(Z)
    nb_samples = N + M
    KB = kernel_blocks_pi(x, X, Z, ell)
    k_XX, k_XDZ, k_DZDZ, k_xX, k_xDZ, k_xx  = KB
    
    L = np.block([[k_XX/N, np.sqrt(gamma) * k_XDZ.T/ np.sqrt(N * M)], [np.sqrt(gamma) * k_XDZ/ np.sqrt(N * M), gamma * k_DZDZ/M]]) 
        
    L_lambda = L + lamb * np.eye(nb_samples)
    inv_L_lambda = np.linalg.lstsq(L_lambda, np.eye(nb_samples), rcond=None)[0]
    
    hatY = np.concatenate([Y / np.sqrt(N), np.sqrt(gamma) * W / np.sqrt(M)])
    alphabeta = inv_L_lambda @ hatY # alpha, beta
    
    alpha, beta = alphabeta[:N], alphabeta[N:]
    
    S_adj = np.block([k_xX.T/np.sqrt(N), np.sqrt(gamma) * k_xDZ.T/np.sqrt(M)])
    y_pred = S_adj @ alphabeta
    rmse = np.sqrt(np.mean((y_pred - y)**2))
    
    rkhs_norm = np.sqrt(alphabeta @ L @ alphabeta)
    
    return {
        'n': N, 
        'm' : M,
        'lambda': lamb,
        'gamma': gamma,
        'ell': ell,
        'alphabeta': alphabeta,
        'alpha': alpha,
        'beta' : beta,
        'y_pred': y_pred,
        'rmse': rmse,
        'inverse_L_lambda': inv_L_lambda,
        'rkhs_norm': rkhs_norm, 
        'k_xx': k_xx,
        'k_xX': k_xX,
        'k_xDZ': k_xDZ,
        'k_XX': k_XX,
        'k_XDZ': k_XDZ,
        'k_DZDZ': k_DZDZ
    }
    
def get_best_krr_fit(x, y, X, Y, lambdas, ells, norm_u_star=None):
    results_krr = []
    for lamb in lambdas:
        for ell in ells: # Just to have the same format as for PI regression, Where We also vary gamma
            result = perform_krr(x, y, X, Y, lamb, ell)
            results_krr.append(result)
    best_result_krr = min(results_krr, key=lambda r: r['rmse'])
    # We compute the uncertainty only for the best model 
    sigma_1 = uncertainty_estimate_1_simple(
        best_result_krr['alpha'], 
        best_result_krr['inverse_L_lambda'], 
        best_result_krr['k_xX'].T, 
        best_result_krr['lambda']
        )
    best_result_krr["sigma1"] = sigma_1 
    
    if norm_u_star is None:
        # print("No norm defined !!!")
        norm_u_star = best_result_krr["rkhs_norm"]
    
    sigma_3 = uncertainty_estimate_3_simple(
        norm_u_star, 
        best_result_krr['k_xx'], 
        best_result_krr['k_xX'].T, 
        best_result_krr['inverse_L_lambda'], 
        best_result_krr['n']
        )
    best_result_krr["sigma3"] = sigma_3 
    return best_result_krr
        
        
def get_best_pi_fit(x, y, X, Y, Z, W, lambdas, gammas, ells, norm_u_star=None):
    results_pi = []
    for lamb in lambdas:
        for gamma in gammas:
            for ell in ells:
                result = perform_pi(x, y, X, Y, Z, W, lamb, gamma, ell)
                results_pi.append(result)
    best_result_pi = min(results_pi, key=lambda r: r['rmse'])
    # We compute the uncertainty only for the best model
    sigma_1 = uncertainty_estimate_1_physics_informed(
        best_result_pi['alphabeta'], 
        best_result_pi['inverse_L_lambda'], 
        best_result_pi['k_xX'], 
        best_result_pi['k_xDZ'], 
        best_result_pi['lambda'], 
        best_result_pi['gamma']
        )
    best_result_pi["sigma1"] = sigma_1 
    
    if norm_u_star is None:
        norm_u_star = best_result_pi["rkhs_norm"]
    
    sigma_3 = uncertainty_estimate_3_physics_informed(
        norm_u_star, 
        best_result_pi['k_xx'],
        best_result_pi['k_xX'],
        best_result_pi['k_xDZ'],  
        best_result_pi['inverse_L_lambda'], 
        best_result_pi['n'], 
        best_result_pi['m'],
        best_result_pi['gamma']
    )
    best_result_pi["sigma3"] = sigma_3
    return best_result_pi

