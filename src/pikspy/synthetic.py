"""
Synthetic/True functions for testing and validation.

This module contains the ground truth functions used in KRR experiments
for both simple and physics-informed scenarios.
"""

import numpy as np


def f(x: np.ndarray) -> np.ndarray:
    """
    Simple synthetic function: sine wave.
    
    Computes: f(x) = sin(2π * x)
    
    This is the default target function for simple KRR experiments.
    
    Parameters
    ----------
    x : np.ndarray
        Input point(s).
        
    Returns
    -------
    np.ndarray
        Function value(s) at the given point(s).
        
    Examples
    --------
    >>> f(0.0)
    0.0
    >>> f(0.25)
    1.0
    """
    return np.sin(2 * np.pi * x)


def u_star(x: np.ndarray) -> np.ndarray:
    """
    True function for physics-informed KRR: sine wave.
    
    Computes: u*(x) = sin(2π * x)
    
    This represents the ground truth function in physics-informed experiments.
    
    Parameters
    ----------
    x : np.ndarray
        Input point(s).
        
    Returns
    -------
    np.ndarray
        Function value(s) at the given point(s).
        
    Examples
    --------
    >>> u_star(0.0)
    0.0
    >>> u_star(0.25)
    1.0
    """
    return np.sin(2 * np.pi * x)


def u_star_prime(x: np.ndarray) -> np.ndarray:
    """
    Derivative of the true function: cosine wave.
    
    Computes: du*/dx = 2π * cos(2π * x)
    
    This derivative constraint is incorporated in physics-informed KRR
    to guide the model towards solutions that respect known physics.
    
    Parameters
    ----------
    x : np.ndarray
        Input point(s).
        
    Returns
    -------
    np.ndarray
        Derivative value(s) at the given point(s).
        
    Examples
    --------
    >>> u_star_prime(0.0)
    6.283185307179586
    >>> np.isclose(u_star_prime(0.25), 0.0)
    True
    """
    return 2 * np.pi * np.cos(2 * np.pi * x)
