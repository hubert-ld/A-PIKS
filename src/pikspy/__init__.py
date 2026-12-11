"""Physics-informed kernel sampling (PIKS): kernel ridge regression,
physics-informed KRR, and the two-phase greedy active-learning algorithm.

The repository is notebook-first; the goal of :mod:`pikspy` is to expose the
same numerical formulas in importable Python functions so the tutorial can be
scripted and reused.

Most users will either:

- import low-level building blocks from :mod:`pikspy.kernel`,
  :mod:`pikspy.solver`, :mod:`pikspy.uncertainty`
- call the higher-level convenience functions in :mod:`pikspy.model`
  (1D) and :mod:`pikspy.twod` (2D)
- or use the efficient two-phase greedy PIKS engine in :mod:`pikspy.greedy`.
"""

__version__ = "0.1.0"

# Import kernel functions
from .kernel import (
    rbf_kernel, rbf_d1, rbf_d2, rbf_d12,
    rbf_kernel_matrix, rbf_d1_matrix, rbf_d2_matrix, rbf_d12_matrix,
    matern_torus_kernel_matrix, matern_torus_d2_matrix, matern_torus_d22_matrix,
    matern_torus2d_kernel_matrix, matern_torus2d_d2_matrix, matern_torus2d_d22_matrix,
)

# Import synthetic functions
from .synthetic import f, u_star, u_star_prime

# Import solvers
from .solver import solve_inversion_problem

# Import uncertainty estimation
from .uncertainty import (
    uncertainty_estimate_1_simple,
    uncertainty_estimate_3_simple,
    uncertainty_estimate_1_physics_informed,
    uncertainty_estimate_3_physics_informed
)

# High-level model helpers
from .model import (
    get_best_krr_fit,
    get_best_pi_fit,
)
__all__ = [
    # Kernel functions
    'rbf_kernel',
    'rbf_d1',
    'rbf_d2',
    'rbf_d12',
    'rbf_kernel_matrix',
    'rbf_d1_matrix',
    'rbf_d2_matrix',
    'rbf_d12_matrix',
    'matern_torus_kernel_matrix',
    'matern_torus_d2_matrix',
    'matern_torus_d22_matrix',
    'matern_torus2d_kernel_matrix',
    'matern_torus2d_d2_matrix',
    'matern_torus2d_d22_matrix',
    # Synthetic functions
    'f',
    'u_star',
    'u_star_prime',
    # Solver
    'solve_inversion_problem',
    # Uncertainty
    'uncertainty_estimate_1_simple',
    'uncertainty_estimate_3_simple',
    'uncertainty_estimate_1_physics_informed',
    'uncertainty_estimate_3_physics_informed',
    # Model helpers
    'get_best_krr_fit',
    'get_best_pi_fit',
]

# Selection / active learning
from .selection import (
    global_top_b,
    interval_maxima_top_b,
    active_learning_simple,
)

# 2D diffusion helpers
from .twod import (
    harmonic_solution,
    boundary_condition,
    sin_product_solution,
    laplacian_sin_product,
    make_evaluation_grid,
    sample_square_boundary,
    sample_square_interior,
    sample_square_boundary_values,
    sample_square_interior_values,
    pairwise_rbf,
    pairwise_operator_kernel,
    pairwise_operator_operator_kernel,
    train_standard_krr_2d,
    train_pi_krr_2d,
)

__all__.extend([
    'global_top_b',
    'interval_maxima_top_b',
    'active_learning_simple',
    # 2D helpers
    'harmonic_solution',
    'boundary_condition',
    'sin_product_solution',
    'laplacian_sin_product',
    'make_evaluation_grid',
    'sample_square_boundary',
    'sample_square_interior',
    'sample_square_boundary_values',
    'sample_square_interior_values',
    'pairwise_rbf',
    'pairwise_operator_kernel',
    'pairwise_operator_operator_kernel',
    'train_standard_krr_2d',
    'train_pi_krr_2d',
])

# Efficient greedy PIKS acquisition (implementation appendix of the paper)
from .greedy import (
    GreedyResult,
    greedy_piks,
    bordered_inverse_update,
    variance_downdate,
    quadratic_form_sigma2,
    make_pool_kernel,
    make_cross_block,
)

__all__.extend([
    'GreedyResult',
    'greedy_piks',
    'bordered_inverse_update',
    'variance_downdate',
    'quadratic_form_sigma2',
    'make_pool_kernel',
    'make_cross_block',
])
