//! Rust port of the `pikspy` package's greedy-PIKS machinery, scoped to exactly
//! what `scripts/gridsearch_convergence.py` needs (see each module's doc for
//! what was deliberately left out and why).

pub mod cases;
pub mod cli;
pub mod greedy;
pub mod greedy_free;
pub mod kernel;
pub mod rng;
pub mod sweep;
pub mod sweep_free;
pub mod synthetic;
pub mod torus;
pub mod torus2d;
