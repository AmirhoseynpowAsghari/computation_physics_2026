"""Reusable 2D Ising Monte Carlo code (Metropolis, Wolff, Swendsen-Wang).

Physics conventions follow the companion notebook:
J = k_B = 1, square lattice, periodic boundaries, N = L*L, H = -sum_<ij> s_i s_j.
"""
from .core import (
    TC,
    NAMES,
    SEED,
    neighbors,
    energy,
    metropolis,
    wolff,
    swendsen_wang,
    seed_rng,
    simulate,
    simulate_detailed,
    equilibrate,
    run_updates,
    make_state,
    method_index,
    trajectory,
)

__all__ = [
    "TC", "NAMES", "SEED", "neighbors", "energy", "metropolis", "wolff",
    "swendsen_wang", "seed_rng", "simulate", "simulate_detailed",
    "equilibrate", "run_updates", "make_state", "method_index", "trajectory",
]
