"""
RGC: 4D hypercubic Ising model — graduate computational physics project.

Reuses the sampling, Numba kernels, and Sokal autocorrelation utilities from the
parent ``ising`` package (2D Ising codebase) and extends them to D = 4.

References
----------
Lundow & Markström, "The critical behaviour of the Ising model on the
4-dimensional lattice", arXiv:1202.3031 (2012).
  K_c = J/(k_B T_c) = 0.1496947 +/- 5e-7  =>  T_c ~ 6.68026

Upper critical dimension d_c = 4, mean-field exponents:
  nu = 0.50,  beta = 0.50,  gamma = 1.0

Directory layout
----------------
src/     — Numba-accelerated 4D kernels + simulation runners + analysis
data/    — saved .npz / .csv outputs so figures regenerate without re-running
figures/ — 300 DPI publication-quality PNGs (+ PDFs)
REPORT.md — graduate-level technical report
"""

from .core4d import (
    neighbors4d,
    energy4d,
    metropolis4d,
    wolff4d,
    seed_rng,
)
from .simulate4d import (
    run_wolff_sweep,
    run_metropolis_sweep,
    run_tau_series,
    run_phase1,
    run_phase2,
    run_phase3,
)
from .analysis4d import (
    binder_cumulant,
    fss_scaling_vars,
    specific_heat,
    fit_log_divergence,
    fit_bounded_convergence,
    bootstrap_tau_fit,
    fss_collapse,
)
from .plot4d import (
    plot_binder,
    plot_mag_susc,
    plot_fss_collapse,
    plot_specific_heat,
    plot_tau_scaling,
    make_all_figures,
)

__all__ = [
    # core kernels
    "neighbors4d", "energy4d", "metropolis4d", "wolff4d", "seed_rng",
    # simulation runners
    "run_wolff_sweep", "run_metropolis_sweep", "run_tau_series",
    "run_phase1", "run_phase2", "run_phase3",
    # analysis
    "binder_cumulant", "fss_scaling_vars", "specific_heat",
    "fit_log_divergence", "fit_bounded_convergence",
    "bootstrap_tau_fit", "fss_collapse",
    # figures
    "plot_binder", "plot_mag_susc", "plot_fss_collapse",
    "plot_specific_heat", "plot_tau_scaling", "make_all_figures",
]
