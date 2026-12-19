"""2D Ising Monte Carlo: core kernels, sampling, and analysis helpers.

Code is extracted from ``MCMC_Ising_Algorithmic_Overlaps.ipynb`` (the notebook
stays self-contained) with the fixes required by PLAN.md:

* F1  effective sample size  N_eff = N_samples / (2 * tau_int)
* F2  one spin overlap definition for all three methods, Wolff cluster
      overlap kept as a separate output (``UC``)
* F3  autocorrelation times are measured from E and |m|, never signed m
* F4  Wolff times are reported in sweep-equivalents (tau * <K>)
* F5  automatic Sokal windowing (c ~ 5) plus a warning when the run is
      shorter than ~1000 * tau
"""

from .core import (
    neighbors,
    energy,
    metropolis,
    wolff,
    swendsen_wang,
    seed_rng,
)
from .sampling import (
    METHOD_NAMES,
    METHOD_IDS,
    simulate,
    record_series,
    acf,
    tau_int,
    measure_tau,
    n_eff,
    sweep_equiv_tau,
)
from .analysis import (
    bootstrap_z_fit,
    time_to_target_error,
    peak_temperature,
    save_figure,
    COLORS,
    TC_COLOR,
    style_axis,
)
from .metadata import collect_metadata

__all__ = [
    "neighbors", "energy", "metropolis", "wolff", "swendsen_wang", "seed_rng",
    "METHOD_NAMES", "METHOD_IDS", "simulate", "record_series", "acf",
    "tau_int", "measure_tau", "n_eff", "sweep_equiv_tau",
    "bootstrap_z_fit", "time_to_target_error", "peak_temperature",
    "save_figure", "COLORS", "TC_COLOR", "style_axis", "collect_metadata",
]
