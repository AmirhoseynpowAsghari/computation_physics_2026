"""Analysis helpers: power-law fits with bootstrap errors, timing formulas,
figure conventions (PLAN.md section 3)."""

import json
import os

import numpy as np

# Project-wide colour convention (task): Metropolis blue, Wolff orange,
# Swendsen-Wang green, Tc grey dashed.
COLORS = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}
TC_COLOR = "0.5"


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    """Large, projector-readable axes with light grid."""
    ax.grid(True, alpha=.22)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=14)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14)
    if title:
        ax.set_title(title, fontsize=15)
    ax.tick_params(labelsize=12)
    return ax


def save_figure(fig, outdir, name, dpi=220):
    """Save as PNG (dpi >= 200) and PDF; returns the png path."""
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"{name}.png")
    pdf = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png


def bootstrap_z_fit(Ls, tau_by_rep, n_boot=2000, seed=12345):
    """Fit tau = A * L^z by bootstrap over independent repetitions.

    Parameters
    ----------
    Ls : (n_L,) lattice sizes
    tau_by_rep : (n_reps, n_L) matrix of tau values (same reps across L,
        rows are independent repetitions; NaN rows are dropped per column)

    Returns
    -------
    dict with z_mean, z_std, z_p16, z_p84, n_boot, and the mean-tau fit
    ``z_point`` used for the plotted line.
    """
    Ls = np.asarray(Ls, dtype=float)
    tau_by_rep = np.asarray(tau_by_rep, dtype=float)
    n_reps, n_L = tau_by_rep.shape
    if n_L != len(Ls):
        raise ValueError("shape mismatch between Ls and tau_by_rep")

    def _fit(tau_mean):
        good = np.isfinite(tau_mean) & (tau_mean > 0)
        if good.sum() < 3:
            return np.nan
        z, _ = np.polyfit(np.log(Ls[good]), np.log(tau_mean[good]), 1)
        return z

    z_point = _fit(np.nanmean(tau_by_rep, axis=0))
    rng = np.random.default_rng(seed)
    zs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_reps, size=n_reps)
        tau_boot = np.nanmean(tau_by_rep[idx, :], axis=0)
        zs.append(_fit(tau_boot))
    zs = np.asarray(zs)
    zs = zs[np.isfinite(zs)]
    if zs.size < n_boot // 2:
        raise RuntimeError("bootstrap fits failed: too few valid resamples")
    return {
        "z_point": float(z_point),
        "z_mean": float(zs.mean()),
        "z_std": float(zs.std(ddof=1)),
        "z_p16": float(np.percentile(zs, 16)),
        "z_p84": float(np.percentile(zs, 84)),
        "n_boot": int(zs.size),
        "n_reps": int(n_reps),
        "Ls": Ls.tolist(),
    }


def time_to_target_error(tau, var, target_se, time_per_update):
    """Wall time needed to estimate <O> with standard error ``target_se``.

    sigma = sqrt(2 * tau * Var(O) / N)  =>  N = 2 * tau * Var / se^2
    time  = N * time_per_update          (native updates of that algorithm)
    """
    n_samples = 2.0 * tau * var / target_se ** 2
    return {"n_samples": n_samples, "seconds": n_samples * time_per_update}


def peak_temperature(temps, values):
    """Grid temperature of the maximum (finite-size peak, NOT assumed = Tc)."""
    temps = np.asarray(temps, dtype=float)
    values = np.asarray(values, dtype=float)
    good = np.isfinite(values)
    if not good.any():
        return float("nan")
    idx = np.nanargmax(np.where(good, values, -np.inf))
    return float(temps[idx])


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
