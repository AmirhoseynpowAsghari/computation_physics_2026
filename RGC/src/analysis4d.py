"""
4D Ising analysis utilities.

Provides:
- Binder cumulant computation (can be re-derived from raw M series)
- FSS scaling variables using mean-field exponents nu=0.50, beta=0.50, gamma=1.0
- Specific heat computation and the two competing fits (log / bounded)
- Bootstrap tau fitting for the dynamical exponent z
- FSS data collapse helper
"""

import numpy as np
from scipy import optimize

# Mean-field critical exponents for D=4 (d_c = 4)
NU_MF = 0.50       # correlation length exponent
BETA_MF = 0.50     # magnetisation exponent
GAMMA_MF = 1.0     # susceptibility exponent
TC = 6.68026       # Lundow & Markström K_c = 0.1496947 -> T_c = 1/K_c


# ---------------------------------------------------------------------------
# Binder cumulant
# ---------------------------------------------------------------------------

def binder_cumulant(M_series):
    """Compute Binder cumulant Q = 1 - <M^4> / (3 <M^2>^2) from |m| samples.

    Parameters
    ----------
    M_series : array of |m| values

    Returns
    -------
    Q : float
    """
    m2 = np.mean(M_series ** 2)
    m4 = np.mean(M_series ** 4)
    if m2 <= 0:
        return np.nan
    return 1.0 - m4 / (3.0 * m2 ** 2)


# ---------------------------------------------------------------------------
# FSS scaling variables (mean-field exponents)
# ---------------------------------------------------------------------------

def fss_scaling_vars(T, L):
    """Return the FSS scaling variable x = (T - Tc) / (T_c * L^{-1/nu}).

    For nu = 0.5, the scaling variable is
        x = (T - Tc) / Tc * L^{1/nu} = (T - Tc) / Tc * L^2

    Parameters
    ----------
    T : float or array  (temperature)
    L : int or array    (linear size)

    Returns
    -------
    x : float or array  (scaling variable)
    """
    return (T - TC) / TC * (L ** (1.0 / NU_MF))


def fss_scaled_mag(m, L):
    """Return m * L^{beta/nu} for FSS collapse of magnetisation.

    With beta=0.5, nu=0.5 => beta/nu = 1, so the scaling is simply m * L.
    """
    return m * (L ** (BETA_MF / NU_MF))


def fss_scaled_susc(chi, L):
    """Return chi * L^{-gamma/nu} for FSS collapse of susceptibility.

    With gamma=1.0, nu=0.5 => gamma/nu = 2, so scaling is chi / L^2.
    """
    return chi / (L ** (GAMMA_MF / NU_MF))


def fss_collapse(T, M, chi, L_values):
    """Prepare data for FSS collapse plots.

    Returns a dict with:
        x      : scaling variable (T-Tc)/Tc * L^2
        y_mag  : m * L        (scaled magnetisation)
        y_susc : chi / L^2    (scaled susceptibility)
        L      : the L values
    for each (T, M, chi) triple at each L.

    Parameters
    ----------
    T : list of arrays, one per L  (temperature grid)
    M : list of arrays, one per L  (mean |m|)
    chi : list of arrays, one per L (susceptibility)
    L_values : list of ints

    Returns
    -------
    dict with keys x, y_mag, y_susc, each a list per L
    """
    x_list = []
    y_mag_list = []
    y_susc_list = []
    for i, L in enumerate(L_values):
        x_list.append(fss_scaling_vars(T[i], L))
        y_mag_list.append(fss_scaled_mag(M[i], L))
        y_susc_list.append(fss_scaled_susc(chi[i], L))
    return {
        "x": x_list,
        "y_mag": y_mag_list,
        "y_susc": y_susc_list,
        "L": L_values,
    }


# ---------------------------------------------------------------------------
# Specific heat
# ---------------------------------------------------------------------------

def specific_heat(E_series, T, L):
    """Compute specific heat per spin C = (N / T^2) * Var(E) from raw E series.

    Parameters
    ----------
    E_series : array of energy-per-spin samples
    T : float  (temperature)
    L : int    (linear size)

    Returns
    -------
    C : float  (specific heat per spin, dimensionless in units of k_B)
    """
    N = L ** 4
    return (N / T ** 2) * np.var(E_series, ddof=1)


def fit_log_divergence(Ls, C_max, C_max_err=None):
    """Fit C_max(L) = a + b * (ln L)^{1/3}.

    This is the logarithmic divergence hypothesis from Lundow & Markström.

    Parameters
    ----------
    Ls : array of L values
    C_max : array of peak specific heat values
    C_max_err : optional array of uncertainties (used for weighted fit)

    Returns
    -------
    dict with a, b, pred (predicted values), chi2, dof
    """
    Ls = np.asarray(Ls, dtype=float)
    C_max = np.asarray(C_max, dtype=float)
    logL = np.log(Ls)
    X = np.column_stack([np.ones_like(Ls), logL ** (1.0 / 3.0)])
    # Use weighted fit only if errors are finite and positive
    use_weights = (C_max_err is not None and
                   np.all(np.isfinite(C_max_err)) and
                   np.all(C_max_err > 0))
    if use_weights:
        w = 1.0 / C_max_err ** 2
        Xw = X * np.sqrt(w)[:, None]
        yw = C_max * np.sqrt(w)
        coeff, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    else:
        coeff, _, _, _ = np.linalg.lstsq(X, C_max, rcond=None)
    pred = X @ coeff
    residuals = C_max - pred
    if use_weights:
        chi2 = np.sum((residuals / C_max_err) ** 2)
    else:
        chi2 = np.sum(residuals ** 2)
    dof = len(Ls) - 2
    return {
        "a": coeff[0],
        "b": coeff[1],
        "pred": pred,
        "chi2": chi2,
        "dof": dof,
        "chi2_dof": chi2 / dof if dof > 0 else np.nan,
    }


def fit_bounded_convergence(Ls, C_max, C_max_err=None):
    """Fit C_max(L) = c0 + c1 * L^{-lambda} by scanning lambda.

    This is the bounded-convergence hypothesis from Lundow & Markström.

    Parameters
    ----------
    Ls : array of L values
    C_max : array of peak specific heat values
    C_max_err : optional array of uncertainties

    Returns
    -------
    dict with c0, c1, lambda, pred, chi2, dof
    """
    Ls = np.asarray(Ls, dtype=float)
    C_max = np.asarray(C_max, dtype=float)
    use_weights = (C_max_err is not None and
                   np.all(np.isfinite(C_max_err)) and
                   np.all(C_max_err > 0))
    best = {"chi2": np.inf}
    for lam in np.linspace(0.05, 2.5, 500):
        X = np.column_stack([np.ones_like(Ls), Ls ** (-lam)])
        if use_weights:
            w = 1.0 / C_max_err ** 2
            Xw = X * np.sqrt(w)[:, None]
            yw = C_max * np.sqrt(w)
            coeff, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
            pred = X @ coeff
            chi2 = np.sum(((C_max - pred) / C_max_err) ** 2)
        else:
            coeff, _, _, _ = np.linalg.lstsq(X, C_max, rcond=None)
            pred = X @ coeff
            chi2 = np.sum((C_max - pred) ** 2)
        if chi2 < best["chi2"]:
            best = {
                "c0": coeff[0],
                "c1": coeff[1],
                "lambda": lam,
                "pred": pred,
                "chi2": chi2,
                "dof": len(Ls) - 2,
            }
    best["chi2_dof"] = best["chi2"] / best["dof"] if best["dof"] > 0 else np.nan
    return best


# ---------------------------------------------------------------------------
# Bootstrap tau fitting (dynamical exponent z)
# ---------------------------------------------------------------------------

def bootstrap_tau_fit(Ls, tau_by_rep, n_boot=2000, seed=12345):
    """Fit tau = A * L^z by bootstrap over independent repetitions.

    Parameters
    ----------
    Ls : (n_L,) lattice sizes
    tau_by_rep : (n_reps, n_L) matrix of tau values (sweep-equivalents)
    n_boot : int, number of bootstrap resamples
    seed : int, RNG seed

    Returns
    -------
    dict with z_mean, z_std, z_p16, z_p84, z_point, n_boot, n_reps
    """
    Ls = np.asarray(Ls, dtype=float)
    tau_by_rep = np.asarray(tau_by_rep, dtype=float)
    n_reps, n_L = tau_by_rep.shape
    if n_L != len(Ls):
        raise ValueError("shape mismatch")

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


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_phase1_data(L):
    """Load phase 1 results for a single L from disk.

    Returns dict with T_fine, E_mean, E_var, M_mean, M_var, Binder, chi, K_mean.
    """
    import os
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    path = os.path.join(data_dir, f"run_phase1_fine_L{L}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Phase 1 data for L={L} not found at {path}")
    return dict(np.load(path))


def load_all_phase1():
    """Load phase 1 results for all L in L_VALUES from disk.

    Returns dict of dicts: {L: data_dict}.
    """
    from .simulate4d import L_VALUES
    return {L: load_phase1_data(L) for L in L_VALUES}


def load_specific_heat():
    """Load specific heat fit results from disk."""
    import os
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    path = os.path.join(data_dir, "specific_heat.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Specific heat data not found at {path}")
    return dict(np.load(path))


def load_tau_scaling():
    """Load tau scaling results from disk."""
    import os
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    path = os.path.join(data_dir, "tau_scaling.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tau scaling data not found at {path}")
    return dict(np.load(path))
