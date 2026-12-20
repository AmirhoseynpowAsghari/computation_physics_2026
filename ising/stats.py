"""Autocorrelation, integrated autocorrelation time, N_eff, and fits.

Convention (same as the project task and notebook):

    rho(k) = <(x_t - xbar)(x_{t+k} - xbar)> / Var(x)
    tau_int = 1/2 + sum_{k>=1} rho(k)
    N_eff   = N_samples / (2 * tau_int)

The sum is truncated with the automatic Madras-Sokal window: stop at the
first lag ``w`` with ``w >= c * tau_int(w)`` (default c = 6).  The estimator
returns ``run_length_ok = False`` when ``N_samples < 1000 * tau_int``.
"""
from __future__ import annotations

import warnings
import numpy as np

DEFAULT_WINDOW_C = 6.0
MIN_RUN_LENGTH_TAU = 1000.0


def acf(x, max_lag=None):
    """Sample autocorrelation function rho(0..max_lag) via zero-padded FFT."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)
    if max_lag is None:
        max_lag = n // 2
    max_lag = int(min(max_lag, n - 1))
    if max_lag < 0:
        raise ValueError("empty series")
    fft = np.fft.rfft(x, n=2 * n)
    corr = np.fft.irfft(fft * fft.conj(), n=2 * n)[: max_lag + 1]
    if corr[0] <= 0:
        return np.full(max_lag + 1, np.nan)
    return corr / corr[0]


def tau_int_with_info(rho, c=DEFAULT_WINDOW_C):
    """Integrated autocorrelation time with automatic windowing.

    Returns dict with ``tau``, ``window``, ``converged``.  Raises if rho is
    too short to reach the window condition (caller has been warned by
    :func:`estimate_tau`).
    """
    rho = np.asarray(rho, dtype=float)
    if len(rho) < 2 or not np.isfinite(rho[0]):
        return {"tau": np.nan, "window": 0, "converged": False}
    running = np.cumsum(np.nan_to_num(rho[1:]))
    tau_vals = 0.5 + running
    converged = False
    window = len(rho) - 1
    tau = max(float(tau_vals[-1]), 0.5)
    for w in range(1, len(rho)):
        tau_w = max(float(0.5 + running[w - 1]), 0.5)
        if w >= c * tau_w:
            tau = tau_w
            window = w
            converged = True
            break
    return {"tau": tau, "window": int(window), "converged": bool(converged)}


def tau_int(rho, c=DEFAULT_WINDOW_C):
    """Integrated autocorrelation time tau_int = 1/2 + sum_{k>=1} rho(k)."""
    return tau_int_with_info(rho, c=c)["tau"]


def n_eff(n_samples, tau):
    """Effective number of independent samples: N_samples / (2 tau_int)."""
    return np.asarray(n_samples, dtype=float) / (2.0 * np.asarray(tau, dtype=float))


def estimate_tau(x, c=DEFAULT_WINDOW_C, min_factor=MIN_RUN_LENGTH_TAU,
                 warn=True, label=""):
    """Estimate tau_int of a time series and check the run-length criterion.

    Returns dict: ``tau``, ``tau_err`` (crude Gardiner-style error
    sqrt(2(2w+1)/N) * tau, reported only as a rough single-chain diagnostic),
    ``window``, ``converged``, ``n_samples``, ``n_over_tau``, ``run_length_ok``,
    ``n_eff``, ``warning``.  Use multi-seed spread for proper error bars.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 8 or np.nanstd(x) == 0:
        out = {
            "tau": np.nan, "tau_err": np.nan, "window": 0, "converged": False,
            "n_samples": n, "n_over_tau": np.nan, "run_length_ok": False,
            "n_eff": np.nan, "warning": "series too short or constant",
        }
        if warn:
            warnings.warn(f"tau estimate failed ({label}): {out['warning']}")
        return out
    rho = acf(x, max_lag=n // 2)
    info = tau_int_with_info(rho, c=c)
    tau = info["tau"]
    w = info["window"]
    n_over_tau = n / tau
    run_ok = bool(n_over_tau >= min_factor)
    msg = ""
    if not info["converged"]:
        msg = f"window not converged within {n // 2} lags (w={w}, tau={tau:.3g})"
    elif not run_ok:
        msg = (f"run length {n} < {min_factor:.0f}*tau = {min_factor * tau:.0f} "
               f"(N/tau={n_over_tau:.1f}; N_eff={n / (2 * tau):.1f})")
    if msg and warn:
        warnings.warn(f"tau estimate ({label}): {msg}")
    out = {
        "tau": float(tau),
        "tau_err": float(tau * np.sqrt(2.0 * (2 * w + 1) / n)),
        "window": int(w),
        "converged": bool(info["converged"]),
        "n_samples": int(n),
        "n_over_tau": float(n_over_tau),
        "run_length_ok": run_ok,
        "n_eff": float(n / (2.0 * tau)),
        "warning": msg,
    }
    return out


def block_tau_errors(x, n_blocks=8, c=DEFAULT_WINDOW_C):
    """Split a series into contiguous blocks and return (tau_full, sem_blocks)."""
    x = np.asarray(x, dtype=float)
    tau_full = estimate_tau(x, c=c, warn=False)["tau"]
    blocks = np.array_split(x, n_blocks)
    taus = np.array([estimate_tau(b, c=c, warn=False)["tau"] for b in blocks if len(b) > 16])
    taus = taus[np.isfinite(taus)]
    sem = float(np.std(taus, ddof=1) / np.sqrt(len(taus))) if len(taus) > 1 else np.nan
    return float(tau_full), sem


def bootstrap_mean(values, n_boot=2000, seed=0):
    """Mean and 95% bootstrap CI of a list of independent seed estimates."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": np.nan, "sem": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
    rng = np.random.default_rng(int(seed))
    if len(v) == 1:
        return {"mean": float(v[0]), "sem": np.nan, "lo": np.nan, "hi": np.nan, "n": 1}
    idx = rng.integers(0, len(v), size=(int(n_boot), len(v)))
    boots = v[idx].mean(axis=1)
    sem = float(np.std(v, ddof=1) / np.sqrt(len(v)))
    return {
        "mean": float(v.mean()),
        "sem": sem,
        "lo": float(np.percentile(boots, 2.5)),
        "hi": float(np.percentile(boots, 97.5)),
        "n": int(len(v)),
    }


def fit_power_law(L, tau):
    """Unweighted least-squares fit log(tau) = a + z log(L)."""
    L = np.asarray(L, dtype=float)
    tau = np.asarray(tau, dtype=float)
    ok = np.isfinite(tau) & (tau > 0)
    x = np.log(L[ok])
    y = np.log(tau[ok])
    if len(x) < 2:
        return {"z": np.nan, "intercept": np.nan, "z_ols_err": np.nan, "pred": np.full_like(tau, np.nan)}
    z, a = np.polyfit(x, y, 1)
    pred_log = a + z * x
    resid = y - pred_log
    dof = len(x) - 2
    s2 = float(np.sum(resid**2) / dof) if dof > 0 else np.nan
    sxx = float(np.sum((x - x.mean()) ** 2))
    ols_err = float(np.sqrt(s2 / sxx)) if dof > 0 and sxx > 0 else np.nan
    return {
        "z": float(z),
        "intercept": float(a),
        "z_ols_err": ols_err,
        "pred": np.exp(a + z * np.log(L)),
    }


def fit_power_law_bootstrap(L, seed_taus, n_boot=2000, seed=0):
    """Fit tau ~ L^z and bootstrap over independent seeds.

    Parameters
    ----------
    L : sequence of lattice sizes
    seed_taus : dict L -> sequence of per-seed tau estimates
    """
    L = np.asarray(L, dtype=float)
    rng = np.random.default_rng(int(seed))
    per_L = []
    means = []
    for lv in L:
        vals = np.asarray([v for v in seed_taus[lv] if np.isfinite(v)], dtype=float)
        if len(vals) == 0:
            raise ValueError(f"no finite tau for L={lv}")
        per_L.append(vals)
        means.append(vals.mean())
    base = fit_power_law(L, np.array(means))
    zs = []
    for _ in range(int(n_boot)):
        resampled = [rng.choice(vals, size=len(vals), replace=True).mean() for vals in per_L]
        zs.append(fit_power_law(L, np.array(resampled))["z"])
    zs = np.asarray(zs)
    zs = zs[np.isfinite(zs)]
    if len(zs):
        z_err = float(np.std(zs, ddof=1))
        lo, hi = float(np.percentile(zs, 2.5)), float(np.percentile(zs, 97.5))
    else:
        z_err = lo = hi = np.nan
    return {
        "z": base["z"],
        "z_err": z_err,
        "z_ci_lo": lo,
        "z_ci_hi": hi,
        "z_ols_err": base["z_ols_err"],
        "intercept": base["intercept"],
        "L": [float(v) for v in L],
        "tau_mean": [float(v) for v in means],
        "n_seeds": int(min(len(v) for v in per_L)),
        "n_boot": int(n_boot),
    }
