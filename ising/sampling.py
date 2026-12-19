"""Sampling, overlap and autocorrelation utilities (fixes F1, F2, F3, F5).

Definitions
-----------
spin overlap   U(t)  = (1/N) sum_i delta(s_i(t), s_i(t+n))     -- all methods
cluster overlap UC(t) = (1/N) |C(t) cap C(t+n)|                -- Wolff only
N_eff          = N_samples / (2 * tau_int)                      -- F1
tau_int        = 1/2 + sum_{k=1..w} rho(k), smallest w with w >= c*tau(w), c = 5
                (Sokal automatic windowing; a warning is raised when the
                series is shorter than ~1000 * tau, F5)
Autocorrelation times are always measured from E or |m| (F3), never from
signed m (which mixes in +/-m tunnelling below Tc).
"""

import warnings

import numpy as np
from numba import njit

from .core import energy, metropolis, wolff, swendsen_wang

METHOD_IDS = {"metropolis": 0, "wolff": 1, "sw": 2}
METHOD_NAMES = {0: "Metropolis", 1: "Wolff", 2: "Swendsen\u2013Wang"}


# ----------------------------------------------------------------- simulate
@njit
def simulate(L, nn, T, method, thermal, samples, lag, seed):
    """Fixed version of the notebook sampler (PLAN.md F2).

    Returns (E, M, U, UC, A, K):
      E   energy per spin after each window
      M   |m| after each window
      U   spin overlap for ALL methods (same definition everywhere)
      UC  Wolff cluster overlap (NaN for Metropolis and Swendsen-Wang)
      A   mean acceptance per window (Metropolis only, else NaN)
      K   mean cluster fraction (Wolff only, else NaN)
    """
    np.random.seed(seed)
    s = np.ones(L * L, dtype=np.int8)
    last_mask = np.zeros(L * L, dtype=np.bool_)
    for _ in range(thermal):
        if method == 0:
            metropolis(s, nn, T)
        elif method == 1:
            last_mask = wolff(s, nn, T)
        else:
            swendsen_wang(s, nn, T)
    E = np.empty(samples)
    M = np.empty(samples)
    U = np.empty(samples)
    UC = np.full(samples, np.nan)
    A = np.full(samples, np.nan)
    K = np.full(samples, np.nan)
    for t in range(samples):
        old = s.copy()
        old_mask = last_mask.copy()
        a = 0.
        for _ in range(lag):
            if method == 0:
                a += metropolis(s, nn, T)
            elif method == 1:
                last_mask = wolff(s, nn, T)
            else:
                swendsen_wang(s, nn, T)
        U[t] = np.mean(old == s)                      # F2: spin overlap, all methods
        if method == 1:
            UC[t] = np.mean(old_mask & last_mask)     # F2: cluster overlap, Wolff only
            K[t] = np.mean(last_mask)
        if method == 0:
            A[t] = a / lag
        E[t] = energy(s, nn)
        M[t] = abs(np.mean(s))
    return E, M, U, UC, A, K


# ------------------------------------------------------------- time series
@njit
def record_series(nn, T, method, thermal, samples, seed):
    """Record E and |m| after every native update (for tau measurements).

    F3: |m| is recorded (signed m is *not* stored for tau purposes).
    Returns (E, absM, acc, K): acc is NaN unless Metropolis, K NaN unless Wolff.
    """
    N = nn.shape[0]
    np.random.seed(seed)
    s = np.ones(N, dtype=np.int8)
    last_mask = np.zeros(N, dtype=np.bool_)
    for _ in range(thermal):
        if method == 0:
            metropolis(s, nn, T)
        elif method == 1:
            last_mask = wolff(s, nn, T)
        else:
            swendsen_wang(s, nn, T)
    E = np.empty(samples)
    AM = np.empty(samples)
    acc = np.full(samples, np.nan)
    K = np.full(samples, np.nan)
    for t in range(samples):
        if method == 0:
            acc[t] = metropolis(s, nn, T)
        elif method == 1:
            last_mask = wolff(s, nn, T)
            K[t] = last_mask.sum() / N
        else:
            swendsen_wang(s, nn, T)
        E[t] = energy(s, nn)
        m = 0.
        for i in range(N):
            m += s[i]
        AM[t] = abs(m) / N
    return E, AM, acc, K


# ------------------------------------------------- autocorrelation analysis
def acf(x, max_lag=100):
    """Normalised autocorrelation function via FFT (as in notebook section 11)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    fft = np.fft.rfft(x, n=2 * n)
    corr = np.fft.irfft(fft * fft.conj(), n=2 * n)[:max_lag + 1]
    if corr[0] <= 0:
        return np.full(max_lag + 1, np.nan)
    return corr / corr[0]


def tau_int(rho, c=5.0):
    """Integrated autocorrelation time with Sokal automatic windowing (F5).

    tau = 1/2 + sum_{k=1..w} rho(k), stopping at the smallest w with
    w >= c * tau(w).  ``c`` should be 5-10 (task: c ~ 5).
    """
    rho = np.asarray(rho, dtype=float)
    if not np.isfinite(rho[0]) or rho[0] <= 0:
        return np.nan
    tau = 0.5
    for w in range(1, len(rho)):
        tau = 0.5 + np.nansum(rho[1:w + 1])
        if tau > 0 and w >= c * tau:
            break
    return float(tau)


def measure_tau(x, c=5.0, min_factor=1000.0):
    """tau_int of a series plus a run-length quality check (F5).

    Returns (tau, ok, warning_message).  ``ok`` is False when the series is
    shorter than ``min_factor * tau`` (default 1000 * tau); the message is
    non-empty in that case and should be surfaced in results/docs.
    """
    x = np.asarray(x, dtype=float)
    max_lag = min(len(x) // 2, 200_000)
    rho = acf(x, max_lag=max_lag)
    tau = tau_int(rho, c=c)
    msg = ""
    ok = True
    if not np.isfinite(tau):
        ok = False
        msg = "tau_int not finite (degenerate series)"
    elif len(x) < min_factor * tau:
        ok = False
        msg = (f"run length {len(x)} < {min_factor:.0f}*tau = "
               f"{min_factor * tau:.0f}; tau estimate is preliminary")
    return tau, ok, msg


# ------------------------------------------------------------ bookkeeping
def n_eff(n_samples, tau):
    """F1: effective number of independent samples (never N/tau)."""
    return n_samples / (2.0 * tau)


def sweep_equiv_tau(tau_native, method, k_mean):
    """F4: convert a native-update tau to sweep-equivalents.

    Metropolis / Swendsen-Wang: 1 native update ~ 1 sweep-equivalent
    (both do O(N) work per update).  Wolff: multiply by the mean cluster
    fraction <K>, because one cluster update only rewrites <K> * N spins.
    """
    if method == 1:
        if k_mean is None or not np.isfinite(k_mean):
            raise ValueError("Wolff sweep-equivalent conversion needs <K>")
        return tau_native * k_mean
    return tau_native


def check_run_length(n_samples, tau, min_factor=1000.0):
    """Return a warning string (empty if the 1000*tau rule is satisfied)."""
    if not np.isfinite(tau):
        return "tau not finite"
    if n_samples < min_factor * tau:
        return (f"run length {n_samples} < {min_factor:.0f}*tau = "
                f"{min_factor * tau:.0f}")
    return ""
