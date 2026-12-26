"""
4D Ising simulation runners — built on top of ``ising.sampling``.

The key insight: ``ising.sampling.simulate`` and ``record_series`` are
method-agnostic — they take a ``method`` integer (0=Metropolis, 1=Wolff,
2=Swendsen-Wang) and call the corresponding kernel.  We register our 4D
kernels under the same interface by creating a thin wrapper module that
the samplers can call.

Rather than monkey-patching, we re-export a compatible ``simulate`` and
``record_series`` that internally call our 4D kernels, so all of the
autocorrelation machinery (acf, tau_int, measure_tau, sweep_equiv_tau)
from the parent package works unchanged.

Design decisions
----------------
* All simulation data is stored in ``RGC/data/`` as .npz files so that
  figures can be regenerated without re-running expensive simulations.
* Run parameters (thermal, samples, lag) are chosen to satisfy
  N_samples >= 1000 * tau_int where feasible, given a laptop-friendly
  total wall time of ~10-15 minutes.
* For phase 1 (FSS collapse) we use Wolff (fastest decorrelation near Tc).
* For phase 3 (dynamical scaling) we compare Metropolis vs Wolff directly.
"""

import os
import time

import numpy as np

from ising.sampling import (
    simulate as _simulate_base,
    record_series as _record_series_base,
    acf,
    tau_int,
    measure_tau,
    n_eff,
    sweep_equiv_tau,
)
from ising.analysis import (
    save_figure, COLORS, TC_COLOR, style_axis, peak_temperature, bootstrap_z_fit,
)
from ising.metadata import collect_metadata

from .core4d import neighbors4d, energy4d, metropolis4d, wolff4d, seed_rng

# ---------------------------------------------------------------------------
# Method table — maps the integers used by ising.sampling to our 4D kernels
# ---------------------------------------------------------------------------
# The ising.sampling functions use method=0 (Metropolis), method=1 (Wolff),
# method=2 (Swendsen-Wang).  They call the corresponding function from
# ising.core.  We work around this by providing our own wrappers that call
# the 4D kernels directly.  (We can't easily monkeypatch ising.core because
# of Numba caching, hence the duplicating wrappers below.)

METHOD_NAMES = {0: "Metropolis", 1: "Wolff"}

# Re-export the autocorrelation machinery from ising (it is data-only, no
# kernel references).


# ---------------------------------------------------------------------------
# Low-level simulation wrappers (call 4D kernels, return ising-style tuples)
# ---------------------------------------------------------------------------

def _simulate_4d(L, T, method, thermal, samples, lag, seed):
    """Simulate using 4D kernels; return (E, M, U, UC, A, K) tuple.

    This mirrors the return signature of ``ising.sampling.simulate`` so
    downstream analysis code doesn't need to know which dimension we're in.
    """
    nn = neighbors4d(L)
    np.random.seed(seed)
    N = L ** 4
    s = np.ones(N, dtype=np.int8)
    last_mask = np.zeros(N, dtype=np.bool_)

    # Thermalisation
    for _ in range(thermal):
        if method == 0:
            metropolis4d(s, nn, T)
        elif method == 1:
            last_mask = wolff4d(s, nn, T)
        else:
            raise ValueError(f"Unknown method {method}")

    E = np.empty(samples)
    M = np.empty(samples)
    U = np.empty(samples)
    UC = np.full(samples, np.nan)
    A = np.full(samples, np.nan)
    K = np.full(samples, np.nan)

    for t in range(samples):
        old = s.copy()
        old_mask = last_mask.copy()
        a = 0.0
        for _ in range(lag):
            if method == 0:
                a += metropolis4d(s, nn, T)
            elif method == 1:
                last_mask = wolff4d(s, nn, T)
            else:
                raise ValueError(f"Unknown method {method}")
        U[t] = np.mean(old == s)
        if method == 1:
            UC[t] = np.mean(old_mask & last_mask)
            K[t] = np.mean(last_mask)
        if method == 0:
            A[t] = a / lag
        E[t] = energy4d(s, nn)
        M[t] = abs(np.mean(s))
    return E, M, U, UC, A, K


def _record_series_4d(L, T, method, thermal, samples, seed):
    """Record E and |m| after every native update; return (E, |m|, acc, K)."""
    nn = neighbors4d(L)
    N = L ** 4
    np.random.seed(seed)
    s = np.ones(N, dtype=np.int8)
    last_mask = np.zeros(N, dtype=np.bool_)

    for _ in range(thermal):
        if method == 0:
            metropolis4d(s, nn, T)
        elif method == 1:
            last_mask = wolff4d(s, nn, T)
        else:
            raise ValueError(f"Unknown method {method}")

    E = np.empty(samples)
    AM = np.empty(samples)
    acc = np.full(samples, np.nan)
    K = np.full(samples, np.nan)

    for t in range(samples):
        if method == 0:
            acc[t] = metropolis4d(s, nn, T)
        elif method == 1:
            last_mask = wolff4d(s, nn, T)
            K[t] = last_mask.sum() / N
        else:
            raise ValueError(f"Unknown method {method}")
        E[t] = energy4d(s, nn)
        AM[t] = abs(np.mean(s))
    return E, AM, acc, K


# Public wrappers matching ising.sampling signatures
def simulate(L, nn, T, method, thermal, samples, lag, seed):
    """Drop-in replacement for ising.sampling.simulate using 4D kernels.

    Note: nn is ignored (we rebuild it internally from L) but kept for
    signature compatibility.
    """
    return _simulate_4d(L, T, method, thermal, samples, lag, seed)


def record_series(nn, T, method, thermal, samples, seed):
    """Drop-in replacement for ising.sampling.record_series using 4D kernels."""
    return _record_series_4d(nn.shape[0] // (nn.shape[1] // 4), T, method,
                             thermal, samples, seed)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TC = 6.68026          # Lundow & Markström K_c = 0.1496947  =>  T_c = 1/K_c
TC_LOW = 6.60         # fine-resolution window start
TC_HIGH = 6.76        # fine-resolution window end
T_WIDE = (6.2, 7.2)   # broad window for overview scans

# Lattice sizes for the project
L_VALUES = [4, 6, 8, 10, 12, 16]

# Resource budget — tuned for ~10-15 min total on a multi-core laptop.
# Phase 1 (FSS, Wolff): L=16 is the biggest; we limit samples so it fits.
# For tau measurements we need enough samples to beat 1000*tau.

# --- Phase 1 (Binder, mag/susc/FSS): coarse T grid + fine near Tc ---
PHASE1_T_FINE = np.linspace(TC_LOW, TC_HIGH, 17)   # 17 points, dT=0.01
PHASE1_T_COARSE = np.linspace(*T_WIDE, 11)          # 11 points, dT=0.1

# Samples per T point: smaller for large L due to cost.
# L=16, Wolff: ~2000 thermal + 4000 samples feasible in ~minute or two.
_PHASE1_SAMPLES = {4: 6000, 6: 6000, 8: 5000, 10: 4000, 12: 4000, 16: 3000}
_PHASE1_THERMAL = {4: 2000, 6: 2000, 8: 2000, 10: 2000, 12: 2500, 16: 3000}

# --- Phase 2 (specific heat at Tc): we reuse phase 1 data at the Tc column ---
# Additional high-precision runs at exactly Tc for the specific heat scan.
PHASE2_L = [4, 6, 8, 10, 12, 16]
_PHASE2_THERMAL = {4: 3000, 6: 3000, 8: 4000, 10: 5000, 12: 6000, 16: 8000}
_PHASE2_SAMPLES = {4: 10000, 6: 10000, 8: 10000, 10: 8000, 12: 8000, 16: 6000}

# --- Phase 3 (tau scaling): tau needs long runs ---
# We measure tau at Tc for L in {4,6,8,10,12} for both Metropolis and Wolff.
PHASE3_L = [4, 6, 8, 10, 12]
_PHASE3_THERMAL = {4: 2000, 6: 2000, 8: 3000, 10: 4000, 12: 5000}
# For Metropolis (slow near Tc, z~2) we need long runs; for Wolff (z~0) short.
_PHASE3_SAMPLES_METROPOLIS = {4: 20000, 6: 20000, 8: 30000, 10: 40000, 12: 50000}
_PHASE3_SAMPLES_WOLFF = {4: 20000, 6: 20000, 8: 20000, 10: 20000, 12: 20000}

# Output directories
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def _data_path(name):
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, name)


def _fig_path(name):
    os.makedirs(FIG_DIR, exist_ok=True)
    return os.path.join(FIG_DIR, name)


# ---------------------------------------------------------------------------
# Helper: run a temperature sweep for one (L, method) and save to .npz
# ---------------------------------------------------------------------------

def run_wolff_sweep(L, T_array, thermal, samples, lag, seed_base=1000):
    """Wolff simulation across a temperature array for fixed L.

    Returns a dict with keys:
        T, E_mean, E_var, M_mean (|m|), M_var, Binder, chi, K_mean,
        raw_E, raw_M  (for tau calculation if needed)
    and saves to disk as ``run_wolff_L{L}.npz``.
    """
    results = {
        "T": T_array,
        "E_mean": np.empty(len(T_array)),
        "E_var": np.empty(len(T_array)),
        "M_mean": np.empty(len(T_array)),
        "M_var": np.empty(len(T_array)),
        "Binder": np.empty(len(T_array)),
        "chi": np.empty(len(T_array)),
        "K_mean": np.empty(len(T_array)),
    }
    all_raw_E = []
    all_raw_M = []

    for j, T in enumerate(T_array):
        seed = seed_base + j * 17 + L * 7
        E, M, U, UC, A, K = _simulate_4d(
            L, T, method=1, thermal=thermal, samples=samples, lag=lag, seed=seed
        )
        results["E_mean"][j] = E.mean()
        results["E_var"][j] = E.var(ddof=1)
        results["M_mean"][j] = M.mean()
        results["M_var"][j] = M.var(ddof=1)
        # Binder cumulant: 1 - <M^4> / (3 <M^2>^2)
        m2 = (M ** 2).mean()
        m4 = (M ** 4).mean()
        results["Binder"][j] = 1.0 - m4 / (3.0 * m2 ** 2) if m2 > 0 else np.nan
        # Susceptibility: chi = (N / T) * Var(|m|)
        N = L ** 4
        results["chi"][j] = (N / T) * results["M_var"][j]
        results["K_mean"][j] = K.mean()

        all_raw_E.append(E)
        all_raw_M.append(M)

    # Also save raw time series at the temperature closest to Tc
    # (for potential tau extraction — we save the last one which is near Tc)
    tc_idx = np.argmin(np.abs(T_array - TC))
    results["raw_E_at_Tc"] = all_raw_E[tc_idx]
    results["raw_M_at_Tc"] = all_raw_M[tc_idx]
    results["T_at_Tc"] = T_array[tc_idx]

    # Save to disk
    path = _data_path(f"run_wolff_L{L}.npz")
    np.savez_compressed(path, **results)
    return results


def run_metropolis_sweep(L, T_array, thermal, samples, lag, seed_base=2000):
    """Metropolis simulation across a temperature array for fixed L."""
    results = {
        "T": T_array,
        "E_mean": np.empty(len(T_array)),
        "E_var": np.empty(len(T_array)),
        "M_mean": np.empty(len(T_array)),
        "M_var": np.empty(len(T_array)),
        "Binder": np.empty(len(T_array)),
        "chi": np.empty(len(T_array)),
        "acc_mean": np.empty(len(T_array)),
    }
    for j, T in enumerate(T_array):
        seed = seed_base + j * 17 + L * 13
        E, M, U, UC, A, K = _simulate_4d(
            L, T, method=0, thermal=thermal, samples=samples, lag=lag, seed=seed
        )
        results["E_mean"][j] = E.mean()
        results["E_var"][j] = E.var(ddof=1)
        results["M_mean"][j] = M.mean()
        results["M_var"][j] = M.var(ddof=1)
        m2 = (M ** 2).mean()
        m4 = (M ** 4).mean()
        results["Binder"][j] = 1.0 - m4 / (3.0 * m2 ** 2) if m2 > 0 else np.nan
        N = L ** 4
        results["chi"][j] = (N / T) * results["M_var"][j]
        results["acc_mean"][j] = A.mean()

    path = _data_path(f"run_metropolis_L{L}.npz")
    np.savez_compressed(path, **results)
    return results


def run_tau_series(L, T, method, thermal, samples, seed):
    """Record E and |m| time series for tau measurement.

    Returns dict with keys: E_series, M_series, tau_E, tau_M, ok_E, ok_M,
    msg_E, msg_M, K_mean (if Wolff), acc_mean (if Metropolis).
    Saves to ``tau_{method}_L{L}_T{T:.5f}.npz``.
    """
    # L is passed via the neighbour table shape convention
    fake_nn = np.zeros((L ** 4, 8), dtype=np.int64)  # placeholder
    E_series, M_series, acc_arr, K_arr = _record_series_4d(
        L, T, method, thermal, samples, seed
    )
    tau_E, ok_E, msg_E = measure_tau(E_series)
    tau_M, ok_M, msg_M = measure_tau(M_series)

    result = {
        "L": L,
        "T": T,
        "method": method,
        "E_series": E_series,
        "M_series": M_series,
        "tau_E_native": tau_E,
        "tau_M_native": tau_M,
        "ok_E": ok_E,
        "ok_M": ok_M,
        "msg_E": msg_E,
        "msg_M": msg_M,
        "n_samples": samples,
        "thermal": thermal,
    }
    if method == 1:
        result["K_mean"] = K_arr.mean()
        result["tau_E_sweep"] = sweep_equiv_tau(tau_E, 1, K_arr.mean())
        result["tau_M_sweep"] = sweep_equiv_tau(tau_M, 1, K_arr.mean())
    else:
        result["tau_E_sweep"] = tau_E
        result["tau_M_sweep"] = tau_M
        result["acc_mean"] = acc_arr.mean()

    path = _data_path(f"tau_{ 'wolff' if method==1 else 'metropolis' }_L{L}_T{T:.5f}.npz")
    np.savez_compressed(path, **result)
    return result


# ---------------------------------------------------------------------------
# Phase 1: Equilibrium scaling & critical exponents
# ---------------------------------------------------------------------------

def run_phase1(overwrite=False):
    """Run phase 1: Binder, mag/susc, FSS data collapse for L in L_VALUES.

    For each L we run Wolff at:
      - coarse T grid (T_WIDE, 11 points) for overview
      - fine T grid (TC_LOW..TC_HIGH, 17 points) for the critical region

    Results saved to ``data/run_phase1_{L}.npz`` (combined fine+coarse).
    """
    print("=" * 60)
    print("PHASE 1: Equilibrium scaling — Binder, mag/susc, FSS collapse")
    print(f"  Tc = {TC}  (Lundow & Markström)")
    print(f"  L values: {L_VALUES}")
    print("=" * 60)

    for L in L_VALUES:
        fine_path = _data_path(f"run_phase1_fine_L{L}.npz")
        coarse_path = _data_path(f"run_phase1_coarse_L{L}.npz")

        if not overwrite and os.path.exists(fine_path) and os.path.exists(coarse_path):
            print(f"  L={L}: already done, skipping")
            continue

        print(f"\n  --- L = {L} (N = {L**4}) ---")

        # Fine grid (critical region)
        print(f"  Fine grid: T in [{TC_LOW}, {TC_HIGH}]")
        t0 = time.time()
        fine = run_wolff_sweep(
            L, PHASE1_T_FINE,
            thermal=_PHASE1_THERMAL[L],
            samples=_PHASE1_SAMPLES[L],
            lag=1,
            seed_base=1000 + L * 37,
        )
        print(f"    done in {time.time()-t0:.1f}s")
        np.savez_compressed(fine_path, **fine)

        # Coarse grid (overview)
        print(f"  Coarse grid: T in {T_WIDE}")
        t0 = time.time()
        coarse = run_wolff_sweep(
            L, PHASE1_T_COARSE,
            thermal=_PHASE1_THERMAL[L],
            samples=max(2000, _PHASE1_SAMPLES[L] // 2),
            lag=1,
            seed_base=2000 + L * 53,
        )
        print(f"    done in {time.time()-t0:.1f}s")
        np.savez_compressed(coarse_path, **coarse)

    print("\nPhase 1 complete. Data in", DATA_DIR)
    return True


# ---------------------------------------------------------------------------
# Phase 2: Specific heat controversy
# ---------------------------------------------------------------------------

def run_phase2(overwrite=False):
    """High-precision Wolff runs exactly at Tc for specific heat analysis.

    Extracts C_max(L) = (N/T^2) * Var(E) at T = TC for L in PHASE2_L.
    Fits two hypotheses:
      1. Logarithmic: C_max = a + b * (ln L)^{1/3}
      2. Bounded:     C_max = c0 + c1 * L^{-lambda}

    Results saved to ``data/specific_heat.npz``.
    """
    print("=" * 60)
    print("PHASE 2: Specific heat — reproducing Lundow & Markström Fig. 4")
    print(f"  T = Tc = {TC} (exact)")
    print(f"  L values: {PHASE2_L}")
    print("=" * 60)

    sc_path = _data_path("specific_heat.npz")
    if not overwrite and os.path.exists(sc_path):
        print("  Already done, skipping (use overwrite=True to re-run)")
        return True

    C_max = []
    C_max_err = []
    T_actual = []

    for L in PHASE2_L:
        print(f"\n  L = {L} (N = {L**4}) at T = {TC}")
        t0 = time.time()
        res = run_wolff_sweep(
            L, np.array([TC]),
            thermal=_PHASE2_THERMAL[L],
            samples=_PHASE2_SAMPLES[L],
            lag=1,
            seed_base=5000 + L * 97,
        )
        # The sweep returns data for a single temperature
        C = (L**4 / TC**2) * res["E_var"][0]
        # Standard error on C from block averages (block size = 100)
        E_raw = res["raw_E_at_Tc"]
        if E_raw.ndim == 0:
            E_raw = np.array([E_raw])
        # Use block size that divides evenly; minimum block size 10
        block_size = min(100, len(E_raw) // 10)
        if block_size < 10:
            block_size = max(5, len(E_raw) // 5)
        if block_size >= 5:
            n_blocks = len(E_raw) // block_size
            E_blocks = E_raw[:n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)
            C_blocks = (L**4 / TC**2) * E_blocks.var(ddof=1)
            C_err = C_blocks.std(ddof=1) / np.sqrt(len(E_blocks))
        else:
            # Fallback: use raw variance with N-1 dof
            C_err = np.sqrt(2.0 / (len(E_raw) - 1)) * C if len(E_raw) > 1 else np.nan
        C_max.append(C)
        C_max_err.append(C_err)
        T_val = res["T_at_Tc"]
        T_actual.append(T_val if np.isscalar(T_val) else T_val[0])
        print(f"    C_max = {C:.4f} +/- {C_err:.4f}  ({time.time()-t0:.1f}s)")

    C_max = np.array(C_max)
    C_max_err = np.array(C_max_err)
    Ls = np.array(PHASE2_L)

    # Fit 1: Logarithmic divergence
    logL = np.log(Ls)
    # C = a + b * (ln L)^{1/3}
    use_weights = np.all(np.isfinite(C_max_err)) and np.all(C_max_err > 0)
    X1 = np.column_stack([np.ones_like(Ls), logL ** (1/3)])
    if use_weights:
        w = 1.0 / C_max_err ** 2
        Xw = X1 * np.sqrt(w)[:, None]
        yw = C_max * np.sqrt(w)
        coeff1, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
        pred1 = X1 @ coeff1
        chi2_1 = np.sum(((C_max - pred1) / C_max_err) ** 2)
    else:
        coeff1, _, _, _ = np.linalg.lstsq(X1, C_max, rcond=None)
        pred1 = X1 @ coeff1
        chi2_1 = np.sum((C_max - pred1) ** 2)
    dof1 = len(Ls) - 2

    # Fit 2: Bounded convergence  C = c0 + c1 * L^{-lambda}
    # We fit lambda as a non-linear parameter using a simple scan.
    # Use uniform weights if C_max_err has NaNs
    use_weights = np.all(np.isfinite(C_max_err)) and np.all(C_max_err > 0)
    lambdas = np.linspace(0.1, 2.0, 200)
    best_chi2 = np.inf
    best_lambda = 1.0
    best_c = None
    for lam in lambdas:
        X2 = np.column_stack([np.ones_like(Ls), Ls ** (-lam)])
        if use_weights:
            w = 1.0 / C_max_err ** 2
            Xw = X2 * np.sqrt(w)[:, None]
            yw = C_max * np.sqrt(w)
            coeff2, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
            pred2 = X2 @ coeff2
            chi2 = np.sum(((C_max - pred2) / C_max_err) ** 2)
        else:
            coeff2, _, _, _ = np.linalg.lstsq(X2, C_max, rcond=None)
            pred2 = X2 @ coeff2
            chi2 = np.sum((C_max - pred2) ** 2)
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_lambda = lam
            best_c = coeff2
    pred2 = np.column_stack([np.ones_like(Ls), Ls ** (-best_lambda)]) @ best_c
    dof2 = len(Ls) - 2

    results = {
        "L": Ls,
        "T_actual": np.array(T_actual),
        "C_max": C_max,
        "C_max_err": C_max_err,
        # Fit 1: logarithmic
        "log_a": coeff1[0],
        "log_b": coeff1[1],
        "log_chi2": chi2_1,
        "log_dof": dof1,
        "log_pred": pred1,
        # Fit 2: bounded
        "bnd_c0": best_c[0],
        "bnd_c1": best_c[1],
        "bnd_lambda": best_lambda,
        "bnd_chi2": best_chi2,
        "bnd_dof": dof2,
        "bnd_pred": pred2,
    }
    np.savez_compressed(sc_path, **results)

    print(f"\n  Fit 1 (log):   C = {coeff1[0]:.4f} + {coeff1[1]:.4f} * (ln L)^{1/3}")
    print(f"    chi2/dof = {chi2_1/dof1:.3f}")
    print(f"  Fit 2 (bounded): C = {best_c[0]:.4f} + {best_c[1]:.4f} * L^(-{best_lambda:.3f})")
    print(f"    chi2/dof = {best_chi2/dof2:.3f}")

    print("\nPhase 2 complete. Data in", DATA_DIR)
    return results


# ---------------------------------------------------------------------------
# Phase 3: Dynamical scaling & critical slowing down
# ---------------------------------------------------------------------------

def run_phase3(overwrite=False, n_reps=5):
    """Measure tau_int for Metropolis vs Wolff at Tc for L in PHASE3_L.

    We use n_reps independent runs per (L, method) to enable bootstrap
    fitting of the dynamical exponent z.

    Returns dict with tau fitting results for both methods.
    """
    print("=" * 60)
    print("PHASE 3: Dynamical scaling — Metropolis vs Wolff at Tc")
    print(f"  T = Tc = {TC}")
    print(f"  L values: {PHASE3_L}")
    print(f"  Independent repetitions per (L, method): {n_reps}")
    print("=" * 60)

    tau_data = {}  # {method: {L: [tau_sweep per rep]}}

    for method, method_name in [(0, "metropolis"), (1, "wolff")]:
        tau_data[method] = {}
        samples_dict = (_PHASE3_SAMPLES_METROPOLIS if method == 0
                        else _PHASE3_SAMPLES_WOLFF)
        thermal_dict = _PHASE3_THERMAL

        for L in PHASE3_L:
            print(f"\n  {method_name.upper()}  L={L}  (N={L**4})")
            taus = []
            for rep in range(n_reps):
                seed = 10000 + method * 50000 + L * 997 + rep * 137
                t0 = time.time()
                res = run_tau_series(
                    L, TC, method,
                    thermal=thermal_dict[L],
                    samples=samples_dict[L],
                    seed=seed,
                )
                tau_sweep = res["tau_E_sweep"]  # use energy tau in sweep units
                taus.append(tau_sweep)
                ok_str = "OK" if res["ok_E"] else f"WARNING: {res['msg_E']}"
                print(f"    rep {rep+1}/{n_reps}: tau_E = {tau_sweep:.2f} sweep-equiv  [{ok_str}] ({time.time()-t0:.1f}s)")

            tau_data[method][L] = taus

    # Bootstrap z-fit
    Ls = np.array(PHASE3_L)
    results = {}
    for method, method_name in [(0, "Metropolis"), (1, "Wolff")]:
        tau_matrix = np.array([tau_data[method][L] for L in PHASE3_L]).T
        # tau_matrix shape: (n_reps, n_L)
        fit = bootstrap_z_fit(Ls, tau_matrix, n_boot=3000, seed=42)
        results[method_name] = fit
        print(f"\n  {method_name}: z = {fit['z_mean']:.3f} +/- {fit['z_std']:.3f} "
              f"(point estimate: {fit['z_point']:.3f})")
        print(f"    68% CI: [{fit['z_p16']:.3f}, {fit['z_p84']:.3f}]")
        print(f"    n_reps = {fit['n_reps']}, n_boot = {fit['n_boot']}")

    # Save
    tau_path = _data_path("tau_scaling.npz")
    save_dict = {
        "L": Ls,
        "TC": TC,
        "n_reps": n_reps,
        "tau_metropolis": np.array([tau_data[0][L] for L in PHASE3_L]),
        "tau_wolff": np.array([tau_data[1][L] for L in PHASE3_L]),
    }
    for key, val in results.items():
        for k, v in val.items():
            save_dict[f"{key}_{k}"] = v
    np.savez_compressed(tau_path, **save_dict)

    print("\nPhase 3 complete. Data in", DATA_DIR)
    return results


# ---------------------------------------------------------------------------
# Combined runner
# ---------------------------------------------------------------------------

def run_all(overwrite=False, phase3_reps=5):
    """Run phases 1, 2, and 3 in sequence."""
    run_phase1(overwrite=overwrite)
    run_phase2(overwrite=overwrite)
    run_phase3(overwrite=overwrite, n_reps=phase3_reps)
    print("\nAll phases complete.")
