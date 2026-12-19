"""pytest suite for the ising module.

Covers the three checks required by the task:
  1. exact 4x4 enumeration vs each algorithm at T = 2.3 (within statistical error)
  2. N_eff = N / (2 tau) formula
  3. tau_int on a synthetic AR(1) series with known tau = (1+phi)/(2(1-phi))

plus the overlap (F2) and sweep-equivalent (F4) bookkeeping.
"""

import numpy as np
import pytest

from ising import (
    neighbors,
    energy,
    simulate,
    record_series,
    measure_tau,
    n_eff,
    sweep_equiv_tau,
    bootstrap_z_fit,
    time_to_target_error,
)

T_TEST = 2.3
L = 4


def exact_mean_energy(T=T_TEST):
    """Brute-force enumeration of all 2^16 configurations (as in notebook 7)."""
    all_s = (2 * ((np.arange(2 ** 16, dtype=np.uint32)[:, None]
                   >> np.arange(16)) & 1) - 1).astype(np.int8)
    nn = neighbors(L)
    all_E = -np.sum(all_s * (all_s[:, nn[:, 1]] + all_s[:, nn[:, 3]]), axis=1)
    w = np.exp(-(all_E - all_E.min()) / T)
    return float(np.dot(w, all_E) / w.sum() / L / L)


@pytest.mark.parametrize("method", [0, 1, 2])
def test_exact_enumeration_agreement(method):
    """Each sampler must agree with exact enumeration within statistical error."""
    exact = exact_mean_energy()
    nn = neighbors(L)
    E, M, U, UC, A, K = simulate(L, nn, T_TEST, method,
                                 thermal=2000, samples=8000, lag=2,
                                 seed=2026 + 17 * method)
    # standard error from block means (blocks >> tau on a 4x4 lattice)
    blocks = E.reshape(8, -1).mean(axis=1)
    se = blocks.std(ddof=1) / np.sqrt(blocks.size)
    err = abs(E.mean() - exact)
    assert err < max(4.0 * se, 0.005), (
        f"method {method}: |E - exact| = {err:.5f} exceeds 4*SE = {4 * se:.5f}")
    # overlaps well-defined (F2)
    assert np.all((U >= 0) & (U <= 1))
    if method == 1:
        assert np.all(np.isfinite(UC)) and np.all((UC >= 0) & (UC <= 1))
        assert np.all(np.isfinite(K))
    else:
        assert np.all(np.isnan(UC))       # cluster overlap is Wolff-only
    if method == 0:
        assert np.all(np.isfinite(A)) and np.all((A >= 0) & (A <= 1))
    # |m| recorded, never signed
    assert np.all(M >= 0)


def test_n_eff_formula():
    """F1: N_eff = N / (2 tau), not N / tau."""
    assert n_eff(1000.0, 5.0) == pytest.approx(100.0)
    assert n_eff(1.0, 0.5) == pytest.approx(1.0)


def test_tau_int_ar1():
    """tau_int of an AR(1) series must match (1+phi)/(2(1-phi))."""
    phi = 0.85
    n = 1_500_000
    rng = np.random.default_rng(42)
    x = np.empty(n)
    x[0] = rng.normal()
    eps = rng.normal(scale=np.sqrt(1 - phi ** 2), size=n - 1)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + eps[k - 1]
    tau_exact = (1 + phi) / (2 * (1 - phi))          # = 1.85/0.30 = 6.1667
    tau, ok, msg = measure_tau(x)
    assert ok, msg
    assert tau == pytest.approx(tau_exact, rel=0.05), (
        f"tau={tau:.3f} vs exact {tau_exact:.3f}")


def test_tau_int_ar1_known_value():
    """Explicit value check: phi = 0.85 -> tau = 1.85/0.3 = 6.1667."""
    phi = 0.85
    assert (1 + phi) / (2 * (1 - phi)) == pytest.approx(6.1666666666, rel=1e-9)


def test_sweep_equivalents():
    """F4: Wolff times scale by <K>, others pass through."""
    assert sweep_equiv_tau(10.0, 0, 0.5) == 10.0
    assert sweep_equiv_tau(10.0, 2, np.nan) == 10.0
    assert sweep_equiv_tau(10.0, 1, 0.4) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        sweep_equiv_tau(10.0, 1, np.nan)


def test_bootstrap_z_fit_recovers_slope():
    """Synthetic tau = A L^2 with noise must fit z ~ 2 within error."""
    Ls = np.array([8, 12, 16, 24, 32], dtype=float)
    rng = np.random.default_rng(7)
    tau = 3.0 * Ls ** 2 * (1 + 0.03 * rng.normal(size=(4, len(Ls))))
    fit = bootstrap_z_fit(Ls, tau, n_boot=500, seed=1)
    assert abs(fit["z_point"] - 2.0) < 0.1
    assert abs(fit["z_mean"] - 2.0) < 0.15
    assert fit["z_std"] > 0


def test_time_to_target_error():
    """N = 2 tau Var / se^2 and time = N * t_update."""
    out = time_to_target_error(tau=10.0, var=0.04, target_se=1e-3,
                               time_per_update=1e-4)
    assert out["n_samples"] == pytest.approx(2 * 10 * 0.04 / 1e-6)
    assert out["seconds"] == pytest.approx(out["n_samples"] * 1e-4)


def test_record_series_basics():
    """E and |m| recorded per native update; NaN sentinels where applicable."""
    nn = neighbors(8)
    E, AM, acc, K = record_series(nn, 2.3, 1, thermal=200, samples=500, seed=99)
    assert E.shape == AM.shape == (500,)
    assert np.all(np.isfinite(E)) and np.all(np.isfinite(AM))
    assert np.all((AM >= 0) & (AM <= 1))
    assert np.all(np.isnan(acc))          # acceptance is Metropolis-only
    assert np.all(np.isfinite(K))         # cluster fraction is Wolff-defined
    assert np.all((K > 0) & (K <= 1))
