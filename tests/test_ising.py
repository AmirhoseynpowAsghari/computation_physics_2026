"""Tests for the 2D Ising critical-slowing-down extension."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ising.core import (
    TC, NAMES, METHOD_KEYS, SEED, neighbors, energy, metropolis, wolff,
    swendsen_wang, simulate, simulate_detailed, run_updates, method_index,
    seed_rng, trajectory,
)
from ising.stats import (
    acf, tau_int, tau_int_with_info, n_eff, estimate_tau,
    fit_power_law, bootstrap_mean,
)
from ising.experiments import exact_4x4, summarize_series, derive_seed, MODES
from ising.util import CheckpointStore


# ---------------------------------------------------------------------------
# Basic kernels / energy
# ---------------------------------------------------------------------------
def test_energy_reference_configurations():
    nn = neighbors(4)
    assert energy(np.ones(16, dtype=np.int8), nn) == -2
    checker = (2 * (np.indices((4, 4)).sum(axis=0) % 2) - 1).astype(np.int8).ravel()
    assert energy(checker, nn) == 2


def test_neighbors_periodic_and_symmetric():
    L = 5
    nn = neighbors(L)
    assert nn.shape == (L * L, 4)
    for i in range(L * L):
        for k in range(4):
            j = nn[i, k]
            assert i in set(nn[j])
    assert len({tuple(row) for row in nn}) == L * L


# ---------------------------------------------------------------------------
# N_eff and tau_int
# ---------------------------------------------------------------------------
def test_n_eff_formula():
    assert n_eff(1000, 10.0) == pytest.approx(50.0)
    assert n_eff(2000, 2.5) == pytest.approx(400.0)
    vals = n_eff(np.array([100, 200]), np.array([1.0, 2.0]))
    np.testing.assert_allclose(vals, [50.0, 50.0])
    # convention: tau_int = 1/2 + sum_{k>=1} rho(k) -> N_eff = N/(2 tau)
    rho = np.array([1.0, 0.5, 0.25, 0.125, 0.0, 0.0])
    tau = tau_int(rho, c=1e9)  # no early window stop: 0.5 + 0.5+0.25+0.125 = 1.375
    assert tau == pytest.approx(1.375)
    assert n_eff(1000, tau) == pytest.approx(1000.0 / (2 * 1.375))


def test_tau_int_synthetic_ar1_known_value():
    """AR(1) rho(k)=phi^|k| => tau_int = (1+phi)/(2(1-phi))."""
    phi = 0.8
    tau_exact = (1 + phi) / (2 * (1 - phi))  # 4.5
    rng = np.random.default_rng(12345)
    n = 200000
    burn = 2000
    eps = rng.normal(size=n + burn)
    x = np.empty(n + burn)
    x[0] = eps[0] / np.sqrt(1 - phi**2)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + eps[t]
    x = x[burn:]
    est = estimate_tau(x, c=6.0, warn=False)
    assert est["tau"] == pytest.approx(tau_exact, rel=0.10)
    # deterministic analytic rho tail also gives the exact sum with c large
    rho = phi ** np.arange(0, 200)
    assert tau_int(rho, c=1e9) == pytest.approx(tau_exact, rel=1e-10)
    # stricter with fixed seed and enough data
    assert abs(est["tau"] - tau_exact) < 0.25


def test_tau_int_window_and_run_length_warning():
    # a slow synthetic series: N=500 is much shorter than 1000*tau
    rng = np.random.default_rng(7)
    phi = 0.9
    tau_exact = (1 + phi) / (2 * (1 - phi))  # 9.5
    x = np.zeros(500)
    for t in range(1, len(x)):
        x[t] = phi * x[t - 1] + rng.normal()
    est_short = estimate_tau(x, c=6.0, warn=False)
    assert est_short["run_length_ok"] is False
    assert est_short["n_eff"] == pytest.approx(len(x) / (2 * est_short["tau"]))
    assert "1000" in est_short["warning"]
    with pytest.warns(UserWarning, match="run length"):
        estimate_tau(x, c=6.0, warn=True, label="short")
    info = tau_int_with_info(phi ** np.arange(0, 300), c=6.0)
    assert info["converged"] is True
    # window stops at first w >= 6*tau
    assert info["window"] >= 6.0 * info["tau"] - 1e-9


# ---------------------------------------------------------------------------
# Exact 4x4 enumeration vs each algorithm at T=2.3
# ---------------------------------------------------------------------------
def test_exact_4x4_enumeration_matches_all_algorithms():
    T = 2.3
    ex = exact_4x4(T)
    assert ex["E_per_spin_exact"] == pytest.approx(-1.5413, abs=1e-3)
    L = 4
    nn = neighbors(L)
    n_seeds = 3
    n_samples = 60000
    for m_idx, name in enumerate(NAMES):
        means, sigmas = [], []
        for s_idx in range(n_seeds):
            seed = derive_seed(SEED + 77, "pytest_validation", name, s_idx)
            E, absM, U, Uc, A, K = simulate_detailed(
                L, nn, T, m_idx, 1000, n_samples, 1, seed)
            tauE = estimate_tau(E, warn=False)["tau"]
            varE = np.var(E, ddof=1)
            means.append(float(np.mean(E)))
            sigmas.append(float(np.sqrt(2 * tauE * varE / n_samples)))
            # spin overlap exists for all; cluster overlap only for Wolff
            assert np.all((U >= 0) & (U <= 1))
            if m_idx == 1:
                assert np.all(np.isfinite(Uc))
            else:
                assert np.all(np.isnan(Uc))
        combined = float(np.mean(means))
        sigma_comb = float(np.sqrt(np.sum(np.square(sigmas))) / n_seeds)
        zscore = (combined - ex["E_per_spin_exact"]) / sigma_comb
        assert abs(zscore) < 2.5, (name, combined, ex["E_per_spin_exact"], sigma_comb, zscore)


# ---------------------------------------------------------------------------
# Overlap definition: same spin overlap for all three methods
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m_idx", [0, 1, 2])
def test_simulate_detailed_matches_manual_overlap_definition(m_idx):
    L = 4
    T = 2.3
    nn = neighbors(L)
    thermal, samples, seed = 20, 6, 4242 + m_idx
    E, absM, U, Uc, A, K = simulate_detailed(L, nn, T, m_idx, thermal, samples, 1, seed)

    # Replicate the same seeded chain manually to verify overlap definitions.
    seed_rng(seed)
    s = np.ones(L * L, dtype=np.int8)
    last_mask = np.zeros(L * L, dtype=np.bool_)
    def update(s):
        if m_idx == 0:
            return metropolis(s, nn, T)
        if m_idx == 1:
            return wolff(s, nn, T)
        swendsen_wang(s, nn, T)
        return None
    for _ in range(thermal):
        mask = update(s)
        if m_idx == 1:
            last_mask = mask
    for t in range(samples):
        old = s.copy()
        old_mask = last_mask.copy()
        mask = update(s)
        if m_idx == 1:
            last_mask = mask
        spin_overlap = float(np.mean(old == s))
        assert U[t] == pytest.approx(spin_overlap)
        assert absM[t] == pytest.approx(abs(float(np.mean(s))))
        if m_idx == 1:
            assert Uc[t] == pytest.approx(float(np.mean(old_mask & last_mask)))
            assert K[t] == pytest.approx(float(np.mean(last_mask)))
        else:
            assert np.isnan(Uc[t]) and np.isnan(K[t])
    assert np.all(np.isfinite(U))


def test_simulate_wrapper_uses_spin_overlap_and_abs_magnetization():
    L = 8
    nn = neighbors(L)
    for m in range(3):
        E1, M1, U1, A1, K1 = simulate(L, nn, 2.3, m, 50, 20, 1, 111 + m)
        E2, absM2, U2, Uc2, A2, K2 = simulate_detailed(L, nn, 2.3, m, 50, 20, 1, 111 + m)
        np.testing.assert_allclose(E1, E2)
        np.testing.assert_allclose(M1, absM2)
        np.testing.assert_allclose(U1, U2)  # spin overlap, not Wolff cluster overlap
        if m == 1:
            assert not np.allclose(U1, Uc2)


# ---------------------------------------------------------------------------
# Wolff sweep-equivalent conversion
# ---------------------------------------------------------------------------
def test_wolff_sweep_equivalent_conversion():
    L = 8
    nn = neighbors(L)
    E, absM, U, Uc, A, K = simulate_detailed(L, nn, float(TC), 1, 200, 1500, 1, 987)
    rec = summarize_series(E, absM, U, Uc, A, K, L, TC, 1, 200, 1500, 987)
    f = float(np.mean(K))
    assert 0 < f < 1
    assert rec["sweep_factor"] == pytest.approx(f)
    assert rec["tau_E_sweep"] == pytest.approx(rec["tau_E_native"] * f)
    assert rec["tau_M_sweep"] == pytest.approx(rec["tau_M_native"] * f)
    # Metropolis/SW have sweep factor 1
    for m in (0, 2):
        E, absM, U, Uc, A, K = simulate_detailed(L, nn, float(TC), m, 100, 300, 1, 5 + m)
        r = summarize_series(E, absM, U, Uc, A, K, L, TC, m, 100, 300, 5 + m)
        assert r["sweep_factor"] == 1.0
        assert r["tau_E_sweep"] == pytest.approx(r["tau_E_native"])


def test_method_index_aliases():
    assert method_index("Metropolis") == 0
    assert method_index("wolff") == 1
    assert method_index("Swendsen–Wang") == 2
    assert method_index("swendsen_wang") == 2
    assert method_index(2) == 2


# ---------------------------------------------------------------------------
# Fit and checkpoint tests
# ---------------------------------------------------------------------------
def test_power_law_fit_recovers_exponent():
    L = np.array([8, 12, 16, 24, 32], dtype=float)
    tau = 0.03 * L**2.17
    fit = fit_power_law(L, tau)
    assert fit["z"] == pytest.approx(2.17, rel=1e-10)


def test_checkpoint_store_resume(tmp_path):
    store = CheckpointStore(tmp_path / "ckpt")
    calls = {"n": 0}
    def work():
        calls["n"] += 1
        return {"value": 42, "x": 1.5}
    r1 = store.run_or_load("some_key", work)
    r2 = store.run_or_load("some_key", work)
    assert r1 == r2 == {"value": 42, "x": 1.5}
    assert calls["n"] == 1
    store2 = CheckpointStore(tmp_path / "ckpt", force=True)
    store2.run_or_load("some_key", work)
    assert calls["n"] == 2


def test_quick_config_is_small():
    cfg = MODES["quick"]
    assert cfg["max_samples"] <= 200000
    assert max(cfg["tau_sizes"]) <= 24
    assert cfg["time_budget_default"] <= 300
