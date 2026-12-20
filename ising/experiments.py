"""Benchmark experiments A-E, validation, equilibrium scan, ACF, animations.

All numbers written to results/*.csv / *.json come from simulation outputs
stored in resumable checkpoints.  Every run receives an explicit seed derived
from the base seed, condition tag, algorithm and seed index.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .core import (
    TC, NAMES, METHOD_KEYS, SEED, neighbors, simulate_detailed, run_updates,
    trajectory, wolff, energy, method_index,
)
from .stats import (
    acf, estimate_tau, tau_int, n_eff, bootstrap_mean, fit_power_law_bootstrap,
)
from .util import CheckpointStore, save_json, load_json, collect_metadata

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------
# Mode configurations
# ----------------------------------------------------------------------------
MODES = {
    "quick": {
        "mode": "quick",
        "label": "QUICK MODE - preliminary (sandbox)",
        "n_seeds": 3,
        # A: tau(T), Metropolis.  Quick uses a smaller lattice; full uses L=32.
        "tau_T_L": 16,
        "tau_T_temps": [1.8, 2.0, 2.1, 2.2, 2.25, TC, 2.3, 2.35, 2.4, 2.5, 2.8, 3.2],
        # B: tau(L) at Tc.  Quick uses a subset of the full lattice sizes.
        "tau_sizes": [8, 12, 16, 24],
        "hot_T": 3.5,
        # adaptive chain control
        "pilot_thermal": 700,
        "pilot_samples": 2500,
        "thermal_factor": 20.0,
        "min_thermal": 500,
        "run_factor": 1050.0,
        "min_samples": 2500,
        "max_samples": 150000,
        "max_attempts": 5,
        # C: timing microbenchmark
        "timing_updates": 4000,
        "timing_repeats": 3,
        "timing_thermal": 500,
        "target_error": 1e-3,
        # D: memory
        "memory_Ls": [8, 16, 24],
        "memory_scaling_Ls": [128],
        "memory_updates": 2000,
        "memory_scaling_updates": 300,
        "memory_obs_samples": 1000,
        "memory_config_samples": 50,
        # equilibrium / overlap scan (existing notebook figure reproduction)
        "eq_Ls": [8, 16],
        "eq_temps": [1.7, 1.9, 2.1, 2.2, TC, 2.35, 2.5, 2.8, 3.2],
        "eq_thermal": 800,
        "eq_samples": 2500,
        "eq_lag": 2,
        "eq_seeds": 3,
        # 4x4 validation
        "validation_samples": 60000,
        "validation_thermal": 1000,
        # E: low-temperature control
        "lowT_L": 16,
        "lowT_T": 1.7,
        # figures
        "acf_L": 16,
        "anim_L": 16,
        "anim_frames": 100,
        "snapshot_L": 16,
        "time_budget_default": 285.0,
    },
    "full": {
        "mode": "full",
        "label": "FULL MODE (publication-quality target)",
        "n_seeds": 3,
        "tau_T_L": 32,
        "tau_T_temps": [1.8, 1.9, 2.0, 2.1, 2.15, 2.2, 2.25, TC, 2.3, 2.35,
                        2.4, 2.45, 2.5, 2.6, 2.8, 3.0, 3.2],
        "tau_sizes": [8, 12, 16, 24, 32, 48],
        "hot_T": 3.5,
        "pilot_thermal": 1500,
        "pilot_samples": 5000,
        "thermal_factor": 20.0,
        "min_thermal": 1000,
        "run_factor": 1200.0,
        "min_samples": 5000,
        "max_samples": 3000000,
        "max_attempts": 4,
        "timing_updates": 8000,
        "timing_repeats": 3,
        "timing_thermal": 1200,
        "target_error": 1e-3,
        "memory_Ls": [8, 12, 16, 24, 32, 48],
        "memory_scaling_Ls": [256],
        "memory_updates": 5000,
        "memory_scaling_updates": 500,
        "memory_obs_samples": 1000,
        "memory_config_samples": 50,
        "eq_Ls": [16, 32],
        "eq_temps": [1.7, 1.9, 2.1, 2.2, TC, 2.35, 2.5, 2.8, 3.2],
        "eq_thermal": 1500,
        "eq_samples": 6000,
        "eq_lag": 2,
        "eq_seeds": 3,
        "validation_samples": 150000,
        "validation_thermal": 1500,
        "lowT_L": 32,
        "lowT_T": 1.7,
        "acf_L": 32,
        "anim_L": 32,
        "anim_frames": 150,
        "snapshot_L": 32,
        "time_budget_default": 21600.0,
    },
}


class TimeBudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, seconds):
        self.seconds = float(seconds) if seconds else 0.0
        self.t0 = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0

    def require(self, label=""):
        if self.seconds and self.elapsed() > self.seconds:
            raise TimeBudgetExceeded(
                f"time budget {self.seconds:.0f}s exceeded before {label}; "
                "completed work is checkpointed - rerun to resume"
            )


def derive_seed(base, *parts):
    """Deterministic 31-bit seed from base seed and condition labels."""
    h = hashlib.sha256(("|".join([str(base)] + [str(p) for p in parts])).encode()).digest()
    return int.from_bytes(h[:4], "little") % (2**31 - 1)


def _key(*parts):
    return "__".join(str(p) for p in parts)


def _fmt_T(T):
    return f"T{float(T):.6f}"


# ----------------------------------------------------------------------------
# CSV helpers
# ----------------------------------------------------------------------------
def flatten_record(rec, prefix=""):
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            out.update(flatten_record(v, prefix + k + "_"))
        elif isinstance(v, (list, tuple, np.ndarray)):
            if isinstance(v, np.ndarray):
                v = v.tolist()
            out[prefix + k] = json.dumps(v)
        else:
            out[prefix + k] = v
    return out


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# Adaptive single chain with pilot + checkpoint/extension
# ----------------------------------------------------------------------------
def summarize_series(E, absM, U_spin, U_cluster, A, K, L, T, method_idx,
                     thermal, samples, seed, extra=None):
    tauE = estimate_tau(E, warn=False)
    tauM = estimate_tau(absM, warn=False)
    f = float(np.nanmean(K)) if method_idx == 1 else 1.0
    tauE_sweep = tauE["tau"] * f if np.isfinite(tauE["tau"]) else np.nan
    tauM_sweep = tauM["tau"] * f if np.isfinite(tauM["tau"]) else np.nan
    max_tau = float(np.nanmax([tauE["tau"], tauM["tau"]]))
    n_over_tau = samples / max_tau if max_tau > 0 else np.nan
    run_ok = bool(samples >= 1000.0 * max_tau and tauE["converged"] and tauM["converged"])
    warnings = []
    if not tauE["converged"]:
        warnings.append("tau_E window not converged")
    if not tauM["converged"]:
        warnings.append("tau_M window not converged")
    if samples < 1000.0 * max_tau:
        warnings.append(
            f"run length {samples} < 1000*max(tau) = {1000.0 * max_tau:.0f} "
            f"(N/tau_max={n_over_tau:.1f})")
    rec = {
        "L": int(L), "T": float(T), "method": NAMES[method_idx],
        "method_key": METHOD_KEYS[method_idx], "method_idx": int(method_idx),
        "seed": int(seed), "thermal": int(thermal), "samples": int(samples),
        "E_mean": float(np.mean(E)), "E_var": float(np.var(E, ddof=1)),
        "absM_mean": float(np.mean(absM)), "absM_var": float(np.var(absM, ddof=1)),
        "U_spin_mean": float(np.mean(U_spin)), "U_spin_var": float(np.var(U_spin, ddof=1)),
        "U_cluster_mean": float(np.mean(U_cluster)) if method_idx == 1 else np.nan,
        "U_cluster_var": float(np.var(U_cluster, ddof=1)) if method_idx == 1 else np.nan,
        "A_mean": float(np.mean(A)) if method_idx == 0 else np.nan,
        "K_mean": f if method_idx == 1 else np.nan,
        "sweep_factor": f,
        "tau_E_native": tauE["tau"], "tau_E_sweep": tauE_sweep,
        "tau_E_sem_diag": tauE["tau_err"], "tau_E_window": tauE["window"],
        "tau_E_converged": tauE["converged"],
        "n_over_tau_E": tauE["n_over_tau"], "n_eff_E": tauE["n_eff"],
        "tau_M_native": tauM["tau"], "tau_M_sweep": tauM_sweep,
        "tau_M_sem_diag": tauM["tau_err"], "tau_M_window": tauM["window"],
        "tau_M_converged": tauM["converged"],
        "n_over_tau_M": tauM["n_over_tau"], "n_eff_M": tauM["n_eff"],
        "n_over_tau_max": float(n_over_tau),
        "run_length_ok": run_ok,
        "warning": "; ".join(warnings),
    }
    if extra:
        rec.update(extra)
    return rec


def _pilot_for(cfg, store, budget, analysis, tag, L, nn, T, method_idx, base_seed):
    key = _key("pilot", cfg["mode"], analysis, tag, METHOD_KEYS[method_idx], f"L{L}")
    rec = store.get(key)
    if rec is None:
        budget.require(key)
        seed = derive_seed(base_seed, "pilot", analysis, tag, METHOD_KEYS[method_idx], L)
        E, absM, U, Uc, A, K = simulate_detailed(
            L, nn, float(T), method_idx, int(cfg["pilot_thermal"]),
            int(cfg["pilot_samples"]), 1, int(seed))
        tauE = estimate_tau(E, warn=False)
        tauM = estimate_tau(absM, warn=False)
        rec = {
            "analysis": analysis, "tag": tag, "L": int(L), "T": float(T),
            "method": METHOD_KEYS[method_idx], "seed": int(seed),
            "thermal": int(cfg["pilot_thermal"]),
            "samples": int(cfg["pilot_samples"]),
            "tau_E_native": tauE["tau"], "tau_M_native": tauM["tau"],
            "tau_E_converged": tauE["converged"],
            "tau_M_converged": tauM["converged"],
        }
        store.put(key, rec)
    return rec


def adaptive_chain(cfg, store, budget, analysis, tag, L, nn, T, method_idx,
                   seed_idx, base_seed):
    """Run a chain with pilot-estimated thermalization/production lengths.

    Production is extended (rerun from scratch with the same explicit seed)
    when N < 1000*max(tau_E, tau_M) and the mode's sample cap allows it.
    """
    key_prefix = _key(analysis, tag, METHOD_KEYS[method_idx], f"L{L}")
    pilot = _pilot_for(cfg, store, budget, analysis, tag, L, nn, T, method_idx, base_seed)
    tau_pilot = float(np.nanmax([pilot["tau_E_native"], pilot["tau_M_native"]]))
    if not np.isfinite(tau_pilot) or tau_pilot <= 0:
        tau_pilot = 1.0
    thermal = int(max(cfg["min_thermal"], round(cfg["thermal_factor"] * tau_pilot)))
    samples = int(np.clip(round(cfg["run_factor"] * tau_pilot),
                          cfg["min_samples"], cfg["max_samples"]))
    seed = derive_seed(base_seed, "prod", analysis, tag, METHOD_KEYS[method_idx], L, seed_idx)

    rec = None
    for attempt in range(int(cfg["max_attempts"])):
        ckey = _key("chain", cfg["mode"], key_prefix, f"s{seed_idx}",
                    f"a{attempt}", f"n{samples}", f"th{thermal}")
        cached = store.get(ckey)
        if cached is not None:
            rec = cached
        else:
            budget.require(ckey)
            t0 = time.perf_counter()
            E, absM, U, Uc, A, K = simulate_detailed(
                L, nn, float(T), method_idx, thermal, samples, 1, int(seed))
            wall = time.perf_counter() - t0
            rec = summarize_series(
                E, absM, U, Uc, A, K, L, T, method_idx, thermal, samples, seed,
                extra={"analysis": analysis, "tag": tag, "seed_idx": int(seed_idx),
                       "attempt": int(attempt), "production_wall_s": wall,
                       "pilot_tau_E": pilot["tau_E_native"],
                       "pilot_tau_M": pilot["tau_M_native"]})
            store.put(ckey, rec)

        max_tau = float(np.nanmax([rec["tau_E_native"], rec["tau_M_native"]]))
        converged = bool(rec["tau_E_converged"] and rec["tau_M_converged"])
        need_more = (not converged) or (samples < 1000.0 * max_tau)
        if not need_more or attempt == int(cfg["max_attempts"]) - 1 or samples >= cfg["max_samples"]:
            return rec
        new_samples = int(np.ceil(cfg["run_factor"] * max_tau))
        if new_samples <= samples:
            new_samples = int(np.ceil(1.5 * samples))
        new_samples = int(min(cfg["max_samples"], new_samples))
        new_thermal = max(thermal, int(max(cfg["min_thermal"],
                                           round(cfg["thermal_factor"] * max_tau))))
        if new_samples == samples and new_thermal == thermal:
            return rec
        samples, thermal = new_samples, new_thermal
    return rec


# ----------------------------------------------------------------------------
# Analysis A: tau vs T (Metropolis)
# ----------------------------------------------------------------------------
def run_tau_vs_T(cfg, store, budget, base_seed):
    L = int(cfg["tau_T_L"])
    nn = neighbors(L)
    rows = []
    for T in cfg["tau_T_temps"]:
        for s_idx in range(int(cfg["n_seeds"])):
            tag = _fmt_T(T)
            rec = adaptive_chain(cfg, store, budget, "tau_T", tag, L, nn, float(T),
                                 0, s_idx, base_seed)
            rec["T_tag"] = tag
            rec["N"] = L * L
            rec["c_per_spin"] = L * L * rec["E_var"] / (float(T) ** 2)
            rows.append(flatten_record(rec))
    write_csv(ROOT / "results" / f"tau_vs_T_raw_{cfg['mode']}.csv", rows)
    # aggregate
    groups = {}
    for r in rows:
        groups.setdefault(float(r["T"]), []).append(r)
    summary = []
    for T in sorted(groups):
        rs = groups[T]
        def agg(key):
            b = bootstrap_mean([r[key] for r in rs], seed=base_seed)
            return b["mean"], b["sem"]
        tauE, tauE_s = agg("tau_E_native")
        tauM, tauM_s = agg("tau_M_native")
        c, c_s = agg("c_per_spin")
        acc, acc_s = agg("A_mean")
        e, _ = agg("E_mean")
        am, _ = agg("absM_mean")
        summary.append({
            "T": T, "L": L, "n_seeds": len(rs),
            "tau_E_mean": tauE, "tau_E_sem": tauE_s,
            "tau_M_mean": tauM, "tau_M_sem": tauM_s,
            "c_mean": c, "c_sem": c_s,
            "E_mean": e, "absM_mean": am,
            "acceptance_mean": acc, "acceptance_sem": acc_s,
            "run_length_ok_count": int(sum(bool(r["run_length_ok"]) for r in rs)),
            "n_over_tau_max_min": float(np.min([r["n_over_tau_max"] for r in rs])),
            "max_samples_used": int(max(r["samples"] for r in rs)),
        })
    write_csv(ROOT / "results" / f"tau_vs_T_summary_{cfg['mode']}.csv", summary)
    return summary


# ----------------------------------------------------------------------------
# Analysis B + C inputs: tau(L) at Tc and hot T, timing loops
# ----------------------------------------------------------------------------
def run_tau_vs_L(cfg, store, budget, base_seed, tag, T):
    rows = []
    for L in cfg["tau_sizes"]:
        nn = neighbors(L)
        for m_idx in range(3):
            for s_idx in range(int(cfg["n_seeds"])):
                rec = adaptive_chain(cfg, store, budget, "tau_L", tag, L, nn,
                                     float(T), m_idx, s_idx, base_seed)
                rec["T_tag"] = tag
                rec["N"] = L * L
                rec["c_per_spin"] = L * L * rec["E_var"] / (float(T) ** 2)
                rows.append(flatten_record(rec))
    suffix = "Tc" if tag == "Tc" else "hot"
    write_csv(ROOT / "results" / f"tau_vs_L_{suffix}_{cfg['mode']}.csv", rows)
    return rows


def run_timing(cfg, store, budget, base_seed, tag, T):
    rows = []
    updates = int(cfg["timing_updates"])
    for L in cfg["tau_sizes"]:
        nn = neighbors(L)
        for m_idx in range(3):
            for rep in range(int(cfg["timing_repeats"])):
                key = _key("timing", cfg["mode"], tag, METHOD_KEYS[m_idx], f"L{L}",
                           f"u{updates}", f"rep{rep}")
                rec = store.get(key)
                if rec is None:
                    budget.require(key)
                    seed = derive_seed(base_seed, "timing", tag, METHOD_KEYS[m_idx], L, rep)
                    eq_seed = derive_seed(base_seed, "timing_eq", tag, METHOD_KEYS[m_idx], L, rep)
                    s = np.ones(L * L, dtype=np.int8)
                    run_updates(s, nn, float(T), m_idx, int(cfg["timing_thermal"]), int(eq_seed))
                    s_run = s.copy()
                    t0 = time.perf_counter()
                    c0 = time.process_time()
                    acc = run_updates(s_run, nn, float(T), m_idx, updates, int(seed))
                    wall = time.perf_counter() - t0
                    cpu = time.process_time() - c0
                    rec = {
                        "L": int(L), "T": float(T), "T_tag": tag,
                        "method": NAMES[m_idx], "method_key": METHOD_KEYS[m_idx],
                        "rep": int(rep), "seed": int(seed), "updates": updates,
                        "wall_s": wall, "cpu_s": cpu,
                        "time_per_update_s": wall / updates,
                        "cpu_per_update_s": cpu / updates,
                        "ns_per_update": wall / updates * 1e9,
                        "acceptance_timing": float(acc) if m_idx == 0 else np.nan,
                        "jit_excluded": True,
                    }
                    store.put(key, rec)
                rows.append(flatten_record(rec))
    suffix = "Tc" if tag == "Tc" else "hot"
    write_csv(ROOT / "results" / f"timing_raw_{suffix}_{cfg['mode']}.csv", rows)
    return rows


def _flatten_chain_rows(rows):
    # rows from checkpoint are JSON-safe dicts; flatten_record leaves lists as strings
    out = []
    for r in rows:
        rr = {}
        for k, v in r.items():
            if isinstance(v, (list, dict)):
                rr[k] = json.dumps(v)
            else:
                rr[k] = v
        out.append(rr)
    return out


def aggregate_benchmark(cfg, tau_rows, timing_rows, T, tag, base_seed):
    tau_rows = _flatten_chain_rows(tau_rows)
    timing_rows = _flatten_chain_rows(timing_rows)
    target = float(cfg["target_error"])
    agg_rows, perseed_rows = [], []
    for L in cfg["tau_sizes"]:
        for m_idx in range(3):
            mk = METHOD_KEYS[m_idx]
            ts = sorted([r for r in tau_rows if int(r["L"]) == L and r["method_key"] == mk],
                        key=lambda r: int(r["seed_idx"]))
            tm = sorted([r for r in timing_rows if int(r["L"]) == L and r["method_key"] == mk],
                        key=lambda r: int(r["rep"]))
            if not ts or not tm:
                continue
            f = float(np.mean([r["K_mean"] for r in ts])) if m_idx == 1 else 1.0
            n_pair = min(len(ts), len(tm))
            ps = []
            for i in range(n_pair):
                tr, mr = ts[i], tm[i]
                tauE_s = float(tr["tau_E_native"]) * f
                tauM_s = float(tr["tau_M_native"]) * f
                t_upd = float(mr["time_per_update_s"])
                t_sweep = t_upd / f
                row = {
                    "T": float(T), "T_tag": tag, "L": int(L),
                    "method": NAMES[m_idx], "method_key": mk,
                    "seed_idx": int(tr["seed_idx"]), "seed": int(tr["seed"]),
                    "timing_seed": int(mr["seed"]),
                    "sweep_factor": f, "N": int(L * L),
                    "tau_E_native": float(tr["tau_E_native"]),
                    "tau_M_native": float(tr["tau_M_native"]),
                    "tau_E_sweep": tauE_s, "tau_M_sweep": tauM_s,
                    "time_per_update_s": t_upd, "cpu_per_update_s": float(mr["cpu_per_update_s"]),
                    "time_per_sweep_equiv_s": t_sweep,
                    "ns_per_spin_attempt_equiv": t_sweep / (L * L) * 1e9,
                    "time_per_ind_sample_E_s": t_sweep * 2.0 * tauE_s,
                    "time_per_ind_sample_M_s": t_sweep * 2.0 * tauM_s,
                    "time_to_target_E_s": (2.0 * tauE_s * float(tr["E_var"]) / target**2) * t_sweep,
                    "time_to_target_M_s": (2.0 * tauM_s * float(tr["absM_var"]) / target**2) * t_sweep,
                    "E_var": float(tr["E_var"]), "M_var": float(tr["absM_var"]),
                    "acceptance": float(tr["A_mean"]) if m_idx == 0 else np.nan,
                    "run_length_ok": bool(tr["run_length_ok"]),
                }
                ps.append(row)
            perseed_rows.extend(ps)
            def bm(key):
                b = bootstrap_mean([p[key] for p in ps], seed=derive_seed(base_seed, "agg", tag, mk, L))
                return b["mean"], b["sem"]
            def bm_raw(key):
                b = bootstrap_mean([float(r[key]) for r in ts], seed=base_seed)
                return b["mean"], b["sem"]
            out = {
                "T": float(T), "T_tag": tag, "L": int(L), "N": int(L * L),
                "method": NAMES[m_idx], "method_key": mk, "n_seeds": len(ps),
                "sweep_factor": f,
                "target_error": target,
                "tau_E_native_mean": bm_raw("tau_E_native")[0],
                "tau_E_native_sem": bm_raw("tau_E_native")[1],
                "tau_M_native_mean": bm_raw("tau_M_native")[0],
                "tau_M_native_sem": bm_raw("tau_M_native")[1],
                "tau_E_sweep_mean": float(np.mean([p["tau_E_sweep"] for p in ps])),
                "tau_E_sweep_sem": float(np.std([p["tau_E_sweep"] for p in ps], ddof=1) / np.sqrt(len(ps))) if len(ps) > 1 else np.nan,
                "tau_M_sweep_mean": float(np.mean([p["tau_M_sweep"] for p in ps])),
                "tau_M_sweep_sem": float(np.std([p["tau_M_sweep"] for p in ps], ddof=1) / np.sqrt(len(ps))) if len(ps) > 1 else np.nan,
                "K_mean": float(np.nanmean([r["K_mean"] for r in ts])) if m_idx == 1 else np.nan,
                "acceptance_mean": float(np.nanmean([r["A_mean"] for r in ts])) if m_idx == 0 else np.nan,
                "E_mean": float(np.mean([r["E_mean"] for r in ts])),
                "absM_mean": float(np.mean([r["absM_mean"] for r in ts])),
                "E_var_mean": float(np.mean([r["E_var"] for r in ts])),
                "M_var_mean": float(np.mean([r["absM_var"] for r in ts])),
                "samples_mean": float(np.mean([r["samples"] for r in ts])),
                "thermal_mean": float(np.mean([r["thermal"] for r in ts])),
                "run_length_ok_seeds": int(sum(bool(r["run_length_ok"]) for r in ts)),
                "time_per_update_s_mean": bm_raw_timing(timing_rows, L, mk, "time_per_update_s")[0],
                "time_per_update_s_sem": bm_raw_timing(timing_rows, L, mk, "time_per_update_s")[1],
                "cpu_per_update_s_mean": bm_raw_timing(timing_rows, L, mk, "cpu_per_update_s")[0],
                "cpu_per_update_s_sem": bm_raw_timing(timing_rows, L, mk, "cpu_per_update_s")[1],
                "ns_per_update_mean": bm_raw_timing(timing_rows, L, mk, "ns_per_update")[0],
                "time_per_sweep_equiv_s_mean": bm("time_per_sweep_equiv_s")[0],
                "time_per_sweep_equiv_s_sem": bm("time_per_sweep_equiv_s")[1],
                "ns_per_spin_attempt_equiv_mean": bm("ns_per_spin_attempt_equiv")[0],
                "ns_per_spin_attempt_equiv_sem": bm("ns_per_spin_attempt_equiv")[1],
                "time_per_ind_sample_E_s_mean": bm("time_per_ind_sample_E_s")[0],
                "time_per_ind_sample_E_s_sem": bm("time_per_ind_sample_E_s")[1],
                "time_per_ind_sample_M_s_mean": bm("time_per_ind_sample_M_s")[0],
                "time_per_ind_sample_M_s_sem": bm("time_per_ind_sample_M_s")[1],
                "time_to_target_E_s_mean": bm("time_to_target_E_s")[0],
                "time_to_target_E_s_sem": bm("time_to_target_E_s")[1],
                "time_to_target_M_s_mean": bm("time_to_target_M_s")[0],
                "time_to_target_M_s_sem": bm("time_to_target_M_s")[1],
            }
            agg_rows.append(out)
    write_csv(ROOT / "results" / f"benchmark_perseed_{tag}_{cfg['mode']}.csv", perseed_rows)
    write_csv(ROOT / "results" / f"benchmark_{tag}_{cfg['mode']}.csv", agg_rows)
    return agg_rows, perseed_rows


def bm_raw_timing(timing_rows, L, mk, key):
    vals = [float(r[key]) for r in timing_rows
            if int(r["L"]) == L and r["method_key"] == mk]
    if not vals:
        return np.nan, np.nan
    b = bootstrap_mean(vals, seed=0)
    return b["mean"], b["sem"]


# ----------------------------------------------------------------------------
# Fits: z (tau ~ L^z) and cost exponents
# ----------------------------------------------------------------------------
def fit_tau_exponents(cfg, raw_rows, tag, suffix):
    raw_rows = _flatten_chain_rows(raw_rows)
    fit_rows = []
    for m_idx in range(3):
        mk = METHOD_KEYS[m_idx]
        for obs in ("E", "M"):
            seed_taus = {}
            for L in cfg["tau_sizes"]:
                vals = [float(r[f"tau_{obs}_sweep"]) for r in raw_rows
                        if int(r["L"]) == L and r["method_key"] == mk
                        and np.isfinite(float(r[f"tau_{obs}_sweep"]))]
                seed_taus[L] = vals
            if any(len(v) == 0 for v in seed_taus.values()):
                continue
            fit = fit_power_law_bootstrap(
                cfg["tau_sizes"], seed_taus, n_boot=2000,
                seed=derive_seed(SEED, "zfit", suffix, mk, obs))
            fit_rows.append({
                "T_tag": tag, "method": NAMES[m_idx], "method_key": mk,
                "observable": obs, "unit": "sweep_equivalent" if m_idx == 1 else "sweep",
                "z": fit["z"], "z_err": fit["z_err"],
                "z_ci_lo": fit["z_ci_lo"], "z_ci_hi": fit["z_ci_hi"],
                "z_ols_err": fit["z_ols_err"], "intercept": fit["intercept"],
                "L_min": min(cfg["tau_sizes"]), "L_max": max(cfg["tau_sizes"]),
                "n_sizes": len(cfg["tau_sizes"]),
                "L_list": json.dumps([int(x) for x in cfg["tau_sizes"]]),
                "n_seeds": fit["n_seeds"], "n_boot": fit["n_boot"],
                "preliminary": cfg["mode"] == "quick",
            })
    write_csv(ROOT / "results" / f"z_fits_{suffix}_{cfg['mode']}.csv", fit_rows)
    return fit_rows


def fit_cost_exponents(cfg, perseed_rows, tag, base_seed):
    cost_rows = []
    for obs in ("E", "M"):
        for m_idx in range(3):
            mk = METHOD_KEYS[m_idx]
            seed_cost = {}
            for L in cfg["tau_sizes"]:
                vals = [float(r[f"time_per_ind_sample_{obs}_s"])
                        for r in perseed_rows
                        if int(r["L"]) == L and r["method_key"] == mk
                        and np.isfinite(float(r[f"time_per_ind_sample_{obs}_s"]))]
                seed_cost[L] = vals
            if any(len(v) == 0 for v in seed_cost.values()):
                continue
            fit = fit_power_law_bootstrap(
                cfg["tau_sizes"], seed_cost, n_boot=2000,
                seed=derive_seed(base_seed, "costfit", tag, mk, obs))
            cost_rows.append({
                "T_tag": tag, "method": NAMES[m_idx], "method_key": mk,
                "observable": obs, "exponent": fit["z"], "exponent_err": fit["z_err"],
                "exponent_ci_lo": fit["z_ci_lo"], "exponent_ci_hi": fit["z_ci_hi"],
                "exponent_ols_err": fit["z_ols_err"], "prefactor": fit["intercept"],
                "L_min": min(cfg["tau_sizes"]), "L_max": max(cfg["tau_sizes"]),
                "n_sizes": len(cfg["tau_sizes"]),
                "n_seeds": fit["n_seeds"], "n_boot": fit["n_boot"],
                "preliminary": cfg["mode"] == "quick",
            })
    write_csv(ROOT / "results" / f"cost_fits_{tag}_{cfg['mode']}.csv", cost_rows)
    return cost_rows


# ----------------------------------------------------------------------------
# D: Memory (fresh subprocess per condition)
# ----------------------------------------------------------------------------
def run_memory(cfg, store, budget, base_seed):
    worker = ROOT / "scripts" / "memory_worker.py"
    env = os.environ.copy()
    env.update({"NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    conditions = []
    for L in cfg["memory_Ls"]:
        conditions.append((L, int(cfg["memory_updates"]), "benchmark"))
    for L in cfg.get("memory_scaling_Ls", []):
        conditions.append((L, int(cfg["memory_scaling_updates"]), "scaling"))
    rows = []
    for L, updates, role in conditions:
        for m_idx in range(3):
            mk = METHOD_KEYS[m_idx]
            key = _key("memory", cfg["mode"], mk, f"L{L}", role)
            rec = store.get(key)
            if rec is None:
                budget.require(key)
                cmd = [
                    sys.executable, str(worker), "--L", str(L), "--method", mk,
                    "--T", repr(float(TC)), "--seed",
                    str(derive_seed(base_seed, "memory", mk, L)),
                    "--updates", str(updates),
                    "--obs-samples", str(cfg["memory_obs_samples"]),
                    "--config-samples", str(cfg["memory_config_samples"]),
                ]
                cp = subprocess.run(cmd, capture_output=True, text=True,
                                    timeout=300, env=env, cwd=str(ROOT))
                if cp.returncode != 0:
                    raise RuntimeError(f"memory worker failed L={L} {mk}: {cp.stderr[-1000:]}")
                rec = json.loads(cp.stdout.strip().splitlines()[-1])
                rec["role"] = role
                rec["method"] = NAMES[m_idx]
                rec["method_key"] = mk
                store.put(key, rec)
            rec = dict(rec)
            rec["role"] = role
            rec["method"] = NAMES[m_idx]
            rec["method_key"] = mk
            rows.append(flatten_record(rec))
    write_csv(ROOT / "results" / f"memory_raw_{cfg['mode']}.csv", rows)
    return rows


def build_memory_summary(cfg, memory_rows, tau_rows):
    tau_rows = _flatten_chain_rows(tau_rows)
    target = float(cfg["target_error"])
    mem_by = {(int(r["L"]), r["method_key"]): r for r in memory_rows}
    out = []
    # Measured working memory rows (benchmark + scaling conditions)
    for r in memory_rows:
        L = int(r["L"])
        N = L * L
        row = dict(r)
        row["storage_role"] = "derived_storage"
        row["samples_for_neff1000_E"] = np.nan
        row["samples_for_neff1000_M"] = np.nan
        row["storage_obs_neff1000_E_mb"] = np.nan
        row["storage_cfg_neff1000_E_mb"] = np.nan
        row["samples_target_error_E"] = np.nan
        row["storage_obs_target_error_E_mb"] = np.nan
        row["storage_cfg_target_error_E_mb"] = np.nan
        row["samples_target_error_M"] = np.nan
        row["storage_obs_target_error_M_mb"] = np.nan
        row["storage_cfg_target_error_M_mb"] = np.nan
        # attach derived storage for benchmark sizes if tau exists
        ts = [t for t in tau_rows if int(t["L"]) == L and t["method_key"] == r["method_key"]]
        if ts:
            tauE = float(np.mean([float(t["tau_E_native"]) for t in ts]))
            tauM = float(np.mean([float(t["tau_M_native"]) for t in ts]))
            varE = float(np.mean([float(t["E_var"]) for t in ts]))
            varM = float(np.mean([float(t["absM_var"]) for t in ts]))
            sE, sM = 2 * tauE * 1000.0, 2 * tauM * 1000.0
            row.update({
                "samples_for_neff1000_E": sE,
                "samples_for_neff1000_M": sM,
                "storage_obs_neff1000_E_mb": sE * 16 / 2**20,
                "storage_cfg_neff1000_E_mb": sE * N / 2**20,
                "storage_obs_neff1000_M_mb": sM * 16 / 2**20,
                "storage_cfg_neff1000_M_mb": sM * N / 2**20,
                "samples_target_error_E": 2 * tauE * varE / target**2,
                "storage_obs_target_error_E_mb": 2 * tauE * varE / target**2 * 16 / 2**20,
                "storage_cfg_target_error_E_mb": 2 * tauE * varE / target**2 * N / 2**20,
                "samples_target_error_M": 2 * tauM * varM / target**2,
                "storage_obs_target_error_M_mb": 2 * tauM * varM / target**2 * 16 / 2**20,
                "storage_cfg_target_error_M_mb": 2 * tauM * varM / target**2 * N / 2**20,
            })
        out.append(row)
    # Add derived-storage-only rows for tau sizes that were not measured in a
    # fresh memory process (keeps the storage-vs-L plot on all benchmark Ls).
    seen = {(int(r["L"]), r["method_key"]) for r in memory_rows}
    tau_Ls = sorted({int(t["L"]) for t in tau_rows})
    for L in tau_Ls:
        N = L * L
        for m_idx, mk in enumerate(METHOD_KEYS):
            if (L, mk) in seen:
                continue
            ts = [t for t in tau_rows if int(t["L"]) == L and t["method_key"] == mk]
            if not ts:
                continue
            tauE = float(np.mean([float(t["tau_E_native"]) for t in ts]))
            tauM = float(np.mean([float(t["tau_M_native"]) for t in ts]))
            varE = float(np.mean([float(t["E_var"]) for t in ts]))
            varM = float(np.mean([float(t["absM_var"]) for t in ts]))
            sE, sM = 2 * tauE * 1000.0, 2 * tauM * 1000.0
            out.append({
                "role": "derived_only", "L": L, "method": NAMES[m_idx],
                "method_key": mk,
                "working_rss_delta_mb": np.nan, "peak_rss_mb": np.nan,
                "baseline_rss_mb": np.nan, "theoretical_workspace_bytes": np.nan,
                "tracemalloc_peak_update_loop_kb": np.nan,
                "samples_for_neff1000_E": sE, "samples_for_neff1000_M": sM,
                "storage_obs_neff1000_E_mb": sE * 16 / 2**20,
                "storage_cfg_neff1000_E_mb": sE * N / 2**20,
                "storage_obs_neff1000_M_mb": sM * 16 / 2**20,
                "storage_cfg_neff1000_M_mb": sM * N / 2**20,
                "samples_target_error_E": 2 * tauE * varE / target**2,
                "storage_obs_target_error_E_mb": 2 * tauE * varE / target**2 * 16 / 2**20,
                "storage_cfg_target_error_E_mb": 2 * tauE * varE / target**2 * N / 2**20,
                "samples_target_error_M": 2 * tauM * varM / target**2,
                "storage_obs_target_error_M_mb": 2 * tauM * varM / target**2 * 16 / 2**20,
                "storage_cfg_target_error_M_mb": 2 * tauM * varM / target**2 * N / 2**20,
            })
    write_csv(ROOT / "results" / f"memory_summary_{cfg['mode']}.csv", out)
    return out


# ----------------------------------------------------------------------------
# E: low-temperature control
# ----------------------------------------------------------------------------
def run_lowT_control(cfg, store, budget, base_seed):
    L = int(cfg["lowT_L"])
    nn = neighbors(L)
    rows = []
    for tag, T in (("T1.7", float(cfg["lowT_T"])), ("Tc", float(TC))):
        for s_idx in range(int(cfg["n_seeds"])):
            rec = adaptive_chain(cfg, store, budget, "lowT", tag, L, nn, T,
                                 0, s_idx, base_seed)
            rec["T_tag"] = tag
            rec["N"] = L * L
            rows.append(flatten_record(rec))
    write_csv(ROOT / "results" / f"lowT_control_raw_{cfg['mode']}.csv", rows)
    summary = []
    for tag in ("T1.7", "Tc"):
        rs = [r for r in rows if r["T_tag"] == tag]
        def bm(key):
            b = bootstrap_mean([float(r[key]) for r in rs], seed=base_seed)
            return b["mean"], b["sem"]
        acc = bm("A_mean"); tauE = bm("tau_E_native"); tauM = bm("tau_M_native")
        summary.append({
            "T_tag": tag, "T": float(rs[0]["T"]), "L": L, "n_seeds": len(rs),
            "acceptance_mean": acc[0], "acceptance_sem": acc[1],
            "tau_E_mean": tauE[0], "tau_E_sem": tauE[1],
            "tau_M_mean": tauM[0], "tau_M_sem": tauM[1],
            "E_mean": float(np.mean([float(r["E_mean"]) for r in rs])),
            "absM_mean": float(np.mean([float(r["absM_mean"]) for r in rs])),
            "samples_mean": float(np.mean([float(r["samples"]) for r in rs])),
            "run_length_ok_seeds": int(sum(bool(r["run_length_ok"]) for r in rs)),
        })
    write_csv(ROOT / "results" / f"lowT_control_summary_{cfg['mode']}.csv", summary)
    a17 = summary[0]; atc = summary[1]
    test = {
        "L": L,
        "acceptance_T1.7_mean": a17["acceptance_mean"],
        "acceptance_Tc_mean": atc["acceptance_mean"],
        "tau_E_T1.7_mean": a17["tau_E_mean"],
        "tau_E_Tc_mean": atc["tau_E_mean"],
        "acceptance_lower_at_1.7": bool(a17["acceptance_mean"] < atc["acceptance_mean"]),
        "tau_E_lower_at_1.7": bool(a17["tau_E_mean"] < atc["tau_E_mean"]),
        "hypothesis_supported": bool(a17["acceptance_mean"] < atc["acceptance_mean"]
                                     and a17["tau_E_mean"] < atc["tau_E_mean"]),
    }
    save_json(ROOT / "results" / f"lowT_control_test_{cfg['mode']}.json", test)
    return summary, test


# ----------------------------------------------------------------------------
# Exact 4x4 enumeration validation
# ----------------------------------------------------------------------------
def exact_4x4(T):
    L = 4
    nn = neighbors(L)
    all_s = (2 * ((np.arange(2**16, dtype=np.uint32)[:, None] >> np.arange(16)) & 1) - 1).astype(np.int8)
    all_E = -np.sum(all_s * (all_s[:, nn[:, 1]] + all_s[:, nn[:, 3]]), axis=1).astype(float)
    w = np.exp(-(all_E - all_E.min()) / T)
    z = w.sum()
    e_exact = float(np.dot(w, all_E) / z / 16)
    m_exact = float(np.dot(w, np.abs(all_s.mean(axis=1))) / z)
    e2_exact = float(np.dot(w, (all_E / 16) ** 2) / z)
    return {
        "L": 4, "T": float(T), "n_states": 65536,
        "E_per_spin_exact": e_exact, "absM_exact": m_exact,
        "E_var_exact": e2_exact - e_exact**2,
        "c_exact": 16 * (e2_exact - e_exact**2) / T**2,
    }


def run_validation(cfg, store, budget, base_seed):
    T = 2.3
    L = 4
    nn = neighbors(L)
    ex = exact_4x4(T)
    rows = []
    for m_idx in range(3):
        for s_idx in range(int(cfg["n_seeds"])):
            key = _key("validation4x4", cfg["mode"], METHOD_KEYS[m_idx], f"s{s_idx}")
            rec = store.get(key)
            if rec is None:
                budget.require(key)
                seed = derive_seed(base_seed, "validation4x4", METHOD_KEYS[m_idx], s_idx)
                E, absM, U, Uc, A, K = simulate_detailed(
                    L, nn, T, m_idx, int(cfg["validation_thermal"]),
                    int(cfg["validation_samples"]), 1, int(seed))
                rec = summarize_series(E, absM, U, Uc, A, K, L, T, m_idx,
                                       int(cfg["validation_thermal"]),
                                       int(cfg["validation_samples"]), seed,
                                       extra={"analysis": "validation4x4", "seed_idx": s_idx})
                store.put(key, rec)
            rows.append(flatten_record({**rec, "seed_idx": s_idx, "seed": rec["seed"]}))
    write_csv(ROOT / "results" / f"validation_4x4_raw_{cfg['mode']}.csv", rows)
    summary = []
    for m_idx in range(3):
        mk = METHOD_KEYS[m_idx]
        rs = [r for r in rows if r["method_key"] == mk]
        means = np.array([float(r["E_mean"]) for r in rs])
        sigmas = np.array([np.sqrt(2.0 * float(r["tau_E_native"]) * float(r["E_var"]) /
                                    int(r["samples"])) for r in rs])
        combined = float(means.mean())
        sigma_comb = float(np.sqrt(np.sum(sigmas**2)) / len(means))
        diff = combined - ex["E_per_spin_exact"]
        zscore = diff / sigma_comb if sigma_comb > 0 else np.nan
        summary.append({
            "method": NAMES[m_idx], "method_key": mk, "L": L, "T": T,
            "n_seeds": len(rs), "samples_per_seed": int(rs[0]["samples"]),
            "E_per_spin_exact": ex["E_per_spin_exact"],
            "E_per_spin_sim_mean": combined,
            "E_per_spin_sem": sigma_comb,
            "difference": diff,
            "zscore": float(zscore),
            "agrees_within_2sigma": bool(abs(zscore) <= 2.0) if np.isfinite(zscore) else False,
            "absM_exact": ex["absM_exact"],
            "absM_sim_mean": float(np.mean([float(r["absM_mean"]) for r in rs])),
            "mean_tau_E_native": float(np.mean([float(r["tau_E_native"]) for r in rs])),
            "run_length_ok_seeds": int(sum(bool(r["run_length_ok"]) for r in rs)),
        })
    write_csv(ROOT / "results" / f"validation_4x4_summary_{cfg['mode']}.csv", summary)
    save_json(ROOT / "results" / f"validation_4x4_exact_{cfg['mode']}.json", ex)
    return summary


# ----------------------------------------------------------------------------
# Equilibrium temperature scan (existing notebook observables + spin overlap)
# ----------------------------------------------------------------------------
def run_equilibrium(cfg, store, budget, base_seed):
    rows = []
    lag = int(cfg["eq_lag"])
    for L in cfg["eq_Ls"]:
        nn = neighbors(L)
        for m_idx in range(3):
            for T in cfg["eq_temps"]:
                for s_idx in range(int(cfg["eq_seeds"])):
                    key = _key("equilibrium", cfg["mode"], METHOD_KEYS[m_idx], f"L{L}",
                               _fmt_T(T), f"s{s_idx}")
                    rec = store.get(key)
                    if rec is None:
                        budget.require(key)
                        seed = derive_seed(base_seed, "equilibrium", METHOD_KEYS[m_idx],
                                           L, _fmt_T(T), s_idx)
                        thermal = int(cfg["eq_thermal"])
                        if m_idx == 1:
                            thermal = max(thermal, 4 * L * L)
                        E, absM, U, Uc, A, K = simulate_detailed(
                            L, nn, float(T), m_idx, thermal, int(cfg["eq_samples"]),
                            lag, int(seed))
                        rec = {
                            "L": L, "T": float(T), "T_tag": _fmt_T(T),
                            "method": NAMES[m_idx], "method_key": METHOD_KEYS[m_idx],
                            "seed_idx": s_idx, "seed": int(seed),
                            "thermal": thermal, "samples": int(cfg["eq_samples"]),
                            "lag": lag,
                            "E_mean": float(np.mean(E)),
                            "absM_mean": float(np.mean(absM)),
                            "c_per_spin": L * L * float(np.var(E, ddof=1)) / float(T)**2,
                            "U_spin_mean": float(np.mean(U)),
                            "U_spin_var": float(np.var(U, ddof=1)),
                            "U_cluster_mean": float(np.mean(Uc)) if m_idx == 1 else np.nan,
                            "U_cluster_var": float(np.var(Uc, ddof=1)) if m_idx == 1 else np.nan,
                            "A_mean": float(np.mean(A)) if m_idx == 0 else np.nan,
                            "K_mean": float(np.mean(K)) if m_idx == 1 else np.nan,
                        }
                        store.put(key, rec)
                    rows.append(flatten_record(rec))
    write_csv(ROOT / "results" / f"equilibrium_raw_{cfg['mode']}.csv", rows)
    groups = {}
    for r in rows:
        groups.setdefault((int(r["L"]), r["method_key"], float(r["T"])), []).append(r)
    summary = []
    for (L, mk, T), rs in sorted(groups.items()):
        out = {"L": L, "T": T, "method": rs[0]["method"], "method_key": mk,
               "n_seeds": len(rs)}
        for key in ("E_mean", "absM_mean", "c_per_spin", "U_spin_mean",
                    "U_spin_var", "U_cluster_mean", "U_cluster_var", "A_mean", "K_mean"):
            vals = [float(r[key]) for r in rs if not (isinstance(r[key], str) or
                    (isinstance(r[key], float) and np.isnan(r[key])))]
            out[key] = float(np.mean(vals)) if vals else np.nan
            out[key + "_sem"] = (float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                                 if len(vals) > 1 else np.nan)
        summary.append(out)
    write_csv(ROOT / "results" / f"equilibrium_summary_{cfg['mode']}.csv", summary)
    return summary


# ----------------------------------------------------------------------------
# ACF at Tc for three algorithms (long adaptive chain)
# ----------------------------------------------------------------------------
def run_acf_Tc(cfg, store, budget, base_seed):
    L = int(cfg["acf_L"])
    nn = neighbors(L)
    all_recs = {}
    for m_idx in range(3):
        recs = []
        for s_idx in range(int(cfg["n_seeds"])):
            key = _key("acfTc", cfg["mode"], METHOD_KEYS[m_idx], f"s{s_idx}")
            rec = store.get(key)
            if rec is None:
                budget.require(key)
                # pilot and adaptive production identical in spirit to adaptive_chain
                pilot = _pilot_for(cfg, store, budget, "acfTc", "Tc", L, nn, TC, m_idx, base_seed)
                tau_pil = max(pilot["tau_E_native"], pilot["tau_M_native"], 1.0)
                thermal = int(max(cfg["min_thermal"], round(cfg["thermal_factor"] * tau_pil)))
                samples = int(np.clip(round(cfg["run_factor"] * tau_pil),
                                      cfg["min_samples"], cfg["max_samples"]))
                seed = derive_seed(base_seed, "acfTc", METHOD_KEYS[m_idx], s_idx)
                for attempt in range(int(cfg["max_attempts"])):
                    E, absM, U, Uc, A, K = simulate_detailed(
                        L, nn, float(TC), m_idx, thermal, samples, 1, int(seed))
                    max_tau = max(estimate_tau(E, warn=False)["tau"],
                                  estimate_tau(absM, warn=False)["tau"])
                    if samples >= 1000.0 * max_tau or attempt == int(cfg["max_attempts"]) - 1 or samples >= cfg["max_samples"]:
                        break
                    new_n = int(min(cfg["max_samples"], max(np.ceil(cfg["run_factor"] * max_tau), np.ceil(1.5 * samples))))
                    new_th = max(thermal, int(round(cfg["thermal_factor"] * max_tau)))
                    if new_n == samples and new_th == thermal:
                        break
                    samples, thermal = new_n, new_th
                f = float(np.mean(K)) if m_idx == 1 else 1.0
                max_lag = int(min(samples // 2, max(200, round(12.0 * max_tau))))
                rhoE = acf(E, max_lag=max_lag)
                rhoM = acf(absM, max_lag=max_lag)
                rec = summarize_series(
                    E, absM, U, Uc, A, K, L, TC, m_idx, thermal, samples, seed,
                    extra={"analysis": "acfTc", "seed_idx": s_idx, "sweep_factor": f,
                           "max_lag": max_lag,
                           "rho_E": [float(x) for x in rhoE],
                           "rho_M": [float(x) for x in rhoM]})
                store.put(key, rec)
            recs.append(rec)
        all_recs[METHOD_KEYS[m_idx]] = recs
    save_acf_npz(cfg, L, all_recs)
    return all_recs


def save_acf_npz(cfg, L, all_recs):
    payload = {"L": np.array(L)}
    rows = []
    for mk, recs in all_recs.items():
        # interpolate individual ACFs onto the shortest common lag grid? keep per-seed
        # arrays with differing lengths: store each seed separately.
        for i, rec in enumerate(recs):
            payload[f"{mk}__s{i}__lag"] = np.arange(len(rec["rho_E"]), dtype=np.int64)
            payload[f"{mk}__s{i}__rho_E"] = np.array(rec["rho_E"], dtype=float)
            payload[f"{mk}__s{i}__rho_M"] = np.array(rec["rho_M"], dtype=float)
            payload[f"{mk}__s{i}__sweep_factor"] = np.array(rec["sweep_factor"])
            payload[f"{mk}__s{i}__tau_E_native"] = np.array(rec["tau_E_native"])
            payload[f"{mk}__s{i}__tau_M_native"] = np.array(rec["tau_M_native"])
            payload[f"{mk}__s{i}__samples"] = np.array(rec["samples"])
            rows.append({
                "method": NAMES[METHOD_KEYS.index(mk)], "method_key": mk,
                "seed_idx": i, "L": L, "samples": rec["samples"],
                "run_length_ok": rec["run_length_ok"],
                "sweep_factor": rec["sweep_factor"],
                "tau_E_native": rec["tau_E_native"], "tau_E_sweep": rec["tau_E_sweep"],
                "tau_M_native": rec["tau_M_native"], "tau_M_sweep": rec["tau_M_sweep"],
                "max_lag": rec["max_lag"],
            })
    np.savez_compressed(ROOT / "results" / f"acf_Tc_{cfg['mode']}.npz", **payload)
    write_csv(ROOT / "results" / f"acf_Tc_summary_{cfg['mode']}.csv", rows)


# ----------------------------------------------------------------------------
# Wolff cluster snapshot
# ----------------------------------------------------------------------------
def run_wolff_snapshot(cfg, store, budget, base_seed):
    L = int(cfg["snapshot_L"])
    key = _key("wolff_snapshot", cfg["mode"], f"L{L}")
    rec = store.get(key)
    path = ROOT / "results" / f"wolff_cluster_{cfg['mode']}.npz"
    if rec is None:
        budget.require(key)
        nn = neighbors(L)
        seed = derive_seed(base_seed, "wolff_snapshot", L)
        np.random.seed(seed % (2**32))
        s = np.ones(L * L, dtype=np.int8)
        for _ in range(500):
            wolff(s, nn, float(TC))
        before = s.copy()
        mask = wolff(s, nn, float(TC))
        after = s.copy()
        assert np.array_equal(before != after, mask)
        rec = {"L": L, "seed": int(seed), "cluster_fraction": float(mask.mean()),
               "before": before.tolist(), "mask": mask.astype(int).tolist(),
               "after": after.tolist()}
        store.put(key, rec)
    np.savez_compressed(path, L=np.array(L),
                        before=np.array(rec["before"], dtype=np.int8).reshape(L, L),
                        mask=np.array(rec["mask"], dtype=bool).reshape(L, L),
                        after=np.array(rec["after"], dtype=np.int8).reshape(L, L),
                        cluster_fraction=np.array(rec["cluster_fraction"]),
                        seed=np.array(rec["seed"]))
    return rec


# ----------------------------------------------------------------------------
# Metropolis animation trajectories (Tc vs T_hot)
# ----------------------------------------------------------------------------
def run_animation(cfg, store, budget, base_seed, tau_Tc, tau_hot):
    L = int(cfg["anim_L"])
    nframes = int(cfg["anim_frames"])
    T_hot = float(cfg["hot_T"])
    key = _key("animation", cfg["mode"], f"L{L}", f"n{nframes}")
    meta = store.get(key)
    ckpt_npz = ROOT / "results" / "checkpoints" / cfg["mode"] / "animation_trajectories.npz"
    pub_npz = ROOT / "results" / f"animation_{cfg['mode']}.npz"
    if meta is None or not ckpt_npz.exists():
        budget.require(key)
        nn = neighbors(L)
        s0 = np.random.default_rng(SEED + 21).choice(np.array([-1, 1], dtype=np.int8), size=L * L)
        seedT = derive_seed(base_seed, "animation", "Tc")
        seedH = derive_seed(base_seed, "animation", "hot")
        latT, MT, absMT, AT = trajectory(nn, float(TC), s0, nframes, int(seedT))
        latH, MH, absMH, AH = trajectory(nn, T_hot, s0, nframes, int(seedH))
        ckpt_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ckpt_npz, L=np.array(L), nframes=np.array(nframes), s0=s0,
            latT=latT, latH=latH, MT=MT, MH=MH, absMT=absMT, absMH=absMH,
            AT=AT, AH=AH, T_hot=np.array(T_hot), Tc=np.array(TC))
        meta = {
            "L": L, "nframes": nframes, "T_hot": T_hot, "Tc": float(TC),
            "seed_Tc": int(seedT), "seed_hot": int(seedH),
            "acceptance_Tc": float(AT.mean()), "acceptance_hot": float(AH.mean()),
            "tau_M_Tc_sweeps": float(tau_Tc), "tau_M_hot_sweeps": float(tau_hot),
            "indep_samples_Tc": float(nframes / (2.0 * tau_Tc)),
            "indep_samples_hot": float(nframes / (2.0 * tau_hot)),
        }
        store.put(key, meta)
    # make sure public copy exists
    if not pub_npz.exists() or pub_npz.stat().st_mtime < ckpt_npz.stat().st_mtime:
        data = dict(np.load(ckpt_npz))
        np.savez_compressed(pub_npz, **data)
    return meta


# ----------------------------------------------------------------------------
# Backward-compatible notebook helper (seeded simulate wrapper)
# ----------------------------------------------------------------------------
def run_ising_checks(quick=True):
    """Small self-check used by tests/CLI without running full benchmarks."""
    L = 8
    nn = neighbors(L)
    out = {}
    for m in range(3):
        import time as _t
        t0 = _t.perf_counter()
        res = simulate_detailed(L, nn, float(TC), m, 100, 500, 1, 123 + m)
        out[METHOD_KEYS[m]] = {"seconds": _t.perf_counter() - t0,
                               "E_mean": float(np.mean(res[0]))}
    return out
