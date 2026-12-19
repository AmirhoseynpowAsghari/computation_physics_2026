#!/usr/bin/env python3
"""Critical-slowing-down benchmark runner for the 2D Ising Monte Carlo project.

Analyses (PLAN.md):
  A  tau vs temperature (Metropolis, L=32) next to the specific heat
  B  tau(Tc) vs L for all three algorithms + dynamic exponent z (bootstrap)
  C  CPU cost: time per update / per effective sample / to target error
  D  memory: peak RSS + tracemalloc in a fresh process per algorithm
  E  low-temperature control (T=1.7 vs Tc)

Usage:
  python scripts/run_benchmarks.py --quick          # < 5 min, preliminary
  python scripts/run_benchmarks.py --full           # publication quality
  python scripts/run_benchmarks.py --quick --only A,B,figures
  python scripts/run_benchmarks.py --quick --fresh  # discard previous state

Conventions (task requirements):
  * N_eff = N / (2 tau)  (never N/tau)
  * tau measured from E and |m| (never signed m)
  * Wolff tau converted to sweep-equivalents: tau * <K>
  * Sokal windowing c=5; warn when run < 1000 * tau
  * >= 3 independent repetitions; explicit seed per run
  * every result row carries host + mode labels; figures are stamped
"""

import argparse
import csv
import json
import os
import sys
import time

# single-threaded, recorded in metadata (set before numpy/numba import)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising import (
    neighbors, record_series, acf, measure_tau, n_eff, sweep_equiv_tau,
    bootstrap_z_fit, time_to_target_error, peak_temperature,
    save_figure, COLORS, TC_COLOR, style_axis, collect_metadata,
    METHOD_NAMES,
)

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "legend.fontsize": 11, "grid.alpha": .22,
})

TC = 2 / np.log(1 + np.sqrt(2))
SEED_BASE = 2026
RESULTS = "results"
FIGURES = "figures"
PRESENTATION = "presentation_figures"
TARGET_SE = 1e-3          # target standard error for <E>/N and <|m|>
BYTES_PER_SAMPLE = 16     # (E, |m|) float64 pair kept per sample

# --------------------------------------------------------------- parameters
PARAMS = {
    "quick": {
        "reps": 3,
        "A_Ts": [1.8, 2.0, 2.1, 2.15, 2.2, TC, 2.3, 2.35, 2.4, 2.6, 2.9, 3.2],
        "A_L": 32,
        "B_Ls": [8, 12, 16, 24, 32],
        "C_Ls": [8, 16, 32],
        "C_Ts": [TC, 3.5],
        "C_timing_target_s": 0.12,
        "D_L": 32, "D_reps": 2, "D_updates": 800,
        "E_Ts": [1.7, TC], "E_L": 32,
        "prod_min": 40_000, "prod_max": 150_000, "prod_factor": 1000,
        "therm_min": 8_000, "therm_max": 60_000, "therm_factor": 100,
        "C_prod_max": 100_000,
        "pilot_thermal": 6_000, "pilot_samples": 4_000,
        "acf_L": 32, "acf_samples": 40_000,
        "budget_s": 360,
    },
    "full": {
        "reps": 5,
        "A_Ts": [1.7, 1.8, 1.9, 2.0, 2.1, 2.15, 2.2, 2.24, TC, 2.3, 2.34,
                 2.4, 2.5, 2.6, 2.8, 3.0, 3.2, 3.5],
        "A_L": 32,
        "B_Ls": [8, 12, 16, 24, 32, 48, 64],
        "C_Ls": [8, 16, 32, 64],
        "C_Ts": [TC, 3.5],
        "C_timing_target_s": 0.5,
        "D_L": 32, "D_reps": 3, "D_updates": 3000,
        "E_Ts": [1.7, TC], "E_L": 32,
        "prod_min": 200_000, "prod_max": 6_000_000, "prod_factor": 1500,
        "therm_min": 30_000, "therm_max": 500_000, "therm_factor": 150,
        "C_prod_max": 2_000_000,
        "pilot_thermal": 20_000, "pilot_samples": 20_000,
        "acf_L": 32, "acf_samples": 200_000,
        "budget_s": None,
    },
}

ANALYSES = ["A", "B", "C", "D", "E"]


# ------------------------------------------------------------- small tools
SEED = SEED_BASE  # overridden by --seed in main()


def seed_for(analysis, L, method, rep, ti=0):
    """Explicit, independent seed for every run (reproducibility rule)."""
    a = ANALYSES.index(analysis) + 1
    return SEED + a * 10_000_000 + L * 10_000 + method * 1_000 + rep * 100 + ti


def load_state():
    p = os.path.join(RESULTS, "state.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"done": [], "analysis_done": [], "skipped_budget": []}


def save_state(st):
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, "state.json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, p)


def append_row(csv_name, row):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, csv_name)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


def load_rows(csv_name, host, mode):
    path = os.path.join(RESULTS, csv_name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)]
    return [r for r in rows if r.get("host") == host and r.get("mode") == mode]


def fnum(rows, key):
    return np.array([float(r[key]) for r in rows], dtype=float)


def plan_run(tau_pilot, P, prod_max=None):
    """Pilot-based equilibration and production lengths (integrity rule)."""
    prod_max = prod_max or P["prod_max"]
    thermal = int(np.clip(P["therm_factor"] * tau_pilot,
                          P["therm_min"], P["therm_max"]))
    prod = int(np.clip(P["prod_factor"] * tau_pilot,
                       P["prod_min"], prod_max))
    return thermal, prod


def pilot_tau(nn, T, method, P, seed):
    E, AM, _, _ = record_series(nn, T, method,
                                P["pilot_thermal"], P["pilot_samples"], seed)
    tE, _, _ = measure_tau(E)
    tM, _, _ = measure_tau(AM)
    tau = np.nanmax([tE, tM]) if np.isfinite(tE) or np.isfinite(tM) else 10.0
    if not np.isfinite(tau) or tau <= 0:
        tau = 10.0
    return float(tau)


def stamp(fig, label):
    fig.text(0.995, 0.005, label, ha="right", va="bottom",
             fontsize=8, color="0.45")


def mean_sem(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    if v.size == 0:
        return np.nan, np.nan
    sem = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0
    return float(v.mean()), float(sem)


class Budget:
    def __init__(self, seconds):
        self.t0 = time.perf_counter()
        self.seconds = seconds

    @property
    def elapsed(self):
        return time.perf_counter() - self.t0

    def ok(self):
        return self.seconds is None or self.elapsed < self.seconds


# =========================================================== analysis A
def run_A(ctx):
    """tau vs T for Metropolis at L=32, with c(T) from the same runs."""
    P, host, mode, state, budget = ctx["P"], ctx["host"], ctx["mode"], ctx["state"], ctx["budget"]
    L = P["A_L"]
    nn = neighbors(L)
    N = L * L
    for rep in range(P["reps"]):
        for ti, T in enumerate(P["A_Ts"]):
            key = f"A|L{L}|T{ti}|rep{rep}"
            if key in state["done"]:
                continue
            if not budget.ok():
                state["skipped_budget"].append(key)
                save_state(state)
                return False
            t0 = time.perf_counter()
            s_pilot = seed_for("A", L, 0, 900 + rep, ti)
            tau_p = pilot_tau(nn, T, 0, P, s_pilot)
            thermal, prod = plan_run(tau_p, P)
            seed = seed_for("A", L, 0, rep, ti)
            E, AM, acc, _ = record_series(nn, T, 0, thermal, prod, seed)
            tauE, okE, msgE = measure_tau(E)
            tauM, okM, msgM = measure_tau(AM)
            warnE = "" if okE else msgE
            warnM = "" if okM else msgM
            append_row("A_tau_vs_T.csv", {
                "analysis": "A", "T": f"{T:.6f}", "rep": rep, "seed": seed,
                "L": L, "thermal": thermal, "n_samples": prod,
                "tau_E": f"{tauE:.6g}", "tau_absm": f"{tauM:.6g}",
                "warn_E": warnE, "warn_absm": warnM,
                "e_mean": f"{E.mean():.6g}", "e_var": f"{E.var():.6g}",
                "absm_mean": f"{AM.mean():.6g}", "absm_var": f"{AM.var():.6g}",
                "c_per_spin": f"{N * E.var() / T ** 2:.6g}",
                "acc_mean": f"{np.nanmean(acc):.6g}",
                "host": host, "mode": mode,
                "elapsed_s": f"{time.perf_counter() - t0:.1f}",
            })
            state["done"].append(key)
            save_state(state)
    state["analysis_done"].append("A")
    save_state(state)
    return True


def figure_A(ctx):
    rows = load_rows("A_tau_vs_T.csv", ctx["host"], ctx["mode"])
    if not rows:
        print("  [A] no rows, skipping figures")
        return
    T = fnum(rows, "T")
    label = ctx["label"]
    # group by T (reps)
    Ts = np.unique(T)
    def agg(key):
        m, s = [], []
        for t in Ts:
            v = fnum([r for r in rows if float(r["T"]) == t], key)
            mm, ss = mean_sem(v)
            m.append(mm); s.append(ss)
        return np.array(m), np.array(s)

    e_m, e_s = agg("e_mean")
    am_m, am_s = agg("absm_mean")
    c_m, c_s = agg("c_per_spin")
    tE_m, tE_s = agg("tau_E")
    tM_m, tM_s = agg("tau_absm")

    T_peak_c = peak_temperature(Ts, c_m)
    T_peak_tE = peak_temperature(Ts, tE_m)
    T_peak_tM = peak_temperature(Ts, tM_m)
    with open(os.path.join(RESULTS, "A_peaks.json"), "w") as f:
        json.dump({
            "Tc_thermodynamic_limit": TC,
            "grid": Ts.tolist(),
            "grid_spacing_near_Tc": float(np.min(np.abs(np.diff(Ts)))),
            "T_peak_c": T_peak_c,
            "T_peak_tau_E": T_peak_tE,
            "T_peak_tau_absm": T_peak_tM,
            "note": ("finite-size pseudocritical grid temperatures; NOT assumed "
                     "to equal Tc or each other"),
        }, f, indent=2)

    # fig 1: equilibrium observables
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, m, s, lab in ((axs[0], e_m, e_s, r"$\langle e\rangle$"),
                          (axs[1], am_m, am_s, r"$\langle |m|\rangle$"),
                          (axs[2], c_m, c_s, r"$c$ per spin")):
        ax.errorbar(Ts, m, yerr=s, fmt="o-", ms=4, color="#1f77b4",
                    ecolor="#1f77b4", capsize=2)
        ax.axvline(TC, color=TC_COLOR, ls="--", lw=1.4)
        style_axis(ax, "Temperature T", lab)
    axs[0].set_title("Equilibrium observables (Metropolis, L=32)")
    stamp(fig, label)
    save_figure(fig, FIGURES, "1_equilibrium_observables")
    plt.close(fig)

    # fig 2a: tau vs T
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.errorbar(Ts, tE_m, yerr=tE_s, fmt="o-", ms=4, color=COLORS[0],
                capsize=2, label=r"$\tau_E$")
    ax.errorbar(Ts, tM_m, yerr=tM_s, fmt="s-", ms=4, color="#d62728",
                capsize=2, label=r"$\tau_{|m|}$")
    ax.axvline(TC, color=TC_COLOR, ls="--", lw=1.4, label=r"$T_c$ (thermo. limit)")
    ax.axvline(T_peak_tE, color="0.6", ls=":", lw=1.2,
               label=rf"$T_{{peak}}(\tau_E)$ = {T_peak_tE:.2f}")
    ax.set_yscale("log")
    style_axis(ax, "Temperature T", r"$\tau_{int}$ (native sweeps)")
    ax.set_title("Autocorrelation time vs T — Metropolis, L=32")
    ax.legend()
    stamp(fig, label)
    save_figure(fig, FIGURES, "2a_tau_vs_T")
    plt.close(fig)

    # fig 2b: c(T) next to tau(T)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    axs[0].errorbar(Ts, c_m, yerr=c_s, fmt="o-", ms=4, color="#1f77b4", capsize=2)
    axs[0].axvline(TC, color=TC_COLOR, ls="--", lw=1.4)
    axs[0].axvline(T_peak_c, color="0.6", ls=":", lw=1.2,
                   label=rf"$T_{{peak}}(c)$ = {T_peak_c:.2f}")
    axs[0].set_title(r"Specific heat $c(T)$")
    style_axis(axs[0], "Temperature T", "$c$ per spin")
    axs[0].legend(fontsize=10)
    axs[1].errorbar(Ts, tE_m, yerr=tE_s, fmt="o-", ms=4, color=COLORS[0],
                    capsize=2, label=r"$\tau_E$")
    axs[1].errorbar(Ts, tM_m, yerr=tM_s, fmt="s-", ms=4, color="#d62728",
                    capsize=2, label=r"$\tau_{|m|}$")
    axs[1].axvline(TC, color=TC_COLOR, ls="--", lw=1.4, label=r"$T_c$")
    axs[1].axvline(T_peak_tE, color="0.6", ls=":", lw=1.2,
                   label=rf"$T_{{peak}}(\tau_E)$ = {T_peak_tE:.2f}")
    axs[1].set_yscale("log")
    axs[1].set_title(r"Autocorrelation $\tau(T)$")
    style_axis(axs[1], "Temperature T", r"$\tau_{int}$")
    axs[1].legend(fontsize=10)
    fig.suptitle("Peaks are measured, not assumed to coincide", fontsize=12)
    stamp(fig, label)
    save_figure(fig, FIGURES, "2b_tau_next_to_c")
    plt.close(fig)
    print(f"  [A] figures written (T_peak(c)={T_peak_c:.3f}, "
          f"T_peak(tau_E)={T_peak_tE:.3f}, Tc={TC:.3f})")


# =========================================================== analysis B
def run_B(ctx):
    """tau(Tc) vs L for all three algorithms; ACF for figure 4."""
    P, host, mode, state, budget = ctx["P"], ctx["host"], ctx["mode"], ctx["state"], ctx["budget"]
    for L in P["B_Ls"]:
        nn = neighbors(L)
        for method in (0, 1, 2):
            for rep in range(P["reps"]):
                key = f"B|L{L}|m{method}|rep{rep}"
                if key in state["done"]:
                    continue
                if not budget.ok():
                    state["skipped_budget"].append(key)
                    save_state(state)
                    return False
                t0 = time.perf_counter()
                s_pilot = seed_for("B", L, method, 900 + rep)
                tau_p = pilot_tau(nn, TC, method, P, s_pilot)
                thermal, prod = plan_run(tau_p, P)
                seed = seed_for("B", L, method, rep)
                E, AM, acc, K = record_series(nn, TC, method, thermal, prod, seed)
                tauE, okE, msgE = measure_tau(E)
                tauM, okM, msgM = measure_tau(AM)
                K_mean = float(np.nanmean(K)) if method == 1 else float("nan")
                tauE_sw = sweep_equiv_tau(tauE, method, K_mean) if np.isfinite(tauE) else np.nan
                tauM_sw = sweep_equiv_tau(tauM, method, K_mean) if np.isfinite(tauM) else np.nan
                append_row("B_tau_vs_L.csv", {
                    "analysis": "B", "L": L, "method": method,
                    "method_name": METHOD_NAMES[method], "rep": rep, "seed": seed,
                    "T": f"{TC:.6f}", "thermal": thermal, "n_samples": prod,
                    "tau_E": f"{tauE:.6g}", "tau_absm": f"{tauM:.6g}",
                    "tau_E_sweep": f"{tauE_sw:.6g}",
                    "tau_absm_sweep": f"{tauM_sw:.6g}",
                    "K_mean": f"{K_mean:.6g}",
                    "warn_E": "" if okE else msgE,
                    "warn_absm": "" if okM else msgM,
                    "e_var": f"{E.var():.6g}", "absm_var": f"{AM.var():.6g}",
                    "acc_mean": f"{np.nanmean(acc):.6g}" if method == 0 else "",
                    "host": host, "mode": mode,
                    "elapsed_s": f"{time.perf_counter() - t0:.1f}",
                })
                state["done"].append(key)
                save_state(state)
            # ACF series for figure 4 (L = acf_L, rep 0, after all reps done)
            if L == P["acf_L"] and rep == P["reps"] - 1:
                _store_acf(ctx, nn, method, P)
    state["analysis_done"].append("B")
    save_state(state)
    return True


def _store_acf(ctx, nn, method, P):
    seed = seed_for("B", P["acf_L"], method, 97)
    thermal, prod = plan_run(pilot_tau(nn, TC, method, P, seed + 1), P,
                             prod_max=P["acf_samples"])
    E, _, _, _ = record_series(nn, TC, method, thermal, prod, seed)
    rho = acf(E, max_lag=100)
    path = os.path.join(RESULTS, "acf_Tc.npz")
    data = dict(np.load(path)) if os.path.exists(path) else {}
    data[f"rho_m{method}"] = rho
    data[f"meta_m{method}"] = np.array([P["acf_L"], prod, thermal])
    np.savez(path, **data)


def figure_B(ctx):
    rows = load_rows("B_tau_vs_L.csv", ctx["host"], ctx["mode"])
    if not rows:
        print("  [B] no rows, skipping figures")
        return
    label = ctx["label"]
    Ls = np.array(sorted({int(r["L"]) for r in rows}))
    fits = {}
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)
    for method in (0, 1, 2):
        mrows = [r for r in rows if int(r["method"]) == method]
        if not mrows:
            continue
        # (reps x L) matrices for both observables (sweep-equivalents, F4)
        reps = sorted({int(r["rep"]) for r in mrows})
        matE = np.full((len(reps), len(Ls)), np.nan)
        matM = np.full((len(reps), len(Ls)), np.nan)
        for i, rep in enumerate(reps):
            for j, L in enumerate(Ls):
                sel = [r for r in mrows
                       if int(r["rep"]) == rep and int(r["L"]) == L]
                if sel:
                    matE[i, j] = float(sel[0]["tau_E_sweep"])
                    matM[i, j] = float(sel[0]["tau_absm_sweep"])
        for ax, mat, obs in ((axs[0], matE, "E"), (axs[1], matM, "|m|")):
            mean = np.nanmean(mat, axis=0)
            sem = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.sum(
                np.isfinite(mat), axis=0))
            ax.errorbar(Ls, mean, yerr=sem, fmt="o-", ms=5, lw=1.6,
                        color=COLORS[method], capsize=3,
                        label=METHOD_NAMES[method])
            try:
                fit = bootstrap_z_fit(Ls, mat, n_boot=1000,
                                      seed=SEED + method)
                z, zerr = fit["z_mean"], fit["z_std"]
                fits.setdefault(obs, {})[METHOD_NAMES[method]] = {
                    "z_mean": z, "z_std": zerr, "z_p16": fit["z_p16"],
                    "z_p84": fit["z_p84"], "z_point": fit["z_point"],
                    "n_reps": fit["n_reps"], "Ls": fit["Ls"],
                }
                lbl = f"{METHOD_NAMES[method]}: z = {z:.2f} ± {zerr:.2f}"
            except Exception as exc:
                fits.setdefault(obs, {})[METHOD_NAMES[method]] = {
                    "fit_failed": str(exc), "n_reps": 0}
                lbl = f"{METHOD_NAMES[method]}: fit failed ({exc})"
            # fit line through the mean values
            good = np.isfinite(mean) & (mean > 0)
            if good.sum() >= 3:
                zz, cc = np.polyfit(np.log(Ls[good]), np.log(mean[good]), 1)
                ax.plot(Ls, np.exp(cc) * Ls ** zz, "--", color=COLORS[method],
                        lw=1.0, alpha=.7)
            ax.text(0.03, 0.97 - 0.14 * method, lbl,
                    transform=ax.transAxes, fontsize=10,
                    color=COLORS[method], va="top")
        # per-method label added once (first panel) via legend below
    for ax, obs in ((axs[0], "E"), (axs[1], "|m|")):
        ax.set_xscale("log"); ax.set_yscale("log")
        style_axis(ax, "L", rf"$\tau_{{{obs}}}$ (sweep-equivalents)")
        ax.set_title(f"$\\tau_{{{obs}}}(T_c)$ vs L")
        ax.legend(fontsize=10)
        ax.text(0.98, 0.02,
                "literature (reference only):\nMetropolis 2.17, "
                "SW 0.2–0.35, Wolff ≈0.25",
                transform=ax.transAxes, fontsize=8, color="0.4",
                ha="right", va="bottom")
    fig.suptitle("Dynamic exponent at Tc — bootstrap over independent reps",
                 fontsize=14)
    stamp(fig, label)
    save_figure(fig, FIGURES, "5_tau_vs_L_zfit")
    plt.close(fig)
    with open(os.path.join(RESULTS, "B_zfits.json"), "w") as f:
        json.dump(fits, f, indent=2)

    # fig 4: energy ACF at Tc
    path = os.path.join(RESULTS, "acf_Tc.npz")
    if os.path.exists(path):
        data = np.load(path)
        fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
        for method in (0, 1, 2):
            k = f"rho_m{method}"
            if k in data:
                ax.plot(data[k], color=COLORS[method], lw=1.6,
                        label=METHOD_NAMES[method])
        ax.axhline(0, color="0.5", lw=1)
        style_axis(ax, "Lag (native updates)", r"$\rho_E(k)$")
        ax.set_title(r"Energy autocorrelation at $T_c$, L=32")
        ax.legend()
        ax.text(0.98, 0.55,
                "lags in native updates:\n1 Wolff update ≈ ⟨K⟩ sweep-equivalents",
                transform=ax.transAxes, fontsize=9, color="0.4", ha="right")
        stamp(fig, label)
        save_figure(fig, FIGURES, "4_acf_Tc")
        plt.close(fig)
    print("  [B] z fits: " + "; ".join(
        f"{o}: " + ", ".join(
            f"{m} {v['z_mean']:.2f}±{v['z_std']:.2f}" if "z_mean" in v
            else f"{m} FAILED" for m, v in d.items())
        for o, d in fits.items()))


# =========================================================== analysis C
def run_C(ctx):
    """Timing benchmark (JIT excluded) + stats for cost-per-sample."""
    P, host, mode, state, budget = ctx["P"], ctx["host"], ctx["mode"], ctx["state"], ctx["budget"]
    compile_times = {}
    for L in P["C_Ls"]:
        nn = neighbors(L)
        N = L * L
        for method in (0, 1, 2):
            # one-time JIT measurement per (method, L) in this process
            ck = (method, L)
            if ck not in compile_times:
                t0 = time.perf_counter()
                s0 = np.ones(N, dtype=np.int8)
                if method == 0:
                    from ising import metropolis
                    metropolis(s0.copy(), nn, TC)
                elif method == 1:
                    from ising import wolff
                    wolff(s0.copy(), nn, TC)
                else:
                    from ising import swendsen_wang
                    swendsen_wang(s0.copy(), nn, TC)
                compile_times[ck] = time.perf_counter() - t0
            for T in P["C_Ts"]:
                for rep in range(P["reps"]):
                    key = f"C|L{L}|m{method}|T{T:.3f}|rep{rep}"
                    if key in state["done"]:
                        continue
                    if not budget.ok():
                        state["skipped_budget"].append(key)
                        save_state(state)
                        return False
                    t_start = time.perf_counter()
                    # -- stats run (pilot-based) --
                    s_pilot = seed_for("C", L, method, 900 + rep,
                                       int(T * 1000))
                    tau_p = pilot_tau(nn, T, method, P, s_pilot)
                    thermal, prod = plan_run(tau_p, P,
                                             prod_max=P["C_prod_max"])
                    seed = seed_for("C", L, method, rep, int(T * 1000))
                    E, AM, acc, K = record_series(nn, T, method,
                                                  thermal, prod, seed)
                    tauE, okE, msgE = measure_tau(E)
                    tauM, okM, msgM = measure_tau(AM)
                    K_mean = float(np.nanmean(K)) if method == 1 else float("nan")
                    tauE_sw = sweep_equiv_tau(tauE, method, K_mean) if np.isfinite(tauE) else np.nan
                    # -- timing batch (adaptive, JIT already done) --
                    from ising import metropolis as _m, wolff as _w, swendsen_wang as _s
                    kernel = (_m, _w, _s)[method]
                    s = np.ones(N, dtype=np.int8)
                    for _ in range(100):            # warm-up, not timed
                        kernel(s, nn, T)
                    n = 500
                    wall0, cpu0 = time.perf_counter(), time.process_time()
                    for _ in range(n):
                        kernel(s, nn, T)
                    wall1, cpu1 = time.perf_counter(), time.process_time()
                    elapsed = wall1 - wall0
                    if elapsed < P["C_timing_target_s"] and elapsed > 0:
                        n2 = int(n * P["C_timing_target_s"] / elapsed)
                        n2 = min(max(n2, n), 200_000)
                        wall0, cpu0 = time.perf_counter(), time.process_time()
                        for _ in range(n2):
                            kernel(s, nn, T)
                        wall1, cpu1 = time.perf_counter(), time.process_time()
                        n = n2
                    wall_pu = (wall1 - wall0) / n
                    cpu_pu = (cpu1 - cpu0) / n
                    # sweep-equivalent accounting (F4)
                    t_sweepeq_pu = wall_pu / K_mean if method == 1 else wall_pu
                    ns_attempt = t_sweepeq_pu / N * 1e9
                    tauE_for_cost = (tauE_sw if method == 1 else tauE)
                    time_per_eff = t_sweepeq_pu * 2 * tauE_for_cost
                    t2e = time_to_target_error(tauE, float(E.var()),
                                               TARGET_SE, wall_pu)
                    t2m = time_to_target_error(tauM, float(AM.var()),
                                               TARGET_SE, wall_pu)
                    append_row("C_benchmarks.csv", {
                        "analysis": "C", "T": f"{T:.6f}", "L": L,
                        "method": method, "method_name": METHOD_NAMES[method],
                        "rep": rep, "seed": seed,
                        "jit_first_call_s": f"{compile_times[ck]:.4f}",
                        "wall_per_update_s": f"{wall_pu:.6g}",
                        "cpu_per_update_s": f"{cpu_pu:.6g}",
                        "ns_per_attempt": f"{ns_attempt:.4g}",
                        "timing_updates": n,
                        "thermal": thermal, "n_samples": prod,
                        "tau_E": f"{tauE:.6g}", "tau_absm": f"{tauM:.6g}",
                        "tau_E_sweep": f"{tauE_for_cost:.6g}",
                        "tau_absm_sweep": f"{(tauM * K_mean if method == 1 else tauM):.6g}",
                        "K_mean": f"{K_mean:.6g}",
                        "warn_E": "" if okE else msgE,
                        "warn_absm": "" if okM else msgM,
                        "e_var": f"{E.var():.6g}",
                        "absm_var": f"{AM.var():.6g}",
                        "time_per_eff_sample_s": f"{time_per_eff:.6g}",
                        "n_target_E": f"{t2e['n_samples']:.6g}",
                        "time_to_target_E_s": f"{t2e['seconds']:.6g}",
                        "n_target_absm": f"{t2m['n_samples']:.6g}",
                        "time_to_target_absm_s": f"{t2m['seconds']:.6g}",
                        "host": host, "mode": mode,
                        "elapsed_s": f"{time.perf_counter() - t_start:.1f}",
                    })
                    state["done"].append(key)
                    save_state(state)
    state["analysis_done"].append("C")
    save_state(state)
    return True


def figure_C(ctx):
    rows = load_rows("C_benchmarks.csv", ctx["host"], ctx["mode"])
    if not rows:
        print("  [C] no rows, skipping figures")
        return
    label = ctx["label"]
    Ts = sorted({float(r["T"]) for r in rows})
    Ls = np.array(sorted({int(r["L"]) for r in rows}))
    for ykey, ylab, fname, title in (
        ("time_per_eff_sample_s",
         "time per effective sample (s)", "6_time_per_eff_sample",
         "CPU time per independent sample of $\\langle E/N\\rangle$"),
        ("time_to_target_E_s",
         rf"time to SE = {TARGET_SE:g} for $\langle E/N\rangle$ (s)",
         "6b_time_to_target_error",
         "Time-to-target-error at $T_c$ vs T = 3.5"),
    ):
        fig, axs = plt.subplots(1, len(Ts), figsize=(6.2 * len(Ts), 4.8),
                                constrained_layout=True, sharey=True)
        if len(Ts) == 1:
            axs = [axs]
        for ax, T in zip(axs, Ts):
            for method in (0, 1, 2):
                xs, ys, yerr = [], [], []
                for L in Ls:
                    sel = [r for r in rows
                           if int(r["L"]) == L and int(r["method"]) == method
                           and abs(float(r["T"]) - T) < 1e-6]
                    if not sel:
                        continue
                    m, s = mean_sem([float(r[ykey]) for r in sel])
                    xs.append(L); ys.append(m); yerr.append(s)
                if not xs:
                    continue
                xs = np.array(xs); ys = np.array(ys)
                ax.errorbar(xs, ys, yerr=yerr, fmt="o-", ms=5, lw=1.6,
                            color=COLORS[method], capsize=3,
                            label=METHOD_NAMES[method])
                if method == 0 and len(xs) >= 2:
                    zz, _ = np.polyfit(np.log(xs), np.log(ys), 1)
                    ax.text(0.03, 0.03 + 0.09 * 0,
                            f"Metropolis slope ≈ L^{zz:.1f}",
                            transform=ax.transAxes, fontsize=10,
                            color=COLORS[0], va="bottom")
            ax.set_xscale("log"); ax.set_yscale("log")
            tt = "Tc" if abs(T - TC) < 1e-6 else f"T = {T:g}"
            style_axis(ax, "L", ylab)
            ax.set_title(tt)
            ax.legend(fontsize=10)
        axs[0].legend(fontsize=10)
        fig.suptitle(title, fontsize=14)
        stamp(fig, label)
        save_figure(fig, FIGURES, fname)
        plt.close(fig)
    print("  [C] figures written")


# =========================================================== analysis D
PROBE_CODE = r'''
import json, sys, time, resource
sys.path.insert(0, {root!r})
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import psutil, tracemalloc
from ising import neighbors, metropolis, wolff, swendsen_wang

method = int(sys.argv[1]); L = int(sys.argv[2]); T = float(sys.argv[3])
seed = int(sys.argv[4]); n_updates = int(sys.argv[5])
proc = psutil.Process()
nn = neighbors(L); N = L * L
s = np.ones(N, dtype=np.int8)
baseline_kb = proc.memory_info().rss / 1024
tracemalloc.start()
t0 = time.perf_counter()
kernel = (metropolis, wolff, swendsen_wang)[method]
kernel(s, nn, T)                     # first call = JIT compile
compile_wall = time.perf_counter() - t0
cur_jit, peak_jit = tracemalloc.get_traced_memory()
rss_after_jit_kb = proc.memory_info().rss / 1024
t0 = time.perf_counter()
for _ in range(n_updates):
    kernel(s, nn, T)
steady_wall = time.perf_counter() - t0
rss_steady_kb = proc.memory_info().rss / 1024
cur_st, peak_all = tracemalloc.get_traced_memory()
# trajectory storage actually allocated by a real run of n=20000 samples:
n_traj = 20000
E = np.empty(n_traj); AM = np.empty(n_traj)     # (E, |m|) per sample
cur_tr, peak_tr = tracemalloc.get_traced_memory()
rss_after_traj_kb = proc.memory_info().rss / 1024
tracemalloc.stop()
_ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
ru_maxrss_kb = _ru if sys.platform.startswith("linux") else _ru / 1024
print(json.dumps({{
    "baseline_rss_kb": baseline_kb,
    "rss_after_jit_kb": rss_after_jit_kb,
    "rss_steady_kb": rss_steady_kb,
    "rss_after_traj_kb": rss_after_traj_kb,
    "working_rss_kb": rss_steady_kb - baseline_kb,
    "tracemalloc_peak_kb": peak_all / 1024,
    "tracemalloc_traj_kb": (cur_tr - cur_st) / 1024,
    "ru_maxrss_kb": ru_maxrss_kb,
    "compile_wall_s": compile_wall,
    "n_updates": n_updates,
    "steady_wall_s": steady_wall,
}}))
'''


def run_D(ctx):
    """Peak RSS per algorithm in a SEPARATE FRESH PROCESS (integrity rule)."""
    P, host, mode, state, budget = ctx["P"], ctx["host"], ctx["mode"], ctx["state"], ctx["budget"]
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for method in (0, 1, 2):
        for rep in range(P["D_reps"]):
            key = f"D|m{method}|rep{rep}"
            if key in state["done"]:
                continue
            if not budget.ok():
                state["skipped_budget"].append(key)
                save_state(state)
                return False
            seed = seed_for("D", P["D_L"], method, rep)
            out = subprocess.run(
                [sys.executable, "-c",
                 PROBE_CODE.format(root=root),
                 str(method), str(P["D_L"]), str(TC), str(seed),
                 str(P["D_updates"])],
                capture_output=True, text=True, timeout=600)
            if out.returncode != 0:
                raise RuntimeError(f"memory probe failed (m={method}, rep={rep}):\n"
                                   f"{out.stderr[-2000:]}")
            data = json.loads(out.stdout.strip().splitlines()[-1])
            data.update({"analysis": "D", "method": method,
                         "method_name": METHOD_NAMES[method], "rep": rep,
                         "L": P["D_L"], "T": f"{TC:.6f}", "seed": seed,
                         "host": host, "mode": mode})
            append_row("D_memory.csv", {k: (f"{v:.6g}" if isinstance(v, float)
                                            else v)
                                        for k, v in data.items()})
            state["done"].append(key)
            save_state(state)
    # analytic storage-to-target from B/C tau values (same L=32, Tc rows)
    stor = _storage_to_target(ctx)
    with open(os.path.join(RESULTS, "D_storage.json"), "w") as f:
        json.dump(stor, f, indent=2)
    state["analysis_done"].append("D")
    save_state(state)
    return True


def _storage_to_target(ctx):
    """Bytes of (E,|m|) time series needed for SE = TARGET_SE at Tc, L=32."""
    out = {}
    for csv_name in ("B_tau_vs_L.csv", "C_benchmarks.csv"):
        rows = load_rows(csv_name, ctx["host"], ctx["mode"])
        rows = [r for r in rows if int(r.get("L", 0)) == 32
                and abs(float(r.get("T", TC)) - TC) < 1e-4]
        for r in rows:
            m = r.get("method_name") or METHOD_NAMES[int(r["method"])]
            tau = float(r["tau_E"])
            var = float(r.get("e_var", "nan"))
            if np.isfinite(tau) and np.isfinite(var) and tau > 0:
                n = 2 * tau * var / TARGET_SE ** 2
                out.setdefault(m, []).append(n * BYTES_PER_SAMPLE)
    return {m: {"bytes_median": float(np.median(v)),
                "n_conditions": len(v)}
            for m, v in out.items()}


def figure_D(ctx):
    rows = load_rows("D_memory.csv", ctx["host"], ctx["mode"])
    if not rows:
        print("  [D] no rows, skipping figures")
        return
    label = ctx["label"]
    methods = sorted({int(r["method"]) for r in rows})
    names = [METHOD_NAMES[m] for m in methods]
    cols = [COLORS[m] for m in methods]

    def series(field, transform=lambda v: v):
        return [mean_sem([transform(float(r[field]), float(r["baseline_rss_kb"]))
                          for r in rows if int(r["method"]) == m])
                for m in methods]

    # RSS separation required by the task: JIT, steady-state, trajectory
    jit = [mean_sem([float(r["rss_after_jit_kb"]) - float(r["baseline_rss_kb"])
                     for r in rows if int(r["method"]) == m]) for m in methods]
    steady = [mean_sem([float(r["rss_steady_kb"]) - float(r["rss_after_jit_kb"])
                        for r in rows if int(r["method"]) == m]) for m in methods]
    traj = [mean_sem([float(r["tracemalloc_traj_kb"])
                      for r in rows if int(r["method"]) == m]) for m in methods]
    peak = [mean_sem([float(r["ru_maxrss_kb"])
                      for r in rows if int(r["method"]) == m]) for m in methods]

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x = np.arange(len(methods))
    width = 0.25
    groups = [
        ("JIT + runtime (first call)", jit, "#8c8c8c"),
        ("steady growth during updates", steady, cols),   # per-method colour
        (f"trajectory arrays (20k samples)", traj, "#bdbdbd"),
    ]
    for gi, (lbl, data, color) in enumerate(groups):
        offs = x + (gi - 1) * width
        if isinstance(color, list):
            for xi, (m, c) in enumerate(zip(offs, data)):
                axs[0].bar(xi, c[0] / 1024, width * 0.92,
                           yerr=(c[1] / 1024 if np.isfinite(c[1]) else 0),
                           color=color[xi], capsize=3, alpha=.9,
                           label=lbl if xi == 0 else None)
        else:
            axs[0].bar(offs, [c[0] / 1024 for c in data], width * 0.92,
                       yerr=[(c[1] / 1024 if np.isfinite(c[1]) else 0)
                             for c in data],
                       color=color, capsize=3, alpha=.9, label=lbl)
        for xi, c in zip(offs, data):
            v = c[0] / 1024
            lbl_v = "<0.1" if v < 0.1 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")
            axs[0].text(xi, v + 1.5, lbl_v,
                        ha="center", fontsize=8, color="0.25")
    axs[0].set_xticks(x, names, rotation=12)
    axs[0].set_ylim(0, 118)   # headroom so the legend clears the bar labels
    style_axis(axs[0], "", "RSS growth above baseline (MB)")
    axs[0].set_title(f"Memory separation at Tc, L={rows[0]['L']} "
                     "(fresh process per algorithm)")
    axs[0].legend(fontsize=8.5, loc="upper left")

    axs[1].bar(x, [c[0] / 1024 for c in peak],
               yerr=[(c[1] / 1024 if np.isfinite(c[1]) else 0) for c in peak],
               color=cols, capsize=4, alpha=.9)
    axs[1].set_xticks(x, names, rotation=12)
    style_axis(axs[1], "", "peak RSS of fresh process (MB)")
    axs[1].set_title("Peak RSS (interpreter + JIT + run + arrays)")
    for xi, c in zip(x, peak):
        axs[1].text(xi, c[0] / 1024 + 3, f"{c[0]/1024:.0f}",
                    ha="center", fontsize=9, color="0.25")

    stor_path = os.path.join(RESULTS, "D_storage.json")
    stor = json.load(open(stor_path)) if os.path.exists(stor_path) else {}
    if stor:
        note = ("storage of (E,|m|) series to reach SE = 1e-3 at Tc, L=32: "
                + ", ".join(f"{m}: {d['bytes_median']/2**20:.1f} MB"
                            for m, d in stor.items()))
        fig.text(0.5, -0.05, note, ha="center", fontsize=10, color="0.3")
    stamp(fig, label)
    save_figure(fig, FIGURES, "7_memory")
    plt.close(fig)
    print("  [D] figure written; storage-to-target:",
          {m: round(d["bytes_median"]) for m, d in stor.items()})


# =========================================================== analysis E
def run_E(ctx):
    """Low-T control: acceptance vs tau_E at T=1.7 and Tc (test, not assume)."""
    P, host, mode, state, budget = ctx["P"], ctx["host"], ctx["mode"], ctx["state"], ctx["budget"]
    L = P["E_L"]
    nn = neighbors(L)
    for T in P["E_Ts"]:
        for rep in range(P["reps"]):
            key = f"E|T{T:.3f}|rep{rep}"
            if key in state["done"]:
                continue
            if not budget.ok():
                state["skipped_budget"].append(key)
                save_state(state)
                return False
            t0 = time.perf_counter()
            s_pilot = seed_for("E", L, 0, 900 + rep, int(T * 1000))
            tau_p = pilot_tau(nn, T, 0, P, s_pilot)
            thermal, prod = plan_run(tau_p, P)
            seed = seed_for("E", L, 0, rep, int(T * 1000))
            E, AM, acc, _ = record_series(nn, T, 0, thermal, prod, seed)
            tauE, okE, msgE = measure_tau(E)
            tauM, okM, msgM = measure_tau(AM)
            append_row("E_lowT.csv", {
                "analysis": "E", "T": f"{T:.6f}", "rep": rep, "seed": seed,
                "L": L, "thermal": thermal, "n_samples": prod,
                "acc_mean": f"{np.nanmean(acc):.6g}",
                "tau_E": f"{tauE:.6g}", "tau_absm": f"{tauM:.6g}",
                "warn_E": "" if okE else msgE,
                "warn_absm": "" if okM else msgM,
                "host": host, "mode": mode,
                "elapsed_s": f"{time.perf_counter() - t0:.1f}",
            })
            state["done"].append(key)
            save_state(state)
    state["analysis_done"].append("E")
    save_state(state)
    return True


def figure_E(ctx):
    rows = load_rows("E_lowT.csv", ctx["host"], ctx["mode"])
    if not rows:
        print("  [E] no rows, skipping figure")
        return
    label = ctx["label"]
    Ts = sorted({float(r["T"]) for r in rows})
    if len(Ts) < 2:
        print("  [E] need both temperatures, skipping figure")
        return
    acc = [mean_sem([float(r["acc_mean"]) for r in rows
                     if abs(float(r["T"]) - t) < 1e-6]) for t in Ts]
    tE = [mean_sem([float(r["tau_E"]) for r in rows
                    if abs(float(r["T"]) - t) < 1e-6]) for t in Ts]
    acc_low, acc_tc = acc[0][0], acc[-1][0]
    tE_low, tE_tc = tE[0][0], tE[-1][0]
    hyp1 = acc_low < acc_tc          # lower acceptance at low T
    hyp2 = tE_low < tE_tc            # but smaller tau_E
    verdict = {
        "T_low": Ts[0], "T_high": Ts[-1],
        "acceptance_low": acc_low, "acceptance_Tc": acc_tc,
        "tau_E_low": tE_low, "tau_E_Tc": tE_tc,
        "acceptance_lower_at_low_T": bool(hyp1),
        "tau_E_smaller_at_low_T": bool(hyp2),
        "hypothesis_supported": bool(hyp1 and hyp2),
        "interpretation": ("slower dynamics at Tc is NOT explained by low "
                           "acceptance alone: it is a critical phenomenon"
                           if hyp1 and hyp2 else
                           "control did NOT support the hypothesis as stated"),
    }
    with open(os.path.join(RESULTS, "E_verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    x = np.arange(len(Ts))
    labs = [f"T = {t:.3f}" + ("  (Tc)" if abs(t - TC) < 1e-6 else "")
            for t in Ts]
    b1 = axs[0].bar(x, [a[0] for a in acc],
                    yerr=[0 if not np.isfinite(a[1]) else a[1] for a in acc],
                    color=["#1f77b4"] * len(Ts), capsize=4, alpha=.85)
    axs[0].set_xticks(x, labs)
    style_axis(axs[0], "", "acceptance rate")
    axs[0].set_title("Metropolis acceptance (L=32)")
    axs[0].bar_label(b1, fmt="%.3f", fontsize=10)
    b2 = axs[1].bar(x, [t[0] for t in tE],
                    yerr=[0 if not np.isfinite(t[1]) else t[1] for t in tE],
                    color=["#1f77b4"] * len(Ts), capsize=4, alpha=.85)
    axs[1].set_yscale("log")
    axs[1].set_xticks(x, labs)
    style_axis(axs[1], "", r"$\tau_E$ (sweeps)")
    axs[1].set_title(r"Energy autocorrelation $\tau_E$")
    axs[1].bar_label(b2, fmt="%.1f", fontsize=10)
    verdict_txt = ("SUPPORTED: lower acceptance at T=1.7, but smaller tau_E"
                   if verdict["hypothesis_supported"]
                   else "NOT SUPPORTED as stated — see E_verdict.json")
    fig.suptitle(verdict_txt, fontsize=13,
                 color="0.2" if verdict["hypothesis_supported"] else "crimson")
    stamp(fig, label)
    save_figure(fig, FIGURES, "9_lowT_control")
    plt.close(fig)
    print(f"  [E] verdict: {verdict_txt}")


# ================================================== presentation figures
def run_presentation(ctx):
    """Copy the 8 presentation figures in presentation order."""
    os.makedirs(PRESENTATION, exist_ok=True)
    mapping = [
        ("1_equilibrium_observables.png", "01_equilibrium_observables.png"),
        ("2b_tau_next_to_c.png",          "02_tau_next_to_c.png"),
        (None,                            "03_metropolis_animation.html"),
        ("4_acf_Tc.png",                  "04_energy_acf_Tc.png"),
        ("5_tau_vs_L_zfit.png",           "05_tau_vs_L_zfit.png"),
        ("6_time_per_eff_sample.png",     "06_time_per_eff_sample.png"),
        ("7_memory.png",                  "07_memory_comparison.png"),
        ("8_wolff_cluster.png",           "08_wolff_cluster.png"),
    ]
    import shutil
    for src_name, dst_name in mapping:
        if src_name is None:
            continue
        src = os.path.join(FIGURES, src_name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(PRESENTATION, dst_name))
        else:
            print(f"  [presentation] missing {src_name}")
    # animation straight from the notebook output (single source of truth)
    try:
        import nbformat
        nb = nbformat.read("MCMC_Ising_Algorithmic_Overlaps.ipynb",
                           as_version=4)
        for c in nb.cells:
            if c.cell_type != "code":
                continue
            # identify by cell SOURCE (the title lives inside PNG frames)
            if "Metropolis slows down at criticality" not in c.source:
                continue
            for o in c.get("outputs", []):
                data = getattr(o, "data", None)
                if data and "text/html" in data:
                    html = data["text/html"]
                    if isinstance(html, list):
                        html = "".join(html)
                    with open(os.path.join(
                            PRESENTATION, "03_metropolis_animation.html"),
                            "w") as f:
                        f.write(html)
                    print("  [presentation] animation extracted "
                          "-> 03_metropolis_animation.html")
                    break
    except Exception as e:  # notebook missing or unreadable
        print(f"  [presentation] animation extraction failed: {e}")
    print("  [presentation] done")


# ================================================================ figures
def run_figures(ctx):
    figure_A(ctx)
    figure_B(ctx)
    figure_C(ctx)
    figure_D(ctx)
    figure_E(ctx)
    figure_wolff(ctx)


def figure_wolff(ctx):
    """Wolff before / cluster / after (presentation figure 8)."""
    from ising import wolff as _wolff, seed_rng
    L = 32
    nn = neighbors(L)
    seed_rng(SEED + 808)
    s = np.ones(L * L, dtype=np.int8)
    for _ in range(500):
        _wolff(s, nn, TC)
    before = s.copy()
    mask = _wolff(s, nn, TC)
    assert np.array_equal(before != s, mask)
    os.makedirs(RESULTS, exist_ok=True)
    np.savez(os.path.join(RESULTS, "wolff_cluster.npz"),
             before=before, mask=mask, after=s.copy())
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    for ax, im, title, cmap, bounds in zip(
            axs, [before, mask, s],
            ["Before", f"Cluster ({mask.mean():.1%})", "After"],
            ["coolwarm", "Greens", "coolwarm"], [(-1, 1), (0, 1), (-1, 1)]):
        ax.imshow(im.reshape(L, L), cmap=cmap, vmin=bounds[0],
                  vmax=bounds[1], interpolation="nearest")
        ax.set_title(title, fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Wolff single-cluster update at Tc, L={L}", fontsize=14)
    stamp(fig, ctx["label"])
    save_figure(fig, FIGURES, "8_wolff_cluster")
    plt.close(fig)


# =================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="fast preliminary mode (< 5 min)")
    ap.add_argument("--full", action="store_true",
                    help="publication-quality mode (long)")
    ap.add_argument("--only", default=None,
                    help="comma list: A,B,C,D,E,figures,presentation")
    ap.add_argument("--seed", type=int, default=SEED_BASE)
    ap.add_argument("--budget", type=float, default=None,
                    help="wall-clock budget in seconds for this invocation")
    ap.add_argument("--fresh", action="store_true",
                    help="discard checkpoint state for a clean rerun")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--method", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--L", type=int, default=32, help=argparse.SUPPRESS)
    ap.add_argument("--T", type=float, default=TC, help=argparse.SUPPRESS)
    ap.add_argument("--runseed", type=int, default=1, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.probe:  # used by run_D via subprocess
        print("probe entrypoint handled by PROBE_CODE"); return

    global SEED
    SEED = args.seed
    mode = "full" if (args.full and not args.quick) else "quick"
    P = dict(PARAMS[mode])
    if args.budget is not None:
        P["budget_s"] = args.budget

    host = os.uname().nodename
    meta = collect_metadata(mode, args.seed)
    os.makedirs(RESULTS, exist_ok=True)
    mpath = os.path.join(RESULTS, "metadata.json")
    entries = json.load(open(mpath)) if os.path.exists(mpath) else []
    entries.append(meta)
    with open(mpath, "w") as f:
        json.dump(entries, f, indent=2)
    label = f"{meta['label']} · {meta['timestamp_utc'][:16]}Z"
    print(f"mode={mode}  host={host}  label={label}")
    print(f"cpu={meta['cpu_model']}  cores={meta['cpu_count_logical']}  "
          f"ram={meta['ram_total_gb']}GB  threads={meta['threads']}")

    state = load_state()
    if args.fresh:
        state = {"done": [], "analysis_done": [], "skipped_budget": []}
        save_state(state)
    budget = Budget(P["budget_s"])
    ctx = {"P": P, "host": host, "mode": mode, "state": state,
           "budget": budget, "label": label}

    wanted = (args.only.split(",") if args.only else
              ANALYSES + ["figures", "presentation"])
    runners = {"A": run_A, "B": run_B, "C": run_C, "D": run_D, "E": run_E,
               "figures": lambda c: run_figures(c),
               "presentation": run_presentation}
    incomplete = False
    for name in ANALYSES + ["figures", "presentation"]:
        if name not in wanted:
            continue
        if name in state["analysis_done"] and name in ANALYSES and not args.fresh:
            print(f"[{name}] already complete (checkpoint), skipping")
            continue
        print(f"[{name}] running ...")
        t0 = time.perf_counter()
        ok = runners[name](ctx)
        print(f"[{name}] {'done' if ok is not False else 'INCOMPLETE (budget)'} "
              f"in {time.perf_counter() - t0:.1f}s")
        if ok is False:
            incomplete = True
            break

    if state["skipped_budget"]:
        print(f"NOTE: {len(state['skipped_budget'])} conditions skipped by "
              f"budget; rerun the same command to resume from checkpoint.")
    print(f"total elapsed {budget.elapsed:.1f}s")
    if incomplete:
        sys.exit(2)


if __name__ == "__main__":
    main()
