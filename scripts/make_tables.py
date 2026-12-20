"""Build markdown tables and key_numbers JSON directly from saved results."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = {"metropolis": "Metropolis", "wolff": "Wolff", "swendsen_wang": "Swendsen–Wang"}
ORDER = ["metropolis", "wolff", "swendsen_wang"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if v is None or v == "":
                d[k] = np.nan
            else:
                try:
                    d[k] = float(v)
                except ValueError:
                    if v == "True":
                        d[k] = True
                    elif v == "False":
                        d[k] = False
                    else:
                        d[k] = v
        out.append(d)
    return out


def pm(mean, err, fmt=".2f"):
    if not np.isfinite(mean):
        return "—"
    if not np.isfinite(err) or err == 0:
        return format(mean, fmt)
    # error digits
    s = format(mean, fmt)
    dec = len(s.split(".")[1]) if "." in s else 0
    return f"{mean:.{dec}f} ± {err:.{dec}f}"


def fmt_s(x, dec=2):
    if not np.isfinite(x):
        return "—"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], required=True)
    args = ap.parse_args(argv)
    mode = args.mode
    meta = json.load(open(RESULTS / f"metadata_{mode}.json", encoding="utf-8"))
    bench = read_csv(RESULTS / f"benchmark_Tc_{mode}.csv")
    bench_hot = read_csv(RESULTS / f"benchmark_hot35_{mode}.csv")
    fits = read_csv(RESULTS / f"z_fits_Tc_{mode}.csv")
    cfits = read_csv(RESULTS / f"cost_fits_Tc_{mode}.csv")
    mem = read_csv(RESULTS / f"memory_summary_{mode}.csv")
    val = read_csv(RESULTS / f"validation_4x4_summary_{mode}.csv")
    lowt = read_csv(RESULTS / f"lowT_control_summary_{mode}.csv")
    lowt_test = json.load(open(RESULTS / f"lowT_control_test_{mode}.json", encoding="utf-8"))
    tauT = read_csv(RESULTS / f"tau_vs_T_summary_{mode}.csv")

    lines = []
    add = lines.append
    title = "QUICK MODE — PRELIMINARY SANDBOX RESULTS" if mode == "quick" else "FULL MODE RESULTS"
    add(f"### {title}")
    add("")
    add(f"Generated from saved files in `results/*_{mode}.csv|json`. "
        f"Host: {meta.get('cpu_model')}, {meta.get('physical_cores')} physical / "
        f"{meta.get('logical_cores')} logical cores, {meta.get('ram_gb')} GB RAM, "
        f"{meta.get('os')}; Python {meta.get('python')}, NumPy {meta.get('numpy')}, "
        f"Numba {meta.get('numba')}; Numba threads = {meta.get('numba_threads')}.")
    add("")

    # 1. tau and cost at Tc
    add("#### Autocorrelation time and cost at Tc (mean ± SEM over seeds; Wolff in sweep-equivalents)")
    add("")
    add("| L | Method | τ_E (sweep-eq) | τ_|m| (sweep-eq) | ⟨K⟩ | time/ind. sample (|m|) | time-to-target SE=1e-3, E | time-to-target SE=1e-3, |m| | N≥1000τ seeds |")
    add("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for L in sorted({int(r["L"]) for r in bench}):
        for mk in ORDER:
            r = next(x for x in bench if int(x["L"]) == L and x["method_key"] == mk)
            f = r["sweep_factor"] if mk == "wolff" else np.nan
            add(f"| {L} | {LABELS[mk]} | {pm(r['tau_E_sweep_mean'], r['tau_E_sweep_sem'])} | "
                f"{pm(r['tau_M_sweep_mean'], r['tau_M_sweep_sem'])} | "
                f"{(f'{f:.3f}' if mk == 'wolff' else '1')} | "
                f"{r['time_per_ind_sample_M_s_mean']*1e3:.3f} ms | "
                f"{fmt_s(r['time_to_target_E_s_mean'])} s | "
                f"{fmt_s(r['time_to_target_M_s_mean'])} s | "
                f"{int(r['run_length_ok_seeds'])}/{int(r['n_seeds'])} |")
    add("")

    # 2. z fits
    add("#### Dynamic exponent fits τ ~ L^z (unweighted log–log OLS; error = bootstrap over seeds)")
    add("")
    add("| Method | Observable | z ± bootstrap error | 95% CI | OLS err | fit range | sizes |")
    add("|---|---|---:|---|---:|---|---|")
    for mk in ORDER:
        for obs in ("E", "M"):
            fr = [f for f in fits if f["method_key"] == mk and f["observable"] == obs]
            if not fr:
                continue
            f = fr[0]
            add(f"| {LABELS[mk]} | {'E' if obs == 'E' else '|m|'} | "
                f"{f['z']:.2f} ± {f['z_err']:.2f} | [{f['z_ci_lo']:.2f}, {f['z_ci_hi']:.2f}] | "
                f"{f['z_ols_err']:.2f} | L={int(f['L_min'])}–{int(f['L_max'])} | "
                f"{f['L_list']} |")
    add("")

    # 3. cost exponents
    add("#### Cost-per-independent-sample exponents (time ∝ L^p)")
    add("")
    add("| T | Method | Observable | p ± bootstrap error | fit range |")
    add("|---|---|---|---:|---|")
    for tag, fname in (("Tc", f"cost_fits_Tc_{mode}.csv"),
                       ("T=3.5", f"cost_fits_hot35_{mode}.csv")):
        p = RESULTS / fname
        if not p.exists():
            continue
        cf = read_csv(p)
        for mk in ORDER:
            for obs in ("E", "M"):
                fr = [f for f in cf if f["method_key"] == mk and f["observable"] == obs]
                if not fr:
                    continue
                f = fr[0]
                add(f"| {tag} | {LABELS[mk]} | {'E' if obs == 'E' else '|m|'} | "
                    f"{f['exponent']:.2f} ± {f['exponent_err']:.2f} | "
                    f"L={int(f['L_min'])}–{int(f['L_max'])} |")
    add("")

    # 4. memory
    add("#### Working memory (fresh process per L/algorithm at Tc) and derived storage at Tc")
    add("")
    add("| L | Method | JIT compile (s) | baseline RSS (MB) | peak RSS (MB) | ΔRSS (MB) | tracemalloc kernel peak (KB) | kernel workspace bytes (source) |")
    add("|---:|---|---:|---:|---:|---:|---:|---:|")
    measured = [r for r in mem if r.get("role", "") in ("benchmark", "scaling")]
    for L in sorted({int(r["L"]) for r in measured}):
        for mk in ORDER:
            rs = [r for r in measured if int(r["L"]) == L and r["method_key"] == mk]
            if not rs:
                continue
            r = rs[0]
            add(f"| {L} | {LABELS[mk]} | {r['jit_compile_s']:.2f} | "
                f"{r['baseline_rss_mb']:.1f} | {r['peak_rss_mb']:.1f} | "
                f"{r['working_rss_delta_mb']:.3f} | {r['tracemalloc_peak_update_loop_kb']:.1f} | "
                f"{int(r['theoretical_workspace_bytes'])} |")
    add("")
    add("Storage required to keep a chain reaching N_eff=1000 (|m|) or standard error 1e-3 "
        "for |m| / E is derived from measured τ and variance (not allocated):")
    add("")
    add("| L | Method | samples for N_eff=1000 | configs for N_eff=1000 (MB, int8) | observables for SE(|m|)=1e-3 (MB, f64) | configs for SE(|m|)=1e-3 (MB, int8) |")
    add("|---:|---|---:|---:|---:|---:|")
    derived = [r for r in mem if np.isfinite(r.get("samples_for_neff1000_M", np.nan))]
    for L in sorted({int(r["L"]) for r in derived}):
        for mk in ORDER:
            rs = [r for r in derived if int(r["L"]) == L and r["method_key"] == mk]
            if not rs:
                continue
            r = rs[0]
            add(f"| {L} | {LABELS[mk]} | {fmt_s(r['samples_for_neff1000_M'])} | "
                f"{r['storage_cfg_neff1000_M_mb']:.2f} | "
                f"{r['storage_obs_target_error_M_mb']:.2f} | "
                f"{r['storage_cfg_target_error_M_mb']:.1f} |")
    add("")

    # 5. validation / lowT / tauT peaks
    add("#### Checks")
    add("")
    add("- Exact 4×4 enumeration at T=2.3: " + "; ".join(
        f"{LABELS[r['method_key']]} E/N={r['E_per_spin_sim_mean']:.5f} vs exact {r['E_per_spin_exact']:.5f} "
        f"(Δ={r['difference']:+.5f}, z={r['zscore']:+.2f}, agrees within 2σ={r['agrees_within_2sigma']})"
        for r in val) + ".")
    add(f"- Low-temperature control (L={lowt_test['L']}): acceptance {lowt_test['acceptance_T1.7_mean']:.4f} at T=1.7 vs "
        f"{lowt_test['acceptance_Tc_mean']:.4f} at Tc; τ_E {lowt_test['tau_E_T1.7_mean']:.2f} vs "
        f"{lowt_test['tau_E_Tc_mean']:.2f} sweeps. acceptance lower at 1.7 = "
        f"{lowt_test['acceptance_lower_at_1.7']}, τ_E lower at 1.7 = {lowt_test['tau_E_lower_at_1.7']}, "
        f"hypothesis supported = {lowt_test['hypothesis_supported']}.")
    T = np.array([r["T"] for r in tauT])
    c = np.array([r["c_mean"] for r in tauT])
    tE = np.array([r["tau_E_mean"] for r in tauT])
    tM = np.array([r["tau_M_mean"] for r in tauT])
    ipc = int(np.nanargmax(c)); ipe = int(np.nanargmax(tE)); ipm = int(np.nanargmax(tM))
    add(f"- τ(T) quick grid (L={int(tauT[0]['L'])}): grid maximum of c at T={T[ipc]:.4f}, τ_E at T={T[ipe]:.4f}, "
        f"τ_|m| at T={T[ipm]:.4f} (exact Tc={2/np.log(1+np.sqrt(2)):.6f}; grid resolution is finite and the "
        "peaks are not assumed to coincide).")
    add("")

    # Escape pipe characters inside markdown table cells (e.g. |m|) so tables render.
    lines = [(ln.replace("|m|", r"\|m\|") if ln.startswith("|") else ln) for ln in lines]
    (RESULTS / f"tables_{mode}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # key numbers JSON for docs/PR summary
    Lmax = max(int(r["L"]) for r in bench)
    def grab(rows, L, mk):
        return next(r for r in rows if int(r["L"]) == L and r["method_key"] == mk)
    m = grab(bench, Lmax, "metropolis")
    w = grab(bench, Lmax, "wolff")
    s = grab(bench, Lmax, "swendsen_wang")
    key = {
        "mode": mode, "preliminary": mode == "quick",
        "headline_L": Lmax,
        "tau_at_Tc": {str(L): {
            r["method_key"]: {
                "tau_E_sweep_mean": r["tau_E_sweep_mean"], "tau_E_sweep_sem": r["tau_E_sweep_sem"],
                "tau_M_sweep_mean": r["tau_M_sweep_mean"], "tau_M_sweep_sem": r["tau_M_sweep_sem"],
                "tau_E_native_mean": r["tau_E_native_mean"], "tau_M_native_mean": r["tau_M_native_mean"],
                "sweep_factor": r["sweep_factor"],
            } for r in bench if int(r["L"]) == L}
            for L in sorted({int(r["L"]) for r in bench})},
        "z_fits": [{"method_key": f["method_key"], "observable": f["observable"],
                    "z": f["z"], "z_err": f["z_err"], "L_min": f["L_min"], "L_max": f["L_max"]}
                   for f in fits],
        "cost_exponents_Tc": [{"method_key": f["method_key"], "observable": f["observable"],
                               "exponent": f["exponent"], "exponent_err": f["exponent_err"]}
                              for f in read_csv(RESULTS / f"cost_fits_Tc_{mode}.csv")],
        "speedups_at_headline_L": {
            "L": Lmax,
            "time_per_ind_sample_M": {
                "metropolis_over_wolff": m["time_per_ind_sample_M_s_mean"] / w["time_per_ind_sample_M_s_mean"],
                "metropolis_over_swendsen_wang": m["time_per_ind_sample_M_s_mean"] / s["time_per_ind_sample_M_s_mean"],
            },
            "time_to_target_M_SE1e-3": {
                "metropolis_over_wolff": m["time_to_target_M_s_mean"] / w["time_to_target_M_s_mean"],
                "metropolis_over_swendsen_wang": m["time_to_target_M_s_mean"] / s["time_to_target_M_s_mean"],
            },
            "time_to_target_E_SE1e-3": {
                "metropolis_over_wolff": m["time_to_target_E_s_mean"] / w["time_to_target_E_s_mean"],
                "metropolis_over_swendsen_wang": m["time_to_target_E_s_mean"] / s["time_to_target_E_s_mean"],
            },
            "values": {
                "metropolis": {"time_per_ind_sample_M_s": m["time_per_ind_sample_M_s_mean"],
                               "time_to_target_M_s": m["time_to_target_M_s_mean"],
                               "time_to_target_E_s": m["time_to_target_E_s_mean"]},
                "wolff": {"time_per_ind_sample_M_s": w["time_per_ind_sample_M_s_mean"],
                          "time_to_target_M_s": w["time_to_target_M_s_mean"],
                          "time_to_target_E_s": w["time_to_target_E_s_mean"]},
                "swendsen_wang": {"time_per_ind_sample_M_s": s["time_per_ind_sample_M_s_mean"],
                                  "time_to_target_M_s": s["time_to_target_M_s_mean"],
                                  "time_to_target_E_s": s["time_to_target_E_s_mean"]},
            },
        },
        "lowT_control": lowt_test,
        "validation_all_within_2sigma": bool(all(r["agrees_within_2sigma"] for r in val)),
        "tau_T_grid_peaks": {"T_peak_c": float(T[ipc]), "T_peak_tau_E": float(T[ipe]),
                             "T_peak_tau_M": float(T[ipm]),
                             "T_grid": [float(x) for x in T], "L": int(tauT[0]["L"])},
        "memory_measured": [
            {"L": int(r["L"]), "method_key": r["method_key"], "role": r.get("role"),
             "peak_rss_mb": r.get("peak_rss_mb"), "working_rss_delta_mb": r.get("working_rss_delta_mb"),
             "tracemalloc_peak_update_loop_kb": r.get("tracemalloc_peak_update_loop_kb"),
             "theoretical_workspace_bytes": r.get("theoretical_workspace_bytes"),
             "jit_compile_s": r.get("jit_compile_s")}
            for r in measured],
    }
    (RESULTS / f"key_numbers_{mode}.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"wrote results/tables_{mode}.md and results/key_numbers_{mode}.json "
          f"({len(lines)} lines)")


if __name__ == "__main__":
    main()
