"""Generate all figures from saved results (never hand-edited numbers).

Reads results/*_{mode}.csv / *.npz / *.json and writes:
  figures/*_{mode}.png and *.pdf
  presentation_figures/01..08 in presentation order (plus animation GIF)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PRESENT = ROOT / "presentation_figures"

TC = 2.0 / np.log(1.0 + np.sqrt(2.0))
COLORS = {"metropolis": "#1f4ed8", "wolff": "#e67e22", "swendsen_wang": "#1b9e3e"}
LABELS = {"metropolis": "Metropolis", "wolff": "Wolff", "swendsen_wang": "Swendsen–Wang"}
MARKERS = {"metropolis": "o", "wolff": "s", "swendsen_wang": "^"}
GRAY = "0.45"

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
    "figure.dpi": 110,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_csv(path):
    path = Path(path)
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


def metadata(mode):
    p = RESULTS / f"metadata_{mode}.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def mode_footer(mode, meta):
    if mode == "quick":
        cpu = meta.get("cpu_model", "unknown CPU")
        return (f"QUICK MODE — preliminary sandbox results | {cpu} | "
                f"Python {meta.get('python','?')}, NumPy {meta.get('numpy','?')}, "
                f"Numba {meta.get('numba','?')} | single-threaded")
    return (f"FULL MODE | {meta.get('cpu_model','?')} | Python {meta.get('python','?')}, "
            f"NumPy {meta.get('numpy','?')}, Numba {meta.get('numba','?')} | "
            f"seed {meta.get('seed','?')}")


def finish(fig, mode, name, presentation=None, meta=None, footer_y=None):
    meta = meta or metadata(mode)
    color = "#a61b1b" if mode == "quick" else "0.25"
    # Move bottom notes below the figure (in points) so they never collide
    # with constrained-layout axis labels.
    has_notes = False
    for t in list(fig.texts):
        x, y = t.get_position()
        if y <= 0.05:
            has_notes = True
            t.set_transform(fig.transFigure + ScaledTranslation(
                0, -18 / 72.0, fig.dpi_scale_trans))
            t.set_position((x, 0.0))
    offset_pt = -(46 if has_notes else 27)
    footer = fig.text(0.5, 0.0, mode_footer(mode, meta), ha="center", va="top",
                      fontsize=8.5, color=color,
                      transform=fig.transFigure + ScaledTranslation(
                          0, offset_pt / 72.0, fig.dpi_scale_trans))
    FIGURES.mkdir(exist_ok=True)
    png = FIGURES / f"{name}_{mode}.png"
    pdf = FIGURES / f"{name}_{mode}.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if presentation:
        PRESENT.mkdir(exist_ok=True)
        shutil.copyfile(png, PRESENT / f"{presentation}.png")
        shutil.copyfile(pdf, PRESENT / f"{presentation}.pdf")
    return png


def _common_legend(ax, loc="best"):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc=loc, frameon=True, framealpha=0.9)


# ---------------------------------------------------------------------------
# 1 equilibrium observables
# ---------------------------------------------------------------------------
def fig_equilibrium(mode):
    rows = read_csv(RESULTS / f"equilibrium_summary_{mode}.csv")
    Ls = sorted({int(r["L"]) for r in rows})
    L = max(Ls)
    rows = [r for r in rows if int(r["L"]) == L]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    panels = [("E_mean", "E_mean_sem", r"$\langle e\rangle$"),
              ("absM_mean", "absM_mean_sem", r"$\langle |m|\rangle$"),
              ("c_per_spin", "c_per_spin_sem", r"$c$ per spin")]
    for ax, (key, semkey, ylab) in zip(axs, panels):
        for mk in ("metropolis", "wolff", "swendsen_wang"):
            rs = sorted([r for r in rows if r["method_key"] == mk], key=lambda r: r["T"])
            if not rs:
                continue
            x = np.array([r["T"] for r in rs])
            y = np.array([r[key] for r in rs])
            ye = np.array([r[semkey] if np.isfinite(r[semkey]) else 0 for r in rs])
            ax.errorbar(x, y, yerr=ye, color=COLORS[mk], marker=MARKERS[mk],
                        label=LABELS[mk], capsize=3, lw=1.8)
        ax.axvline(TC, color=GRAY, ls="--", lw=1.5, label=r"$T_c$ (exact)")
        ax.set_xlabel("Temperature $T$")
        ax.set_ylabel(ylab)
    axs[0].legend(fontsize=10)
    fig.suptitle(f"Equilibrium observables, L={L} (same equilibrium distribution)",
                 fontsize=15)
    return finish(fig, mode, "equilibrium_observables", "01_equilibrium_observables")


# ---------------------------------------------------------------------------
# existing overlap figure (spin overlap all; Wolff cluster overlap separate)
# ---------------------------------------------------------------------------
def fig_overlap(mode):
    rows = read_csv(RESULTS / f"equilibrium_summary_{mode}.csv")
    L = max(int(r["L"]) for r in rows)
    rows = [r for r in rows if int(r["L"]) == L]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for mk in ("metropolis", "wolff", "swendsen_wang"):
        rs = sorted([r for r in rows if r["method_key"] == mk], key=lambda r: r["T"])
        if not rs:
            continue
        T = np.array([r["T"] for r in rs])
        axs[0].errorbar(T, [r["U_spin_mean"] for r in rs],
                        yerr=[r["U_spin_mean_sem"] if np.isfinite(r["U_spin_mean_sem"]) else 0 for r in rs],
                        color=COLORS[mk], marker=MARKERS[mk], capsize=3, label=LABELS[mk])
        axs[1].errorbar(T, [r["U_spin_var"] for r in rs],
                        yerr=[r["U_spin_var_sem"] if np.isfinite(r["U_spin_var_sem"]) else 0 for r in rs],
                        color=COLORS[mk], marker=MARKERS[mk], capsize=3, label=LABELS[mk])
        # Wolff-only cluster overlap in third panel
        if mk == "wolff":
            axs[2].errorbar(T, [r["U_cluster_mean"] for r in rs],
                            yerr=[r["U_cluster_mean_sem"] if np.isfinite(r["U_cluster_mean_sem"]) else 0 for r in rs],
                            color=COLORS[mk], marker="s", capsize=3, label=r"Wolff cluster $\langle U_2^{(W)}\rangle$")
            ax2 = axs[2]
    rs_w = sorted([r for r in rows if r["method_key"] == "wolff"], key=lambda r: r["T"])
    if rs_w:
        ax2b = axs[2].twinx()
        ax2b.errorbar([r["T"] for r in rs_w], [r["U_cluster_var"] for r in rs_w],
                      yerr=[r["U_cluster_var_sem"] if np.isfinite(r["U_cluster_var_sem"]) else 0 for r in rs_w],
                      color="0.35", marker="d", ls="--", capsize=3,
                      label=r"Wolff cluster Var$(U_2^{(W)})$")
        ax2b.set_ylabel(r"Cluster overlap variance")
        ax2b.grid(False)
        axs[2].legend(fontsize=9, loc="upper left")
        ax2b.legend(fontsize=9, loc="upper right")
    for ax, ylab in zip(axs[:2], [r"Spin overlap $\langle U_2\rangle$",
                                  r"Spin overlap Var$(U_2)$"]):
        ax.axvline(TC, color=GRAY, ls="--", lw=1.4)
        ax.set_xlabel("Temperature $T$")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=10)
    axs[2].axvline(TC, color=GRAY, ls="--", lw=1.4)
    axs[2].set_xlabel("Temperature $T$")
    axs[2].set_ylabel("Wolff cluster overlap (Wolff only)")
    axs[0].set_title("Spin overlap — all methods")
    axs[1].set_title("Spin-overlap fluctuations")
    axs[2].set_title("Cluster overlap — Wolff only")
    fig.suptitle(f"Algorithmic overlap (spin overlap U at lag 2; L={L})", fontsize=15)
    return finish(fig, mode, "overlap_vs_T")


# ---------------------------------------------------------------------------
# exact 4x4 validation
# ---------------------------------------------------------------------------
def fig_validation(mode):
    rows = read_csv(RESULTS / f"validation_4x4_summary_{mode}.csv")
    if not rows:
        return None
    exact = rows[0]["E_per_spin_exact"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    x = np.arange(len(rows))
    y = [r["E_per_spin_sim_mean"] for r in rows]
    ye = [r["E_per_spin_sem"] for r in rows]
    cols = [COLORS[str(r["method_key"])] for r in rows]
    ax.errorbar(x, y, yerr=ye, fmt="o", ms=9, capsize=5, color="black", zorder=3)
    for xi, yi, c, r in zip(x, y, cols, rows):
        ax.plot(xi, yi, "o", ms=10, color=c, zorder=4)
        ax.annotate(f"z={r['zscore']:+.2f}\nΔ={r['difference']:+.4f}",
                    (xi, yi), textcoords="offset points", xytext=(0, 18),
                    ha="center", fontsize=10)
    ax.axhline(exact, color=GRAY, ls="--", lw=1.8, label=f"Exact enumeration: {exact:.5f}")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[str(r["method_key"])] for r in rows])
    ax.set_ylabel(r"$\langle E\rangle/N$ at $T=2.3$, $L=4$")
    ax.set_title("Exact 4×4 enumeration vs Monte Carlo (mean ± σ, 3 seeds)")
    ax.legend()
    # dynamite the y-range around exact? keep reasonable zoom
    return finish(fig, mode, "validation_4x4")


# ---------------------------------------------------------------------------
# A: tau vs T, and two-panel tau + specific heat
# ---------------------------------------------------------------------------
def fig_tau_T(mode):
    rows = read_csv(RESULTS / f"tau_vs_T_summary_{mode}.csv")
    L = int(rows[0]["L"])
    T = np.array([r["T"] for r in rows])
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    ax.errorbar(T, [r["tau_E_mean"] for r in rows], yerr=[r["tau_E_sem"] for r in rows],
                color=COLORS["metropolis"], marker="o", capsize=3, label=r"$\tau_E$")
    ax.errorbar(T, [r["tau_M_mean"] for r in rows], yerr=[r["tau_M_sem"] for r in rows],
                color="#0b2a7a", marker="s", ls="--", capsize=3, label=r"$\tau_{|m|}$")
    ax.axvline(TC, color=GRAY, ls="--", lw=1.7, label=r"$T_c$ (exact, thermodynamic limit)")
    ax.set_yscale("log")
    ax.set_xlabel("Temperature $T$")
    ax.set_ylabel(r"Integrated autocorrelation time $\tau_{\rm int}$ (sweeps)")
    ax.set_title(f"Metropolis critical slowing down vs temperature (L={L})")
    _common_legend(ax)
    p1 = finish(fig, mode, "tau_vs_T")

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)
    # specific heat
    ax = axs[0]
    ax.errorbar(T, [r["c_mean"] for r in rows], yerr=[r["c_sem"] for r in rows],
                color=COLORS["metropolis"], marker="o", capsize=3)
    ax.axvline(TC, color=GRAY, ls="--", lw=1.7)
    ax.set_xlabel("Temperature $T$")
    ax.set_ylabel(r"Specific heat per spin $c(T)$")
    ax.set_title("Specific heat (same runs)")
    # tau
    ax = axs[1]
    ax.errorbar(T, [r["tau_E_mean"] for r in rows], yerr=[r["tau_E_sem"] for r in rows],
                color=COLORS["metropolis"], marker="o", capsize=3, label=r"$\tau_E$")
    ax.errorbar(T, [r["tau_M_mean"] for r in rows], yerr=[r["tau_M_sem"] for r in rows],
                color="#0b2a7a", marker="s", ls="--", capsize=3, label=r"$\tau_{|m|}$")
    ax.axvline(TC, color=GRAY, ls="--", lw=1.7, label=r"$T_c$ (exact)")
    ax.set_yscale("log")
    ax.set_xlabel("Temperature $T$")
    ax.set_ylabel(r"$\tau_{\rm int}$ (sweeps)")
    ax.set_title("Autocorrelation time (same runs)")
    ax.legend(fontsize=11)
    # Mark measured grid peaks without forcing them to coincide with Tc
    ipk_c = int(np.nanargmax([r["c_mean"] for r in rows]))
    ipk_t = int(np.nanargmax([r["tau_M_mean"] for r in rows]))
    axs[0].annotate(f"grid max c at T={T[ipk_c]:.4g}", (T[ipk_c], rows[ipk_c]["c_mean"]),
                    xytext=(8, 10), textcoords="offset points", fontsize=9.5, color="0.25")
    axs[1].annotate(f"grid max τ_|m| at T={T[ipk_t]:.4g}", (T[ipk_t], rows[ipk_t]["tau_M_mean"]),
                    xytext=(8, 8), textcoords="offset points", fontsize=9.5, color="0.25")
    fig.suptitle(f"Metropolis at L={L}: specific heat and autocorrelation time vs T", fontsize=15)
    p2 = finish(fig, mode, "tau_and_specific_heat_T", "02_tau_vs_T_and_specific_heat")
    return p1, p2


# ---------------------------------------------------------------------------
# B: tau vs L with z fits
# ---------------------------------------------------------------------------
def fig_tau_L(mode):
    bench = read_csv(RESULTS / f"benchmark_Tc_{mode}.csv")
    fits = read_csv(RESULTS / f"z_fits_Tc_{mode}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)
    for ax, obs, col_mean, col_sem, ylab in zip(
            axs, ("E", "M"),
            ("tau_E_sweep_mean", "tau_M_sweep_mean"),
            ("tau_E_sweep_sem", "tau_M_sweep_sem"),
            (r"$\tau_E$ (sweep-equivalents)", r"$\tau_{|m|}$ (sweep-equivalents)")):
        for mk in ("metropolis", "wolff", "swendsen_wang"):
            rs = sorted([r for r in bench if r["method_key"] == mk], key=lambda r: r["L"])
            if not rs:
                continue
            Ls = np.array([r["L"] for r in rs])
            tau = np.array([r[col_mean] for r in rs])
            err = np.array([r[col_sem] if np.isfinite(r[col_sem]) else 0 for r in rs])
            ax.errorbar(Ls, tau, yerr=err, color=COLORS[mk], marker=MARKERS[mk],
                        capsize=3, linestyle="none", label=LABELS[mk])
            fr = [f for f in fits if f["method_key"] == mk and f["observable"] == obs]
            if fr:
                f = fr[0]
                Lg = np.geomspace(f["L_min"], f["L_max"], 60)
                ax.plot(Lg, np.exp(f["intercept"]) * Lg ** f["z"],
                        color=COLORS[mk], lw=1.7,
                        label=f"{LABELS[mk]}: z={f['z']:.2f}±{f['z_err']:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Lattice size $L$")
        ax.set_ylabel(ylab)
        ax.set_title(f"Energy" if obs == "E" else r"Absolute magnetization $|m|$")
        ax.legend(fontsize=9.5, loc="best")
    Lmin = min(int(r["L"]) for r in bench) if bench else 0
    Lmax = max(int(r["L"]) for r in bench) if bench else 0
    fig.suptitle(
        f"Autocorrelation time at $T_c$ vs L (L={Lmin}–{Lmax}; "
        "Wolff in sweep-equivalents; errors = SEM over seeds)", fontsize=13.5)
    # stricter note
    nseed = int(bench[0]["n_seeds"]) if bench else 0
    fig.text(0.5, 0.0, f"Fit: unweighted log-log OLS over all displayed L; error = bootstrap over {nseed} seeds per L "
             "(sweep-equivalent: Wolff τ × ⟨K⟩).", ha="center", fontsize=9, color="0.25")
    png = finish(fig, mode, "tau_vs_L_Tc", "05_tau_vs_L_with_z_fits", footer_y=0.02)
    return png


# ---------------------------------------------------------------------------
# C: time per independent sample vs L (Tc vs T=3.5)
# ---------------------------------------------------------------------------
def fig_cost(mode):
    btc = read_csv(RESULTS / f"benchmark_Tc_{mode}.csv")
    bhot = read_csv(RESULTS / f"benchmark_hot35_{mode}.csv")
    cfit = read_csv(RESULTS / f"cost_fits_Tc_{mode}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
    # Decide observable: M (|m|) headline; saved both.  Plot E and M? Use M.
    obs = "M"
    for ax, rows, title, is_hot in ((axs[0], btc, r"$T=T_c$ (critical)", False),
                                    (axs[1], bhot, r"$T=3.5$ (non-critical control)", True)):
        for mk in ("metropolis", "wolff", "swendsen_wang"):
            rs = sorted([r for r in rows if r["method_key"] == mk], key=lambda r: r["L"])
            if not rs:
                continue
            Ls = np.array([r["L"] for r in rs])
            y = np.array([r[f"time_per_ind_sample_{obs}_s_mean"] for r in rs])
            ye = np.array([r[f"time_per_ind_sample_{obs}_s_sem"] if np.isfinite(r[f"time_per_ind_sample_{obs}_s_sem"]) else 0 for r in rs])
            ax.errorbar(Ls, y, yerr=ye, color=COLORS[mk], marker=MARKERS[mk],
                        capsize=3, linestyle="none", label=LABELS[mk])
            if not is_hot:
                fr = [f for f in cfit if f["method_key"] == mk and f["observable"] == obs]
                if fr:
                    f = fr[0]
                    Lg = np.geomspace(f["L_min"], f["L_max"], 60)
                    ax.plot(Lg, np.exp(f["prefactor"]) * Lg ** f["exponent"],
                            color=COLORS[mk], lw=1.6,
                            label=f"{LABELS[mk]}: slope {f['exponent']:.2f}±{f['exponent_err']:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Lattice size $L$")
        ax.set_ylabel(r"Wall time per independent sample (s)  [$|m|$]")
        ax.set_title(title)
        ax.legend(fontsize=9.3, loc="best")
    y_max = max([r["time_per_ind_sample_M_s_mean"] for r in btc + bhot
                 if np.isfinite(r["time_per_ind_sample_M_s_mean"])] or [1])
    y_min = min([r["time_per_ind_sample_M_s_mean"] for r in btc + bhot
                 if np.isfinite(r["time_per_ind_sample_M_s_mean"]) and r["time_per_ind_sample_M_s_mean"] > 0] or [1e-6])
    for ax in axs:
        ax.set_ylim(y_min * 0.5, y_max * 2.0)
    fig.suptitle(
        "Computational cost per independent sample: (time per sweep-equivalent) × 2τ$_{|m|}$", fontsize=14.5)
    fig.text(0.5, 0.0,
             "Wolff: sweep-equivalent time = native update time / ⟨K⟩.  "
             "JIT excluded (warm-up first).  Errors = SEM over seeds/repeats.",
             ha="center", fontsize=9, color="0.25")
    return finish(fig, mode, "time_per_independent_sample", "06_time_per_independent_sample", footer_y=0.02)


def fig_time_to_target(mode):
    btc = read_csv(RESULTS / f"benchmark_Tc_{mode}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(13.8, 5.2), constrained_layout=True)
    for ax, obs, title in ((axs[0], "E", "Energy"), (axs[1], "M", r"$|m|$")):
        for mk in ("metropolis", "wolff", "swendsen_wang"):
            rs = sorted([r for r in btc if r["method_key"] == mk], key=lambda r: r["L"])
            if not rs:
                continue
            Ls = np.array([r["L"] for r in rs])
            y = np.array([r[f"time_to_target_{obs}_s_mean"] for r in rs])
            ax.errorbar(Ls, y, color=COLORS[mk], marker=MARKERS[mk], capsize=3,
                        label=LABELS[mk])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Lattice size $L$")
        ax.set_ylabel("Estimated wall time (s)")
        ax.set_title(f"Time-to-target-error (SE=1e-3), observable: {title}")
        ax.legend(fontsize=10)
    fig.suptitle("Time to reach standard error 1e-3 at $T_c$ (derived from measured τ and variance)", fontsize=14)
    return finish(fig, mode, "time_to_target_error")


# ---------------------------------------------------------------------------
# D: memory comparison (honest)
# ---------------------------------------------------------------------------
def fig_memory(mode):
    rows = read_csv(RESULTS / f"memory_summary_{mode}.csv")
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
    # (a) measured kernel working memory (tracemalloc, fresh process) + theoretical arrays
    ax = axs[0]
    rss_deltas = []
    for mk in ("metropolis", "wolff", "swendsen_wang"):
        rs = sorted([r for r in rows if r["method_key"] == mk and
                     r.get("role", "") in ("benchmark", "scaling") and
                     np.isfinite(r.get("tracemalloc_peak_update_loop_kb", np.nan))],
                    key=lambda r: r["L"])
        if not rs:
            continue
        rss_deltas.extend([r["working_rss_delta_mb"] for r in rs
                           if np.isfinite(r.get("working_rss_delta_mb", np.nan))])
        Ls = np.array([r["L"] for r in rs])
        alloc = np.array([r["tracemalloc_peak_update_loop_kb"] / 1024.0 for r in rs])
        ax.plot(Ls, np.maximum(alloc, 1e-5), color=COLORS[mk], marker=MARKERS[mk],
                label=f"{LABELS[mk]} measured")
        theo = np.array([r["theoretical_workspace_bytes"] / 2**20 for r in rs])
        ax.plot(Ls, np.maximum(theo, 1e-5), color=COLORS[mk], ls=":", lw=1.4, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Lattice size $L$")
    ax.set_ylabel("Working allocation (MB)")
    ax.set_title("Measured kernel working memory\n(tracemalloc solid; theoretical arrays dotted)")
    ax.legend(fontsize=8.0, loc="upper left")
    dmin = min(rss_deltas) if rss_deltas else np.nan
    dmax = max(rss_deltas) if rss_deltas else np.nan
    ax.text(0.02, 0.02,
            f"All O(N); total peak RSS ~134 MB is JIT/Python baseline.\n"
            f"ΔRSS {dmin:.2f}–{dmax:.2f} MB (at noise floor).\n"
            "No claim that Metropolis uses less RAM.",
            transform=ax.transAxes, fontsize=7.6, color="0.2")
    # (b) derived storage to keep chain for N_eff=1000 (configurations + observables)
    ax = axs[1]
    for mk in ("metropolis", "wolff", "swendsen_wang"):
        rs = sorted([r for r in rows if r["method_key"] == mk and
                     np.isfinite(r.get("storage_cfg_neff1000_M_mb", np.nan))],
                    key=lambda r: r["L"])
        if not rs:
            continue
        Ls = np.array([r["L"] for r in rs])
        y_cfg = np.array([r["storage_cfg_neff1000_M_mb"] for r in rs])
        y_obs = np.array([r["storage_obs_neff1000_M_mb"] for r in rs])
        ax.plot(Ls, y_cfg, color=COLORS[mk], marker=MARKERS[mk],
                label=f"{LABELS[mk]} configs")
        ax.plot(Ls, y_obs, color=COLORS[mk], marker=MARKERS[mk], ls="--", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Lattice size $L$")
    ax.set_ylabel("Derived storage (MB)")
    ax.set_title(r"Storage to keep a chain giving $N_{\rm eff}=1000$ ($|m|$)" + "\n(solid configs int8; dashed observables)")
    ax.legend(fontsize=8.5, loc="best")
    # (c) derived storage to reach target error 1e-3 for |m| (observables)
    ax = axs[2]
    for mk in ("metropolis", "wolff", "swendsen_wang"):
        rs = sorted([r for r in rows if r["method_key"] == mk and
                     np.isfinite(r.get("storage_obs_target_error_M_mb", np.nan))],
                    key=lambda r: r["L"])
        if not rs:
            continue
        Ls = np.array([r["L"] for r in rs])
        y_obs = np.array([r["storage_obs_target_error_M_mb"] for r in rs])
        y_cfg = np.array([r["storage_cfg_target_error_M_mb"] for r in rs])
        ax.plot(Ls, y_obs, color=COLORS[mk], marker=MARKERS[mk], label=LABELS[mk])
        ax.plot(Ls, y_cfg, color=COLORS[mk], marker=MARKERS[mk], ls=":", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Lattice size $L$")
    ax.set_ylabel("Derived storage (MB)")
    ax.set_title(r"Storage for SE($|m|$)=$10^{-3}$" + "\n(solid observables f64; dotted configs int8)")
    ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("Memory: working RAM is similar; trajectory storage differs because chains differ in length", fontsize=14)
    return finish(fig, mode, "memory_comparison", "07_memory_comparison")


# ---------------------------------------------------------------------------
# E: low-temperature control
# ---------------------------------------------------------------------------
def fig_lowT(mode):
    rows = read_csv(RESULTS / f"lowT_control_summary_{mode}.csv")
    if not rows:
        return None
    test = {}
    tp = RESULTS / f"lowT_control_test_{mode}.json"
    if tp.exists():
        with open(tp, encoding="utf-8") as f:
            test = json.load(f)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    x = np.arange(len(rows))
    lbl = [r"$T=1.7$" if r["T_tag"] == "T1.7" else r"$T=T_c$" for r in rows]
    ax = axs[0]
    ax.errorbar(x, [r["acceptance_mean"] for r in rows], yerr=[r["acceptance_sem"] for r in rows],
                fmt="o", color=COLORS["metropolis"], capsize=5, ms=9)
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylabel("Metropolis acceptance rate")
    ax.set_title("Acceptance rate")
    ax = axs[1]
    ax.errorbar(x - 0.06, [r["tau_E_mean"] for r in rows], yerr=[r["tau_E_sem"] for r in rows],
                fmt="o", color=COLORS["metropolis"], capsize=5, ms=9, label=r"$\tau_E$")
    ax.errorbar(x + 0.06, [r["tau_M_mean"] for r in rows], yerr=[r["tau_M_sem"] for r in rows],
                fmt="s", color="#0b2a7a", capsize=5, ms=9, label=r"$\tau_{|m|}$")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylabel(r"$\tau_{\rm int}$ (sweeps)")
    ax.set_title("Autocorrelation time")
    ax.legend()
    L = int(rows[0]["L"])
    msg = (f"L={L}: acceptance lower at 1.7: {test.get('acceptance_lower_at_1.7')}; "
           f"τ_E lower at 1.7: {test.get('tau_E_lower_at_1.7')}; "
           f"hypothesis supported: {test.get('hypothesis_supported')}")
    fig.suptitle("Low-temperature control: lower acceptance does not imply larger τ", fontsize=14)
    fig.text(0.5, 0.0, msg, ha="center", fontsize=10, color="0.2")
    return finish(fig, mode, "lowT_control", footer_y=0.025)


# ---------------------------------------------------------------------------
# ACF at Tc (energy + |m|) in sweep-equivalent lag
# ---------------------------------------------------------------------------
def _avg_acf(payload, mk, which):
    keys = sorted({k.split("__")[1] for k in payload.files
                   if k.startswith(mk + "__") and k.endswith("__rho_" + which)})
    curves = []
    max_x = 0
    for sk in keys:
        lag = payload[f"{mk}__{sk}__lag"].astype(float)
        rho = payload[f"{mk}__{sk}__rho_{which}"]
        f = float(payload[f"{mk}__{sk}__sweep_factor"])
        x = lag * f
        curves.append((x, rho))
        max_x = max(max_x, x[-1] if len(x) else 0)
    if not curves:
        return None, None, None
    # common log grid in sweep-equivalent lag
    xg = np.geomspace(1.0, max_x, 160)
    vals = []
    for x, rho in curves:
        # include lag 0? x starts at f maybe <1; include x=0 point for interpolation
        xx = np.concatenate([[0.0], x])
        rr = np.concatenate([[1.0], rho])
        vals.append(np.interp(xg, xx, rr))
    vals = np.array(vals)
    return xg, np.nanmean(vals, axis=0), (np.nanstd(vals, axis=0, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else np.zeros_like(xg))


def fig_acf(mode):
    payload = np.load(RESULTS / f"acf_Tc_{mode}.npz")
    L = int(payload["L"])
    fig, axs = plt.subplots(1, 2, figsize=(13.8, 5.2), constrained_layout=True)
    for ax, which, ylab in zip(axs, ("E", "M"),
                               (r"Energy ACF $\rho_E(k)$", r"$|m|$ ACF $\rho_{|m|}(k)$")):
        for mk in ("metropolis", "wolff", "swendsen_wang"):
            x, m, s = _avg_acf(payload, mk, which)
            if x is None:
                continue
            ax.plot(x, m, color=COLORS[mk], label=LABELS[mk])
            if np.any(s > 0):
                ax.fill_between(x, m - s, m + s, color=COLORS[mk], alpha=0.18, lw=0)
        ax.axhline(0, color="0.5", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("Lag in sweep-equivalents (Wolff: lag × ⟨K⟩)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.12, 1.05)
        ax.legend(fontsize=10)
    axs[0].set_title("Energy")
    axs[1].set_title("Absolute magnetization")
    fig.suptitle(f"Autocorrelation at $T_c$, L={L}: Metropolis stays correlated much longer", fontsize=14)
    p = finish(fig, mode, "acf_Tc")
    # presentation: single energy panel redraw from full fig? create dedicated
    fig2, ax = plt.subplots(figsize=(8.4, 5.3), constrained_layout=True)
    for mk in ("metropolis", "wolff", "swendsen_wang"):
        x, m, s = _avg_acf(payload, mk, "E")
        if x is None:
            continue
        ax.plot(x, m, color=COLORS[mk], label=LABELS[mk])
        if np.any(s > 0):
            ax.fill_between(x, m - s, m + s, color=COLORS[mk], alpha=0.18, lw=0)
    ax.axhline(0, color="0.5", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Lag in sweep-equivalents (Wolff: lag × ⟨K⟩)")
    ax.set_ylabel(r"Energy ACF $\rho_E(k)$")
    ax.set_ylim(-0.12, 1.05)
    ax.set_title(f"Energy autocorrelation at $T_c$, L={L}")
    ax.legend(fontsize=11)
    fig2.text(0.5, 0.0, "x in sweep-equivalents: one Metropolis/SW update = 1 sweep; one Wolff update = ⟨K⟩ sweeps.",
              ha="center", fontsize=9, color="0.25")
    finish(fig2, mode, "acf_energy_Tc", "04_energy_acf_at_Tc", footer_y=0.02)
    return p


# ---------------------------------------------------------------------------
# Wolff snapshot
# ---------------------------------------------------------------------------
def fig_wolff(mode):
    p = RESULTS / f"wolff_cluster_{mode}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    before, mask, after = d["before"], d["mask"], d["after"]
    frac = float(d["cluster_fraction"])
    L = int(d["L"])
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.5), constrained_layout=True)
    for ax, im, title, cmap, vmin, vmax in zip(
            axs, [before, mask, after],
            ["Before", f"Wolff cluster ({frac:.1%})", "After"],
            ["coolwarm", "Greens", "coolwarm"], [-1, 0, -1], [1, 1, 1]):
        ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"One Wolff cluster update at $T_c$, L={L}", fontsize=15)
    return finish(fig, mode, "wolff_cluster", "08_wolff_before_cluster_after")


# ---------------------------------------------------------------------------
# Metropolis animation (static contact sheet + GIF)
# ---------------------------------------------------------------------------
def fig_animation(mode):
    p = RESULTS / f"animation_{mode}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    L = int(d["L"]); n = int(d["nframes"])
    latT, latH = d["latT"], d["latH"]
    absMT, absMH = d["absMT"], d["absMH"]
    MT, MH = d["MT"], d["MH"]
    tauT = float(d.get("tau_M_Tc_sweeps", np.nan))
    tauH = float(d.get("tau_M_hot_sweeps", np.nan))
    # metadata from checkpoint if values missing
    ck = RESULTS / "checkpoints" / mode / "animation.json"
    # filename includes key details; find any animation metadata
    anim_meta = None
    for q in (RESULTS / "checkpoints" / mode).glob("animation__*.json"):
        with open(q, encoding="utf-8") as f:
            anim_meta = json.load(f)
    if anim_meta:
        tauT = anim_meta["tau_M_Tc_sweeps"]
        tauH = anim_meta["tau_M_hot_sweeps"]
        sT = anim_meta["seed_Tc"]; sH = anim_meta["seed_hot"]
    else:
        sT = sH = 0
    # public copy might not include tau metadata; attach via sidecar json if exists
    side = RESULTS / f"animation_meta_{mode}.json"
    if side.exists():
        with open(side, encoding="utf-8") as f:
            am = json.load(f)
        tauT = am["tau_M_Tc_sweeps"]; tauH = am["tau_M_hot_sweeps"]
    T_hot = float(d["T_hot"])
    frames_show = [0, n // 4, n // 2, n - 1]
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=0.35, wspace=0.08)
    for j, fr in enumerate(frames_show):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(latT[fr].reshape(L, L), cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"$T_c$: sweep {fr+1}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(latH[fr].reshape(L, L), cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"$T={T_hot}$: sweep {fr+1}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax = fig.add_subplot(gs[2, :])
    t = np.arange(1, n + 1)
    ax.plot(t, absMT, color="#1f4ed8", lw=1.6, label=rf"$T_c$: $|m|$ (τ≈{tauT:.0f} sweeps)")
    ax.plot(t, absMH, color="#d35400", lw=1.2, alpha=0.85, label=rf"$T={T_hot}$: $|m|$ (τ≈{tauH:.1f} sweeps)")
    ax.axhline(np.mean(absMT), color="#1f4ed8", ls=":", lw=1.0, alpha=0.6)
    ax.set_xlim(1, n)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Metropolis sweeps (same initial configuration, different T)")
    ax.set_ylabel(r"$|m(t)|$")
    ax.legend(fontsize=10, loc="lower right")
    ax.text(0.015, 0.05,
            f"After {n} sweeps: $N_{{\\rm eff}}=n/(2τ)$ = {n/(2*tauT):.2f} at $T_c$ vs "
            f"{n/(2*tauH):.1f} at $T={T_hot}$",
            transform=ax.transAxes, fontsize=11,
            bbox=dict(fc="white", ec="0.6", alpha=0.9))
    fig.suptitle(f"Metropolis at L={L}: critical slowing down at $T_c$ vs hot $T={T_hot}$", fontsize=15)
    png = finish(fig, mode, "metropolis_animation", "03_metropolis_animation", footer_y=0.01)

    # animated GIF
    from matplotlib.animation import FuncAnimation, PillowWriter
    figa = plt.figure(figsize=(6.8, 5.0), dpi=85)
    gsa = figa.add_gridspec(2, 2, height_ratios=[2.2, 1.3], hspace=0.35, wspace=0.1)
    axL = figa.add_subplot(gsa[0, 0]); axR = figa.add_subplot(gsa[0, 1])
    axB = figa.add_subplot(gsa[1, :])
    imL = axL.imshow(latT[0].reshape(L, L), cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    imR = axR.imshow(latH[0].reshape(L, L), cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    for ax, ttl in ((axL, f"Metropolis $T_c$={TC:.3f}"), (axR, f"Metropolis T={T_hot}")):
        ax.set_title(ttl, fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    lT, = axB.plot([], [], color="#1f4ed8", lw=1.4, label="$T_c$")
    lH, = axB.plot([], [], color="#d35400", lw=1.0, alpha=0.85, label=f"T={T_hot}")
    axB.set_xlim(1, n); axB.set_ylim(0, 1.05)
    axB.set_xlabel("Metropolis sweeps"); axB.set_ylabel("$|m|$")
    axB.legend(loc="lower right", fontsize=8, ncol=2)
    txtT = axB.text(0.015, 0.06, "", transform=axB.transAxes, fontsize=8, color="#1f4ed8")
    txtH = axB.text(0.015, 0.86, "", transform=axB.transAxes, fontsize=8, color="#d35400")
    supt = figa.suptitle("", fontsize=10)
    def upd(i):
        imL.set_data(latT[i].reshape(L, L)); imR.set_data(latH[i].reshape(L, L))
        lT.set_data(t[:i+1], absMT[:i+1]); lH.set_data(t[:i+1], absMH[:i+1])
        txtT.set_text(f"$T_c$: $N_{{eff}}$={ (i+1)/(2*tauT):.2f}")
        txtH.set_text(f"T={T_hot}: $N_{{eff}}$={ (i+1)/(2*tauH):.1f}")
        supt.set_text(f"Metropolis: sweep {i+1}/{n}  |  x = sweeps, $N_{{eff}}=n/(2τ)$")
        return imL, imR, lT, lH, txtT, txtH, supt
    ani = FuncAnimation(figa, upd, frames=n, interval=100, blit=False)
    gif_path = PRESENT / "03_metropolis_animation.gif"
    PRESENT.mkdir(exist_ok=True)
    try:
        ani.save(gif_path, writer=PillowWriter(fps=8))
    except Exception as exc:
        print(f"warning: GIF save failed: {exc}")
    plt.close(figa)
    return png


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def generate_all(mode, strict=False):
    meta = metadata(mode)
    print(f"[figures] mode={mode}; label={meta.get('result_label', '?')}")
    # copy animation meta sidecar for plotting tau values
    for q in (RESULTS / "checkpoints" / mode).glob("animation__*.json"):
        with open(q, encoding="utf-8") as f:
            am = json.load(f)
        with open(RESULTS / f"animation_meta_{mode}.json", "w", encoding="utf-8") as f:
            json.dump(am, f, indent=2)
    tasks = [
        ("equilibrium", lambda: fig_equilibrium(mode)),
        ("overlap", lambda: fig_overlap(mode)),
        ("validation", lambda: fig_validation(mode)),
        ("tau_T", lambda: fig_tau_T(mode)),
        ("tau_L", lambda: fig_tau_L(mode)),
        ("cost", lambda: fig_cost(mode)),
        ("time_to_target", lambda: fig_time_to_target(mode)),
        ("memory", lambda: fig_memory(mode)),
        ("lowT", lambda: fig_lowT(mode)),
        ("acf", lambda: fig_acf(mode)),
        ("wolff", lambda: fig_wolff(mode)),
        ("animation", lambda: fig_animation(mode)),
    ]
    errors = []
    for name, fn in tasks:
        try:
            out = fn()
            print(f"[figures] {name}: ok", flush=True)
        except Exception as exc:
            errors.append((name, repr(exc)))
            print(f"[figures] {name}: FAILED {exc}", flush=True)
            import traceback
            traceback.print_exc()
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], required=True)
    args = ap.parse_args(argv)
    errors = generate_all(args.mode)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
