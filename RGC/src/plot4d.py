"""
4D Ising publication-quality figures (300 DPI).

Figures generated:
1. Binder cumulant Q_L(T) for L in {4,6,8,10,12,16} — crossing near Tc
2. Magnetisation <|m|>(T) and susceptibility chi(T) — raw + FSS collapse
3. Specific heat C_max(L) with both log-divergent and bounded fits
4. Autocorrelation time tau vs L on log-log (Metropolis vs Wolff) with z fits
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator

from ising.analysis import save_figure, style_axis, COLORS, TC_COLOR

from .analysis4d import (
    TC, NU_MF, BETA_MF, GAMMA_MF,
    fss_scaling_vars, fss_collapse,
    fit_log_divergence, fit_bounded_convergence,
)
from .simulate4d import L_VALUES, _data_path, _fig_path
from .analysis4d import load_phase1_data, load_specific_heat, load_tau_scaling


# Colour palette per L (distinguishable, colourblind-friendly)
L_COLORS = {
    4:  "#1f77b4",   # blue
    6:  "#ff7f0e",   # orange
    8:  "#2ca02c",   # green
    10: "#d62728",   # red
    12: "#9467bd",   # purple
    16: "#8c564b",   # brown
}
L_MARKERS = {
    4:  "o",
    6:  "s",
    8:  "^",
    10: "D",
    12: "v",
    16: "p",
}


def _tc_line(ax, Tmax=None, label="Tc = 6.68026"):
    """Draw a vertical dashed grey line at Tc."""
    ax.axvline(TC, color=TC_COLOR, linestyle="--", linewidth=1.2, label=label)
    if Tmax:
        ax.set_xlim(right=Tmax)


# ===========================================================================
# Figure 1: Binder cumulant
# ===========================================================================

def plot_binder(save=True, dpi=300):
    """Binder cumulant Q_L(T) for all L — crossing near Tc."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for L in L_VALUES:
        data = load_phase1_data(L)
        T = data["T"]
        Q = data["Binder"]
        # Find the crossing region — cut off high-T tail where Q~0
        mask = Q > 0.05
        ax.plot(T[mask], Q[mask],
                color=L_COLORS[L], marker=L_MARKERS[L], linestyle="-",
                markersize=5, linewidth=1.5, label=f"L = {L}",
                markeredgecolor="white", markeredgewidth=0.3)

    _tc_line(ax)
    ax.set_xlabel("Temperature $T$", fontsize=14)
    ax.set_ylabel("Binder cumulant $Q_L = 1 - \\langle M^4 \\rangle / (3\\langle M^2 \\rangle^2)$",
                  fontsize=12)
    ax.set_title("4D Ising Model — Binder Cumulant Crossing\n(Lundow & Markström, arXiv:1202.3031)",
                 fontsize=13)
    ax.legend(fontsize=11, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=11)

    # Annotate the crossing region
    ax.annotate(f"$T_c \\approx {TC}$", xy=(TC, 0.25),
                xytext=(TC + 0.15, 0.45),
                fontsize=10, color=TC_COLOR,
                arrowprops=dict(arrowstyle="->", color=TC_COLOR, lw=1.2))

    fig.tight_layout()
    name = "binder_cumulant"
    if save:
        return save_figure(fig, _fig_path(""), name, dpi=dpi)
    return fig


# ===========================================================================
# Figure 2a: Magnetisation and 2b: Susceptibility (raw)
# ===========================================================================

def plot_mag_susc(save=True, dpi=300):
    """Magnetisation <|m|> and susceptibility chi as function of T, all L."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    # --- Magnetisation ---
    for L in L_VALUES:
        data = load_phase1_data(L)
        ax1.plot(data["T"], data["M_mean"],
                 color=L_COLORS[L], marker=L_MARKERS[L], linestyle="-",
                 markersize=4, linewidth=1.4, label=f"L = {L}",
                 markeredgecolor="white", markeredgewidth=0.2)
    _tc_line(ax1)
    ax1.set_xlabel("Temperature $T$", fontsize=13)
    ax1.set_ylabel("$\\langle |m| \\rangle$", fontsize=14)
    ax1.set_title("Magnetisation vs Temperature", fontsize=13)
    ax1.legend(fontsize=10, loc="upper right")
    ax1.grid(True, alpha=0.25)
    ax1.tick_params(labelsize=11)

    # --- Susceptibility ---
    for L in L_VALUES:
        data = load_phase1_data(L)
        ax2.plot(data["T"], data["chi"],
                 color=L_COLORS[L], marker=L_MARKERS[L], linestyle="-",
                 markersize=4, linewidth=1.4, label=f"L = {L}",
                 markeredgecolor="white", markeredgewidth=0.2)
    _tc_line(ax2)
    ax2.set_xlabel("Temperature $T$", fontsize=13)
    ax2.set_ylabel("$\\chi = \\frac{N}{T} \\mathrm{Var}(|m|)$", fontsize=13)
    ax2.set_title("Susceptibility vs Temperature", fontsize=13)
    ax2.legend(fontsize=10, loc="upper right")
    ax2.grid(True, alpha=0.25)
    ax2.tick_params(labelsize=11)

    fig.suptitle("4D Ising Model — Order Parameter & Susceptibility\n"
                 f"(Mean-field exponents: $\\nu={NU_MF}$, $\\beta={BETA_MF}$, $\\gamma={GAMMA_MF}$)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    name = "mag_susc"
    if save:
        return save_figure(fig, _fig_path(""), name, dpi=dpi)
    return fig


# ===========================================================================
# Figure 3: FSS data collapse
# ===========================================================================

def plot_fss_collapse(save=True, dpi=300):
    """FSS collapse of magnetisation and susceptibility using MF exponents."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    # Collect data per L
    T_all = []
    M_all = []
    chi_all = []
    for L in L_VALUES:
        data = load_phase1_data(L)
        T_all.append(data["T"])
        M_all.append(data["M_mean"])
        chi_all.append(data["chi"])

    collapse = fss_collapse(T_all, M_all, chi_all, L_VALUES)

    # --- Magnetisation collapse: y = m * L^{beta/nu} vs x = (T-Tc)/Tc * L^{1/nu} ---
    for i, L in enumerate(L_VALUES):
        ax1.plot(collapse["x"][i], collapse["y_mag"][i],
                 color=L_COLORS[L], marker=L_MARKERS[L], linestyle="-",
                 markersize=4, linewidth=1.4, label=f"L = {L}",
                 markeredgecolor="white", markeredgewidth=0.2)
    ax1.axvline(0, color=TC_COLOR, linestyle="--", linewidth=1.2, label="$T = T_c$")
    ax1.set_xlabel("FSS scaling variable $x = \\frac{T-T_c}{T_c} L^{1/\\nu}$", fontsize=11)
    ax1.set_ylabel("$m \\cdot L^{\\beta/\\nu}$  (with $\\beta/\\nu = 1$)", fontsize=12)
    ax1.set_title("FSS Collapse — Magnetisation\n"
                  f"($\ \\nu={NU_MF},\\ \\beta={BETA_MF},\\ \\gamma={GAMMA_MF}$, mean-field)",
                  fontsize=12)
    ax1.legend(fontsize=10, loc="best")
    ax1.grid(True, alpha=0.25)
    ax1.tick_params(labelsize=11)

    # --- Susceptibility collapse: y = chi / L^{gamma/nu} vs x ---
    for i, L in enumerate(L_VALUES):
        ax2.plot(collapse["x"][i], collapse["y_susc"][i],
                 color=L_COLORS[L], marker=L_MARKERS[L], linestyle="-",
                 markersize=4, linewidth=1.4, label=f"L = {L}",
                 markeredgecolor="white", markeredgewidth=0.2)
    ax2.axvline(0, color=TC_COLOR, linestyle="--", linewidth=1.2, label="$T = T_c$")
    ax2.set_xlabel("FSS scaling variable $x = \\frac{T-T_c}{T_c} L^{1/\\nu}$", fontsize=11)
    ax2.set_ylabel("$\\chi / L^{\\gamma/\\nu}$  (with $\\gamma/\\nu = 2$)", fontsize=12)
    ax2.set_title("FSS Collapse — Susceptibility\n"
                  f"($\ \\nu={NU_MF},\\ \\beta={BETA_MF},\\ \\gamma={GAMMA_MF}$, mean-field)",
                  fontsize=12)
    ax2.legend(fontsize=10, loc="best")
    ax2.grid(True, alpha=0.25)
    ax2.tick_params(labelsize=11)

    fig.suptitle("Finite-Size Scaling Data Collapse — 4D Ising Model\n"
                 "Verification of mean-field critical exponents",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    name = "fss_collapse"
    if save:
        return save_figure(fig, _fig_path(""), name, dpi=dpi)
    return fig


# ===========================================================================
# Figure 4: Specific heat — Lundow & Markström Fig. 4 reproduction
# ===========================================================================

def plot_specific_heat(save=True, dpi=300):
    """C_max(L) at Tc with logarithmic and bounded fits — the controversy."""
    sc = load_specific_heat()
    Ls = sc["L"]
    C_max = sc["C_max"]
    C_max_err = sc["C_max_err"]

    fig, ax = plt.subplots(figsize=(9, 6))

    # Data points
    ax.errorbar(Ls, C_max, yerr=C_max_err, fmt="o", color="black",
                markersize=8, linewidth=1.5, capsize=4, capthick=1.5,
                label="Wolff simulation (this work)", zorder=5)

    # Fit 1: Logarithmic divergence  C = a + b * (ln L)^{1/3}
    L_fit = np.linspace(min(Ls), max(Ls), 200)
    log_fit = fit_log_divergence(Ls, C_max, C_max_err)
    log_pred = log_fit["a"] + log_fit["b"] * (np.log(L_fit) ** (1/3))
    ax.plot(L_fit, log_pred, color="#1f77b4", linewidth=2.2,
            label=f"Logarithmic: $C = {log_fit['a']:.3f} + {log_fit['b']:.3f}(\\ln L)^{1/3}$\n"
                  f"  $\\chi^2_\\mathrm{{dof}} = {log_fit['chi2_dof']:.3f}$",
            linestyle="-", zorder=3)

    # Fit 2: Bounded convergence  C = c0 + c1 * L^{-lambda}
    bnd_fit = fit_bounded_convergence(Ls, C_max, C_max_err)
    bnd_pred = bnd_fit["c0"] + bnd_fit["c1"] * (L_fit ** (-bnd_fit["lambda"]))
    ax.plot(L_fit, bnd_pred, color="#d62728", linewidth=2.2,
            label=f"Bounded: $C = {bnd_fit['c0']:.3f} + {bnd_fit['c1']:.3f}\\,L^{{-{bnd_fit['lambda']:.3f}}}$\n"
                  f"  $\\chi^2_\\mathrm{{dof}} = {bnd_fit['chi2_dof']:.3f}$",
            linestyle="--", zorder=3)

    # Annotations
    ax.set_xlabel("Linear lattice size $L$", fontsize=14)
    ax.set_ylabel("$C_{\\max}(L) = (N/T_c^2) \\mathrm{Var}(E) \\, | \\, T=T_c$",
                  fontsize=12)
    ax.set_title("4D Ising Specific Heat at $T_c$\n"
                 "Lundow & Markström (arXiv:1202.3031) — The Divergence Controversy",
                 fontsize=13)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=11)

    # Text box explaining the degeneracy
    textstr = (
        "Both fits describe the data almost equally well\n"
        "at moderate L — distinguishing them requires\n"
        "simulations at much larger lattices."
    )
    props = dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.7,
                 edgecolor="gray", linewidth=0.8)
    ax.text(0.97, 0.97, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", horizontalalignment="right", bbox=props)

    fig.tight_layout()
    name = "specific_heat"
    if save:
        return save_figure(fig, _fig_path(""), name, dpi=dpi)
    return fig


# ===========================================================================
# Figure 5: Dynamical scaling — tau vs L (Metropolis vs Wolff)
# ===========================================================================

def plot_tau_scaling(save=True, dpi=300):
    """Integrated autocorrelation time tau vs L on log-log for Metropolis vs Wolff."""
    tau_data = load_tau_scaling()
    Ls = tau_data["L"]

    fig, ax = plt.subplots(figsize=(9, 6))

    # Metropolis
    tau_metr = tau_data["tau_metropolis"]  # shape (n_L, n_reps)
    tau_metr_mean = np.nanmean(tau_metr, axis=1)
    tau_metr_std = np.nanstd(tau_metr, axis=1, ddof=1) / np.sqrt(tau_metr.shape[1])
    ax.errorbar(Ls, tau_metr_mean, yerr=2.0 * tau_metr_std,
                fmt="o", color=COLORS[0], markersize=7, linewidth=1.8,
                capsize=4, capthick=1.2,
                label="Metropolis", zorder=4)

    # Fit Metropolis z
    z_metr = tau_data["Metropolis_z_mean"]
    z_metr_std = tau_data["Metropolis_z_std"]
    A_metr = np.exp(np.polyfit(np.log(Ls), np.log(tau_metr_mean), 1)[1])
    L_fit = np.linspace(min(Ls) * 0.8, max(Ls) * 1.2, 100)
    ax.plot(L_fit, A_metr * L_fit ** z_metr,
            color=COLORS[0], linestyle="--", linewidth=2.0,
            label=f"Metropolis: $z = {z_metr:.2f} \\pm {z_metr_std:.2f}$  (MF limit $z \\approx 2.0$)",
            zorder=2)

    # Wolff
    tau_wolff = tau_data["tau_wolff"]  # shape (n_L, n_reps)
    tau_wolff_mean = np.nanmean(tau_wolff, axis=1)
    tau_wolff_std = np.nanstd(tau_wolff, axis=1, ddof=1) / np.sqrt(tau_wolff.shape[1])
    ax.errorbar(Ls, tau_wolff_mean, yerr=2.0 * tau_wolff_std,
                fmt="s", color=COLORS[1], markersize=7, linewidth=1.8,
                capsize=4, capthick=1.2,
                label="Wolff", zorder=4)

    # Fit Wolff z
    z_wolff = tau_data["Wolff_z_mean"]
    z_wolff_std = tau_data["Wolff_z_std"]
    A_wolff = np.exp(np.polyfit(np.log(Ls), np.log(tau_wolff_mean), 1)[1])
    ax.plot(L_fit, A_wolff * L_fit ** z_wolff,
            color=COLORS[1], linestyle="--", linewidth=2.0,
            label=f"Wolff: $z = {z_wolff:.2f} \\pm {z_wolff_std:.2f}$  (eliminates CSD, $z \\approx 0$)",
            zorder=2)

    # Reference line for z=2
    ref_A = tau_metr_mean[0] / (Ls[0] ** 2)
    ax.plot(L_fit, ref_A * L_fit ** 2, color="grey", linestyle=":", linewidth=1.5,
            alpha=0.6, label="Reference: $z = 2.0$ (mean-field Metropolis limit)")

    ax.set_xlabel("Linear lattice size $L$", fontsize=14)
    ax.set_ylabel("Integrated autocorrelation time $\\tau_{\\mathrm{int}}$ (sweep-equivalents)",
                  fontsize=12)
    ax.set_title("Critical Slowing Down in the 4D Ising Model\n"
                 "Dynamical critical exponent $z$ — Metropolis vs Wolff at $T = T_c$",
                 fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.25, which="both")
    ax.tick_params(labelsize=11)

    # Annotation about the physics
    textstr = (
        "Metropolis: $\\tau \\sim L^z$ with $z \\sim 2.0$ → critical slowing down\n"
        "Wolff:      $\\tau \\sim L^z$ with $z \\sim 0$ → cluster algorithm\n"
        "eliminates CSD, enabling large-scale simulations at $T_c$."
    )
    props = dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8,
                 edgecolor="grey", linewidth=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", horizontalalignment="left", bbox=props)

    fig.tight_layout()
    name = "tau_scaling"
    if save:
        return save_figure(fig, _fig_path(""), name, dpi=dpi)
    return fig


# ===========================================================================
# Combined figure maker
# ===========================================================================

def make_all_figures(dpi=300):
    """Generate all four figures and return a list of saved file paths."""
    print("Generating figures (300 DPI)...")
    paths = []
    paths.append(plot_binder(save=True, dpi=dpi))
    print("  [1/4] Binder cumulant — done")
    paths.append(plot_mag_susc(save=True, dpi=dpi))
    print("  [2/4] Magnetisation & susceptibility — done")
    paths.append(plot_fss_collapse(save=True, dpi=dpi))
    print("  [3/4] FSS data collapse — done")
    paths.append(plot_specific_heat(save=True, dpi=dpi))
    print("  [4/4] Specific heat controversy — done")
    print(f"\nAll figures saved to {os.path.abspath(_fig_path(''))}")
    return paths
