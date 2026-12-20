#!/usr/bin/env python
"""Build the 30-minute talk deck: Critical_Slowing_Down_Talk_30min.pptx

Renders LaTeX-style formulas to images (matplotlib mathtext, Computer Modern),
generates a Metropolis quench visual (Tc vs T=3.5), and assembles a16:9
PowerPoint with speaker notes timed for a30-minute presentation.

Usage:  .venv/bin/python scripts/build_pptx.py
"""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
FDIR = "/tmp/pptx_formulas"
os.makedirs(FDIR, exist_ok=True)

# ------------------------------------------------------------------ palette
DARK = RGBColor(0x16, 0x32, 0x4F)
METRO = RGBColor(0x1F, 0x77, 0xB4)
WOLFF = RGBColor(0xFF, 0x7F, 0x0E)
SW = RGBColor(0x2C, 0xA0, 0x2C)
GRAY = RGBColor(0x70, 0x70, 0x70)
LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
GREENF = RGBColor(0xEE, 0xF7, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x20, 0x20, 0x20)

SW_W, SW_H = 13.333, 7.5

# ------------------------------------------------------------------ formulas
FORMULAS = {
    "H": r"$H = -J\sum_{\langle i,j\rangle} s_i s_j - h\sum_i s_i$",
    "Tc": r"$T_c = \frac{2J}{k_B\ln\left(1+\sqrt{2}\right)} \approx 2.269\,J/k_B$",
    "c": r"$c = \frac{1}{Nk_B T^2}\left(\langle E^2\rangle - \langle E\rangle^2\right)$",
    "dE": r"$\Delta E = 2J s_i \sum_{\delta} s_\delta,\qquad P_{\rm acc} = \min\!\left(1,\, e^{-\beta \Delta E}\right)$",
    "wolffp": r"$p = 1 - e^{-2\beta J}$",
    "conv": r"$\tau^{\rm sweep} = \tau^{\rm native} \cdot \langle K \rangle$",
    "rho": r"$\rho(k) = \frac{\langle O(t)\,O(t+k)\rangle - \langle O\rangle^2}{{\rm Var}(O)}$",
    "tau": r"$\tau_{\rm int} = \frac{1}{2} + \sum_{k=1}^{w} \rho(k), \qquad w \geq c\,\tau_{\rm int}\ \ (c = 5.5)$",
    "neff": r"$N_{\rm eff} = \frac{N_{\rm samples}}{2\,\tau_{\rm int}}$",
    "se": r"${\rm SE}(O) = \sqrt{\frac{2\,\tau_{\rm int}\ {\rm Var}(O)}{N_{\rm sweeps}}}$",
    "z": r"$\tau = A\, L^{z}$",
    "beta": r"$m \propto \left(1 - T/T_c\right)^{\beta}, \qquad \beta_{\rm 2D\,Ising} = \frac{1}{8} = 0.125$",
    "intE": r"$E(T) = E_0 + \int_0^{T} C(T')\, dT'$",
    "neff150": r"$N_{\rm eff}(150\ {\rm sweeps}) = 0.53 \ \ \text{vs}\ \ 29$",
}


def render_formulas():
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    paths = {}
    for key, tex in FORMULAS.items():
        fig = plt.figure(figsize=(0.4, 0.4), dpi=300)
        fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=26)
        out = os.path.join(FDIR, f"{key}.png")
        fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        paths[key] = out
    return paths


# ------------------------------------------------------- quench visual (fig)
def build_quench_figure():
    """Ordered lattice quenched at Tc vs T=3.5 for150 Metropolis sweeps."""
    sys.path.insert(0, ROOT)
    from ising.core import metropolis, neighbors, seed_rng

    L = 32
    nn = neighbors(L)
    s0 = np.ones(L * L, dtype=np.int8)
    panels = []
    for T in (2.269185, 3.5):
        seed_rng(20261219)
        s = s0.copy()
        for _ in range(150):
            metropolis(s, nn, T)
        panels.append(s.copy())

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.0), dpi=200)
    for ax, s, T, note in zip(
        axs, panels, (2.269185, 3.5),
        ("T = Tc:  still correlated\n$N_{eff}$ = 0.53 after 150 sweeps",
         "T = 3.5:  fully randomised\n$N_{eff}$ = 29 after 150 sweeps"),
    ):
        ax.imshow(s.reshape(L, L), cmap="coolwarm", vmin=-1, vmax=1,
                  interpolation="nearest")
        ax.set_title(f"Metropolis at T = {T:.3f}" if T < 3 else "Metropolis at T = 3.5",
                     fontsize=12)
        ax.text(0.5, -0.14, note, transform=ax.transAxes, ha="center",
                va="top", fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Quench from the ordered state — one configuration after 150 sweeps",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = os.path.join(FIG, "10_quench_Tc_vs_T35.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ helpers
def add_text(slide, l, t, w, h, text, size=18, color=BLACK, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False,
             font="Calibri"):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    r.font.name = font
    return tb


def add_rich(slide, l, t, w, h, runs, size=18, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line_spacing=1.0):
    """runs: list of paragraphs; each paragraph = list of (text, dict) runs."""
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        for text, fmt in para:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(fmt.get("size", size))
            r.font.bold = fmt.get("bold", False)
            r.font.italic = fmt.get("italic", False)
            r.font.color.rgb = fmt.get("color", BLACK)
            r.font.name = fmt.get("font", "Calibri")
    return tb


def add_bullets(slide, l, t, w, h, items, size=17, color=BLACK, spacing=1.15):
    """items: list of (level, text) or (level, text, fmt_dict)."""
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        lvl, text = item[0], item[1]
        fmt = item[2] if len(item) > 2 else {}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = lvl
        p.line_spacing = spacing
        r = p.add_run()
        bullet = "•  " if lvl == 0 else "–  "
        r.text = bullet + text
        r.font.size = Pt(fmt.get("size", size - 1.5 * lvl))
        r.font.bold = fmt.get("bold", False)
        r.font.color.rgb = fmt.get("color", color)
        r.font.name = "Calibri"
    return tb


def add_box(slide, l, t, w, h, fill=LIGHT, line=None, radius=True):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(l), Inches(t), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1.25)
    shape.shadow.inherit = False
    return shape


def add_pic(slide, path, l, t, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(path, Inches(l), Inches(t), **kw)


def pic_h(path, w):
    """height for a picture of width w preserving aspect."""
    im = Image.open(path)
    return w * im.height / im.width


def add_table(slide, data, l, t, w, h, col_w=None, font_size=12,
              header_fill=DARK, header_color=WHITE, cell_align=PP_ALIGN.CENTER,
              bold_rows=(), first_col_left=True):
    rows, cols = len(data), len(data[0])
    gt = slide.shapes.add_table(rows, cols, Inches(l), Inches(t),
                                Inches(w), Inches(h)).table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            gt.columns[i].width = Inches(w * cw / total)
    for ri, row in enumerate(data):
        for ci, val in enumerate(row):
            cell = gt.cell(ri, ci)
            cell.text = str(val)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            p = cell.text_frame.paragraphs[0]
            p.alignment = (PP_ALIGN.LEFT if (ci == 0 and first_col_left and ri > 0)
                           else cell_align)
            for r in p.runs:
                r.font.size = Pt(font_size)
                r.font.name = "Calibri"
                if ri == 0:
                    r.font.bold = True
                    r.font.color.rgb = header_color
                else:
                    r.font.color.rgb = BLACK
                    if ri in bold_rows:
                        r.font.bold = True
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if ri % 2 else LIGHT
    return gt


def title_bar(slide, text, num=None, total=20):
    add_text(slide, 0.5, 0.22, 11.6, 0.75, text, size=27, bold=True, color=DARK)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.02),
                                 Inches(12.33), Inches(0.045))
    bar.fill.solid()
    bar.fill.fore_color.rgb = METRO
    bar.line.fill.background()
    bar.shadow.inherit = False
    add_text(slide, 0.5, 7.08, 8.0, 0.3,
             "Critical slowing down — 2D Ising Monte Carlo", size=10, color=GRAY)
    if num is not None:
        add_text(slide, 11.6, 7.08, 1.4, 0.3, f"{num} / {total}", size=10,
                 color=GRAY, align=PP_ALIGN.RIGHT)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def caption(slide, l, t, w, text, size=11):
    add_text(slide, l, t, w, 0.5, text, size=size, color=GRAY, italic=True)


# ================================================================== build
def main():
    F = render_formulas()
    quench = build_quench_figure()

    prs = Presentation()
    prs.slide_width = Inches(SW_W)
    prs.slide_height = Inches(SW_H)
    blank = prs.slide_layouts[6]
    N = 20

    # ----------------------------------------------------------1 title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0,
                            prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    bg.line.fill.background()
    bg.shadow.inherit = False
    add_text(s, 0.8, 1.9, 11.7, 1.9,
             "Critical Slowing Down of Metropolis\nMonte Carlo in the 2D Ising Model",
             size=40, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 3.75, 11.7, 0.6,
             "— and how the Wolff & Swendsen–Wang cluster algorithms remove it",
             size=19, color=RGBColor(0xBF, 0xD3, 0xE6), align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 4.7, 11.7, 0.5,
             "30-minute presentation  ·  19 December 2026",
             size=15, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 5.6, 11.7, 0.8,
             "Repo: AmirhoseynpowAsghari/computation_physics_2026  ·  analyses A–E, tests, figures\n"
             "Companion handout: Critical_Slowing_Down_Handout.pdf",
             size=12, color=RGBColor(0x9A, 0xB4, 0xCC), align=PP_ALIGN.CENTER)
    notes(s, "0:00–1:00 — Welcome. Title the talk; state that everything shown is "
             "reproducible from the repository (quick-mode sandbox numbers, labeled as such). "
             "Mention the companion PDF handout for detail.")

    # ----------------------------------------------------------2 message
    s = prs.slides.add_slide(blank)
    title_bar(s, "The message of this talk", 2, N)
    box = add_box(s, 0.6, 1.35, 12.13, 2.35, fill=LIGHT, line=METRO)
    add_rich(s, 0.85, 1.5, 11.6, 2.05, [
        [("Near T", {"size": 19}), ("c", {"size": 13}),
         (", Metropolis single-spin-flip MC still gives ", {"size": 19}),
         ("correct equilibrium", {"size": 19, "bold": True}),
         (" samples — but consecutive configs stay strongly correlated.", {"size": 19})],
        [("τ peaks at T", {"size": 19}), ("c", {"size": 13}),
         (" and grows as τ ∝ L", {"size": 19}), ("z", {"size": 13}),
         (" with z ≈ 2.17 → the cost of one ", {"size": 19}),
         ("independent", {"size": 19, "bold": True}),
         (" sample explodes as ≈ L⁴.", {"size": 19})],
        [("Wolff and Swendsen–Wang sample the same equilibrium but change the ",
          {"size": 19}), ("scaling", {"size": 19, "bold": True}),
         (": z ≈ 0.2–0.35.", {"size": 19})],
    ], line_spacing=1.15)
    cards = [
        ("z = 2.24 ± 0.08", "Metropolis τ(|m|) vs L at Tc\n(literature 2.17 — within 1σ)", METRO),
        ("20–66×", "slower per independent sample\nthan Wolff at Tc, L = 32, SE = 10⁻³", WOLFF),
        ("z ≈ 0.22", "Wolff / SW exponent —\ncritical slowing down removed", SW),
    ]
    for i, (big, small, col) in enumerate(cards):
        x = 0.6 + i * 4.18
        add_box(s, x, 4.0, 3.95, 2.5, fill=WHITE, line=col)
        add_text(s, x + 0.15, 4.3, 3.65, 0.8, big, size=30, bold=True,
                 color=col, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.15, 5.25, 3.65, 1.1, small, size=14, color=BLACK,
                 align=PP_ALIGN.CENTER)
    notes(s, "1:00–2:15 — Deliver the single take-home message FIRST: validity kept, "
             "dynamics destroyed, cluster methods fix the scaling. Point at the three "
             "numbers: exponent match with literature, the practical speedup, the "
             "cluster exponent. Everything later is evidence for these three cards.")

    # ----------------------------------------------------------3 outline
    s = prs.slides.add_slide(blank)
    title_bar(s, "Outline (30 minutes)", 3, N)
    rows = [
        ("1", "Model & equilibrium — what we measure", "4 min", "Ising Hamiltonian, exact Tc, ⟨e⟩, ⟨|m|⟩, c(T)"),
        ("2", "Why2D? Real materials & the experiment link", "3 min", "How labs make2D materials; β = 1/8 test"),
        ("3", "Algorithms & correlation analysis", "6 min", "Metropolis / Wolff / SW; ρ(k), τ_int, N_eff"),
        ("4", "Results: analyses A–E", "12 min", "τ(T), τ vs L (z), CPU cost, memory, low-T control"),
        ("5", "Measurement chain, limitations, takeaways", "5 min", "Validation, honest caveats, final numbers"),
    ]
    y = 1.45
    for num, title, tm, sub in rows:
        add_box(s, 0.7, y, 12.0, 0.95, fill=LIGHT, line=None)
        add_text(s, 0.9, y + 0.14, 0.7, 0.7, num, size=26, bold=True, color=METRO)
        add_text(s, 1.7, y + 0.10, 8.6, 0.45, title, size=18, bold=True, color=DARK)
        add_text(s, 1.7, y + 0.5, 8.6, 0.4, sub, size=13, color=GRAY)
        add_text(s, 10.9, y + 0.25, 1.6, 0.5, tm, size=17, bold=True,
                 color=WOLFF, align=PP_ALIGN.RIGHT)
        y += 1.10
    notes(s, "2:15–2:45 — Quick roadmap; emphasize results get the most time and that "
             "controls (D, E) are part of the results, not an appendix.")

    # ----------------------------------------------------------4 model
    s = prs.slides.add_slide(blank)
    title_bar(s, "1 · Model and equilibrium observables", 4, N)
    y = 1.35
    for key, fw in (("H", 5.2), ("Tc", 5.2), ("c", 4.6)):
        add_pic(s, F[key], 0.5, y, w=fw)
        y += pic_h(F[key], fw) + 0.18
    add_bullets(s, 0.5, y + 0.15, 6.1, 2.4, [
        (0, "Square lattice, periodic boundaries, J = 1, h = 0"),
        (0, "Order parameter |m| — never signed m (tunnelling corrupts τ)"),
        (0, "c from the energy variance — the same estimator a lab uses"),
        (0, "Each algorithm validated against exact enumeration (pytest)"),
    ], size=15)
    p = os.path.join(FIG, "1_equilibrium_observables.png")
    add_pic(s, p, 6.85, 1.45, w=6.1)
    caption(s, 6.85, 1.5 + pic_h(p, 6.1), 6.1,
            "Measured by Metropolis, L = 32: ⟨e⟩(T), ⟨|m|⟩(T), c(T) — transition at the "
            "Onsager Tc (gray dashed).")
    notes(s, "2:45–5:00 — Establish equilibrium FIRST: Hamiltonian, exact Tc = 2.269, "
             "observables e, |m|, c. Stress: we verify each sampler reproduces exact "
             "results before trusting any dynamics (tests: ±0.009 / ±0.005 per spin). "
             "Point at the three panels: sigmoid e, order-parameter |m|, c-peak at Tc.")

    # ----------------------------------------------------------5 materials
    s = prs.slides.add_slide(blank)
    title_bar(s, "2 · Why2D? Real materials behind the model", 5, N)
    add_text(s, 0.5, 1.25, 6.2, 0.4, "How labs produce2D materials", size=17,
             bold=True, color=DARK)
    add_bullets(s, 0.5, 1.7, 6.2, 2.6, [
        (0, "Top-down: Scotch-tape exfoliation (highest quality), "
            "liquid-phase exfoliation (inks), electrochemical intercalation"),
        (0, "Bottom-up: CVD on Cu/Ni (large-area films), MBE (sharp "
            "epitaxial films), epitaxy on SiC, wet-chemical synthesis"),
        (0, "Trade-off: quality ↔ scale ↔ transfer damage"),
    ], size=14.5)
    add_text(s, 0.5, 4.45, 6.2, 0.4, "Where our simulation meets the lab",
             size=17, bold=True, color=DARK)
    add_bullets(s, 0.5, 4.9, 6.2, 2.2, [
        (0, "Monolayer magnets CrI₃, Fe₃GeTe₂, MnBi₂Te₄: grown by MBE / "
            "exfoliation, Ising-like anisotropy (Mermin–Wagner)"),
        (0, "Labs measure M(T) and E or C(T) — the same curves as our Figure 1"),
        (0, "Test: fit m ∝ (1 − T/Tc)^β; β ≈ 1/8 ⇒ same2D Ising universality class"),
    ], size=14.5)
    add_box(s, 7.1, 1.35, 5.7, 2.0, fill=LIGHT, line=METRO)
    add_pic(s, F["beta"], 7.35, 1.6, w=5.2)
    add_text(s, 7.35, 2.55, 5.2, 0.7,
             "The quantitative bridge: one exponent fit on lab data confirms "
             "the universality class our model assumes.", size=13, color=GRAY,
             italic=True)
    add_box(s, 7.1, 3.6, 5.7, 3.3, fill=WHITE, line=WOLFF)
    add_text(s, 7.35, 3.75, 5.2, 0.4, "Honest caveats for the comparison",
             size=15, bold=True, color=WOLFF)
    add_bullets(s, 7.3, 4.2, 5.3, 2.6, [
        (0, "Real films are finite → rounded transition (our finite-L effect)"),
        (0, "Substrate, strain, defects shift Tc — compare shapes & exponents"),
        (0, "Energy in labs is derived: E(T) = E₀ + ∫C dT"),
        (0, "No lab data in this repo — plan stated, not yet executed"),
    ], size=13.5)
    notes(s, "5:00–8:00 — Motivation slide from our discussion: real2D materials exist "
             "and are made by exfoliation/CVD/MBE; monolayer magnets are the physical "
             "Ising systems. Explain the β = 1/8 proposal as the future validation with "
             "lab data, and be explicit: we have NOT mixed external data into the repo — "
             "this is a plan, keeping the integrity rule.")

    # ----------------------------------------------------------6 algorithms
    s = prs.slides.add_slide(blank)
    title_bar(s, "3 · Three update rules", 6, N)
    rows = [
        (METRO, "Metropolis", "one spin flip per attempt",
         [("dE", F["dE"])]),
        (WOLFF, "Wolff", "grow one cluster, flip it",
         [("p", F["wolffp"])]),
        (SW, "Swendsen–Wang", "all bonds → all clusters flipped",
         [(None, None)]),
    ]
    y = 1.3
    # Metropolis row
    add_box(s, 0.5, y, 12.3, 1.5, fill=LIGHT, line=None)
    add_text(s, 0.7, y + 0.1, 2.6, 0.4, "Metropolis", size=17, bold=True, color=METRO)
    add_text(s, 0.7, y + 0.5, 2.6, 0.9, "N attempts / sweep\n(1 sweep = 1 update)",
             size=12.5, color=GRAY)
    add_pic(s, F["dE"], 3.5, y + 0.35, w=8.9)
    y += 1.65
    add_box(s, 0.5, y, 12.3, 1.5, fill=LIGHT, line=None)
    add_text(s, 0.7, y + 0.1, 2.6, 0.4, "Wolff", size=17, bold=True, color=WOLFF)
    add_text(s, 0.7, y + 0.5, 2.6, 0.9, "one cluster update\n= ⟨K⟩ sweeps",
             size=12.5, color=GRAY)
    add_pic(s, F["wolffp"], 3.5, y + 0.4, w=4.6)
    add_text(s, 8.4, y + 0.35, 4.2, 0.9,
             "macroscopic cluster in ONE move —\nthe physical reason CSD disappears",
             size=13.5, color=BLACK, italic=True)
    y += 1.65
    add_box(s, 0.5, y, 12.3, 1.4, fill=LIGHT, line=None)
    add_text(s, 0.7, y + 0.1, 2.6, 0.4, "Swendsen–Wang", size=17, bold=True, color=SW)
    add_text(s, 0.7, y + 0.5, 2.6, 0.85, "multi-cluster\nparallel update",
             size=12.5, color=GRAY)
    add_text(s, 3.5, y + 0.3, 9.0, 0.9,
             "Form all satisfied bonds with prob. p = 1 − e^(−2βJ), then flip every "
             "cluster independently with prob. ½ — same p as Wolff.",
             size=14, color=BLACK)
    add_box(s, 0.5, 6.35, 12.3, 0.62, fill=RGBColor(0xFF, 0xF6, 0xE8), line=WOLFF)
    add_rich(s, 0.7, 6.42, 12.0, 0.5, [[
        ("Time convention: ", {"size": 14, "bold": True, "color": WOLFF}),
        ("cluster τ reported in sweep-equivalents   ", {"size": 14}),
        ("τ_sweep = τ_native · ⟨K⟩", {"size": 14, "font": "Cambria Math"}),
        ("   — native updates, sweeps and wall-clock stored separately in every CSV row.",
         {"size": 14}),
    ]])
    notes(s, "8:00–10:30 — Describe the three rules briefly; the KEY point is the "
             "convention box: we never compare a Wolff 'update' to a Metropolis 'sweep' "
             "without multiplying by ⟨K⟩ (mean cluster fraction). This is a fairness "
             "requirement — cite that captions state units. SW uses the same p as Wolff.")

    # ----------------------------------------------------------7 cluster fig
    s = prs.slides.add_slide(blank)
    title_bar(s, "3 · One Wolff update at Tc", 7, N)
    p = os.path.join(FIG, "8_wolff_cluster.png")
    add_pic(s, p, 1.4, 1.6, w=10.5)
    caption(s, 1.4, 1.65 + pic_h(p, 10.5), 10.5,
            "Before → cluster (77.3% of the lattice) → after: a single update flips "
            "most of the system.", size=13)
    add_box(s, 2.4, 6.0, 8.5, 1.0, fill=LIGHT, line=METRO)
    add_text(s, 2.6, 6.1, 8.1, 0.8,
             "Metropolis needs O(τ) ≈ O(200) sweeps near Tc to build the same "
             "rearrangement — one cluster move instead.",
             size=16, color=DARK, align=PP_ALIGN.CENTER)
    notes(s, "10:30–11:30 — Visual anchor for 'cluster algorithms bypass microscopic "
             "rearrangements' (quote Pilé–Deng–Shchur if asked). The77.3% cluster is "
             "measured, not illustrated: stored in results/wolff_cluster.npz.")

    # ----------------------------------------------------------8 estimators
    s = prs.slides.add_slide(blank)
    title_bar(s, "3 · Measuring correlation: ρ(k), τ_int, N_eff", 8, N)
    add_pic(s, F["rho"], 0.7, 1.4, w=5.6)
    add_pic(s, F["tau"], 0.7, 2.55, w=6.2)
    add_box(s, 7.2, 1.35, 5.6, 2.8, fill=LIGHT, line=METRO)
    add_text(s, 7.45, 1.5, 5.1, 0.4, "Effective samples & error bars",
             size=16, bold=True, color=DARK)
    add_pic(s, F["neff"], 7.6, 2.0, w=3.0)
    add_pic(s, F["se"], 7.5, 2.9, w=4.6)
    add_bullets(s, 0.5, 4.4, 12.3, 2.5, [
        (0, "τ from E and |m| only — signed m would mix tunnelling into τ"),
        (0, "Automatic Sokal window: stop at w ≥ c·τ (c = 5.5); production aims ≥ 1000·τ; "
            "violations are recorded per row (warnings, not hidden)"),
        (0, "N_eff = N/(2τ) everywhere — including the animation text (never N/τ)"),
        (0, "Same τ machinery for all three algorithms → fair comparison"),
    ], size=15.5)
    notes(s, "11:30–13:30 — Walk the estimator chain: ρ(k) → τ_int with automatic "
             "window → N_eff and SE. Emphasize the two integrity fixes: |m| not signed m, "
             "and the ≥1000τ rule with recorded warnings (quick mode violates it in a "
             "minority of rows — counted in the limitations slide).")

    # ----------------------------------------------------------9 ACF
    s = prs.slides.add_slide(blank)
    title_bar(s, "3 · Same equilibrium, different dynamics", 9, N)
    p = os.path.join(FIG, "4_acf_Tc.png")
    add_pic(s, p, 0.5, 1.45, w=7.3)
    add_text(s, 8.1, 1.5, 4.7, 0.5, "Energy ACF at Tc, L = 32", size=17,
             bold=True, color=DARK)
    add_bullets(s, 8.1, 2.05, 4.7, 4.5, [
        (0, "Metropolis: ρ(k) ≈ 0.23 still at lag 100"),
        (0, "Wolff & SW: ρ → 0 by lag ≈ 15"),
        (0, "All three sample the SAME distribution — only memory differs"),
        (0, "Lags in native updates; 1 Wolff update ≈ ⟨K⟩ sweeps (on plot)"),
        (0, "This picture IS critical slowing down"),
    ], size=15)
    notes(s, "13:30–14:30 — The most intuitive slide: one chain remembers, the others "
             "don't. Same temperature, same equilibrium, different correlation "
             "structure. Native-units caveat shown on the plot itself.")

    # ----------------------------------------------------------10 analysis A
    s = prs.slides.add_slide(blank)
    title_bar(s, "4 · A — τ(T) at L = 32: the peak at criticality", 10, N)
    p = os.path.join(FIG, "2b_tau_next_to_c.png")
    add_pic(s, p, 0.4, 1.35, w=7.5)
    caption(s, 0.4, 1.4 + pic_h(p, 7.5), 7.5,
            "τ_E and τ_|m| (log-y) next to c(T); peaks coincide within the "
            "0.031 grid spacing — as measured.")
    data = [
        ["T", "τ_E", "τ_|m|", "accept."],
        ["1.80", "2.32", "3.2", "—"],
        ["Tc = 2.269", "70.6 ± 4.9", "255 ± 8", "0.195"],
        ["3.20", "1.69", "4.0", "0.500"],
    ]
    add_table(s, data, 8.2, 1.5, 4.7, 1.7, col_w=[1.3, 1.1, 1.1, 1.0],
              font_size=12, bold_rows=(2,))
    add_bullets(s, 8.2, 3.5, 4.7, 3.3, [
        (0, "τ30–40× larger at Tc than off-critical"),
        (0, "Acceptance only halves — hint that raw acceptance is NOT the driver"),
        (0, "Tested properly in analysis E"),
        (0, "13 temperatures, 3 seeds each (independent)"),
    ], size=14.5)
    notes(s, "14:30–16:00 — Analysis A: dense scan near Tc. Read the table: τ jumps to "
             "70/255 at Tc while acceptance merely drops from0.5 to0.2. Flag the "
             "honesty point: peak coincidence is claimed only within grid resolution, "
             "and finite-size pseudocritical ≠ thermodynamic Tc.")

    # ----------------------------------------------------------11 analysis B
    s = prs.slides.add_slide(blank)
    title_bar(s, "4 · B — τ vs L at Tc: the exponent z", 11, N)
    p = os.path.join(FIG, "5_tau_vs_L_zfit.png")
    add_pic(s, p, 0.4, 1.35, w=7.4)
    data = [
        ["observable", "Metropolis", "Wolff", "SW"],
        ["E", "1.53 ± 0.03", "0.34 ± 0.01", "0.31 ± 0.01"],
        ["|m|", "2.24 ± 0.08", "0.22 ± 0.01", "0.23 ± 0.02"],
    ]
    add_table(s, data, 8.1, 1.5, 4.8, 1.15, col_w=[1.1, 1.3, 1.2, 1.2],
              font_size=12.5, bold_rows=(2,))
    add_rich(s, 8.1, 2.85, 4.8, 1.6, [
        [("Literature: ", {"size": 14, "bold": True}),
         ("z ≈ 2.17 (order parameter), clusters0.2–0.35 —", {"size": 14})],
        [("reference points, not fit targets.", {"size": 14, "italic": True})],
        [("|m| Metropolis agrees within ~1σ; cluster values inside ranges.",
          {"size": 14})],
    ], line_spacing=1.1)
    data2 = [
        ["L", "8", "12", "16", "24", "32"],
        ["τ_E Metro.", "6.98", "12.4", "17.8", "38.8", "56.0"],
        ["τ_E Wolff", "1.12", "1.24", "1.43", "1.57", "1.81"],
        ["τ_E SW", "2.58", "2.87", "3.26", "3.75", "3.84"],
        ["τ_|m| Metro.", "10.4", "21.1", "35.8", "121", "210"],
        ["τ_|m| Wolff", "1.02", "1.08", "1.19", "1.28", "1.38"],
        ["τ_|m| SW", "2.46", "2.68", "2.98", "3.28", "3.32"],
    ]
    add_table(s, data2, 0.4, 4.7, 12.5, 2.0,
              col_w=[1.6, 1, 1, 1, 1, 1], font_size=11.5, bold_rows=(5,))
    caption(s, 0.4, 6.75, 12.5,
            "τ at Tc per size (sweep-equivalents, mean of3 runs, bootstrap1000). "
            "Metropolis |m| grows20× over these sizes; Wolff1.35×.")
    notes(s, "16:00–18:30 — THE central result. Log-log fits with bootstrap errors: "
             "Metropolis |m| z = 2.24 ± 0.08 vs literature 2.17 (within 1σ), clusters "
             "z ≈ 0.22–0.34. Show the raw τ table:20× growth vs1.35×. Mention E-based "
             "z is lower (observable-dependent) — both reported. Five sizes quick mode; "
             "full mode adds L = 48, 64.")

    # ----------------------------------------------------------12 analysis C
    s = prs.slides.add_slide(blank)
    title_bar(s, "4 · C — What it costs in real time", 12, N)
    p = os.path.join(FIG, "6b_time_to_target_error.png")
    add_pic(s, p, 0.3, 1.35, w=7.6)
    data = [
        ["target (SE = 10⁻³, L = 32, Tc)", "Metro.", "Wolff", "SW"],
        ["⟨E⟩", "45.7 s", "2.21 s", "4.77 s"],
        ["⟨|m|⟩", "366 s", "5.56 s", "13.8 s"],
        ["⟨E⟩ at T = 3.5", "0.321 s", "0.674 s", "0.336 s"],
    ]
    add_table(s, data, 8.1, 1.5, 4.85, 1.7, col_w=[2.1, 0.9, 0.9, 0.9],
              font_size=12, bold_rows=(1, 2))
    add_rich(s, 8.1, 3.4, 4.85, 1.5, [
        [("Speedup at Tc: ", {"size": 15, "bold": True, "color": WOLFF})],
        [("20.7× (E)  ·  65.8× (|m|) vs Wolff", {"size": 16, "bold": True})],
        [("Time-to-target slope: Metro≈ L^3.6 (|m|) ≈ 2 + z",
          {"size": 13.5, "italic": True})],
    ], line_spacing=1.15)
    add_bullets(s, 0.4, 4.75, 12.5, 2.2, [
        (0, "JIT compile excluded (warm-up first); fresh-process compile =1.2 / 1.9 /2.3 s"),
        (0, "At T = 3.5 Metropolis is FASTEST for ⟨E⟩ — cluster overhead buys nothing "
            "away from criticality (honest control)"),
        (0, "ns/attempt at Tc: Metro≈ 35, Wolff≈ 62–71 (sweep-equivalent), SW ≈ 60"),
    ], size=15)
    notes(s, "18:30–20:30 — Translate τ into seconds: the headline table. Speedups "
             "20.7× and 65.8×. Then the control: at T = 3.5 the ranking reverses for "
             "energy — the slowdown is criticality-specific, not a generic property. "
             "Note timing methodology: compile excluded, sweep-equivalent charging.")

    # ----------------------------------------------------------13 analysis D
    s = prs.slides.add_slide(blank)
    title_bar(s, "4 · D — Memory: measured, not assumed", 13, N)
    p = os.path.join(FIG, "7_memory.png")
    add_pic(s, p, 0.4, 1.35, w=7.6)
    caption(s, 0.4, 1.4 + pic_h(p, 7.6), 7.6,
            "Fresh process per algorithm: JIT / steady / trajectory separated; "
            "storage-to-target in footnote.")
    data = [
        ["quantity", "Metro.", "Wolff", "SW"],
        ["peak RSS", "166 MB", "173 MB", "178 MB"],
        ["steady growth", "< 0.1 MB", "< 0.1 MB", "< 0.1 MB"],
        ["traj. arrays (20k)", "0.31 MB", "0.31 MB", "0.31 MB"],
        ["storage → SE=10⁻³", "18.0 MB", "1.1 MB", "1.1 MB"],
    ]
    add_table(s, data, 8.2, 1.5, 4.7, 2.1, col_w=[1.7, 1, 1, 1],
              font_size=11.5, bold_rows=(4,))
    add_box(s, 8.2, 3.9, 4.7, 2.6, fill=GREENF, line=SW)
    add_text(s, 8.4, 4.05, 4.3, 0.5, "Honest verdict", size=15, bold=True, color=SW)
    add_bullets(s, 8.35, 4.5, 4.4, 1.9, [
        (0, "No RAM claim beyond the numbers: peak RSS comparable"),
        (0, "Real difference: storage to fixed error ≈ 16× (the τ gap!)"),
        (0, "Compile times only from fresh processes"),
    ], size=13)
    notes(s, "20:30–21:45 — Analysis D answers 'does Metropolis use more RAM?' with "
             "MEASUREMENTS: no (166 vs 173 vs 178 MB, all interpreter+numba). The "
             "τ-gap appears as storage-to-target:18 MB vs1.1 MB. Mention we fixed a "
             "labeling bug here before shipping (JIT vs steady) — transparency.")

    # ----------------------------------------------------------14 analysis E
    s = prs.slides.add_slide(blank)
    title_bar(s, "4 · E — Low-temperature control: not acceptance", 14, N)
    p = os.path.join(FIG, "9_lowT_control.png")
    add_pic(s, p, 0.5, 1.5, w=7.4)
    caption(s, 0.5, 1.55 + pic_h(p, 7.4), 7.4,
            "τ_E(T) at L = 32 with the T = 1.7 control point and acceptance rates.")
    add_box(s, 8.3, 1.6, 4.6, 4.6, fill=GREENF, line=SW)
    add_text(s, 8.5, 1.75, 4.2, 0.5, "Verdict: SUPPORTED", size=18, bold=True,
             color=SW)
    add_rich(s, 8.5, 2.4, 4.2, 3.6, [
        [("acc(T = 1.7) = 0.029", {"size": 15})],
        [("6.6× LOWER than at Tc (0.192)", {"size": 14, "bold": True})],
        [("", {"size": 8})],
        [("τ_E(1.7) = 2.0 sweeps", {"size": 15})],
        [("τ_E(Tc) = 53.3 sweeps", {"size": 15, "bold": True})],
        [("", {"size": 8})],
        [("Critical slowing down is NOT driven by the raw acceptance rate — "
          "the system gets stuck in collective modes.",
          {"size": 14, "italic": True})],
    ], line_spacing=1.05)
    notes(s, "21:45–22:45 — The falsification test: if acceptance were the cause, the "
             "coldest point (lowest acceptance) would have the largest τ — it's the "
             "smallest. Verdict SUPPORTED with the actual numbers. This slide protects "
             "the talk against the obvious objection.")

    # ----------------------------------------------------------15 animation
    s = prs.slides.add_slide(blank)
    title_bar(s, "The animation: Tc vs T = 3.5 after150 sweeps", 15, N)
    add_pic(s, quench, 0.5, 1.45, w=8.3)
    add_text(s, 9.2, 1.5, 3.7, 0.5, "Same protocol, two temperatures",
             size=16, bold=True, color=DARK)
    add_pic(s, F["neff150"], 9.15, 2.15, w=3.9)
    add_bullets(s, 9.1, 3.2, 3.9, 3.5, [
        (0, "τ_|m| ≈ 142 sweeps at Tc vs ≈ 2.6 at T = 3.5"),
        (0, "acceptance 19% vs 55%"),
        (0, "The Tc chain has not produced ONE independent sample"),
        (0, "Live version: presentation_figures/03_metropolis_animation.html "
            "(browser, from notebook §12)"),
    ], size=14)
    notes(s, "22:45–23:45 — Run the numbers out loud: after150 sweeps the critical "
             "chain has N_eff = 0.53 — less than one independent sample — while the "
             "hot chain has29. Offer to open the HTML animation in a browser if the "
             "projector setup allows; the static quench shows the same story.")

    # ----------------------------------------------------------16 chain
    s = prs.slides.add_slide(blank)
    title_bar(s, "5 · Measurement chain inside the repo", 16, N)
    steps = [
        ("simulate()\nburn-in → production\n(one obs / sweep)", METRO),
        ("series\nE[t], |m|[t]", METRO),
        ("τ_int\nSokal window\n≥1000·τ rule", WOLFF),
        ("mean ± SE\nN_eff = N/2τ", WOLFF),
        ("results/*.csv\n→ figures/", SW),
    ]
    x = 0.45
    for i, (txt, col) in enumerate(steps):
        add_box(s, x, 1.6, 2.1, 1.7, fill=WHITE, line=col)
        add_text(s, x + 0.06, 1.75, 1.98, 1.4, txt, size=13, color=DARK,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        x += 2.1
        if i < len(steps) - 1:
            add_text(s, x, 2.1, 0.5, 0.7, "→", size=26, color=GRAY,
                     align=PP_ALIGN.CENTER, bold=True)
            x += 0.5
    add_text(s, 0.5, 3.7, 12.3, 0.45, "Validation — the 'empirical approval' of the "
             "instrument", size=17, bold=True, color=DARK)
    add_bullets(s, 0.5, 4.2, 6.1, 2.6, [
        (0, "Exact4×4 enumeration vs all3 samplers at T = 2.3: "
            "⟨E⟩ within ±0.009, ⟨|m|⟩ within ±0.005 per spin"),
        (0, "pytest:10/10 passed (incl. AR(1) τ check with known analytic τ)"),
        (0, "Equilibrium curves peak at the Onsager Tc"),
    ], size=14.5)
    add_bullets(s, 6.9, 4.2, 5.9, 2.6, [
        (0, "Measured quantities: e_mean, absm_mean, c_per_spin, τ, acceptance — "
            "per (T, rep, seed) with host/mode tags"),
        (0, "Future: overlay lab M(T), E(T) and fit β (plan only — no external "
            "data in repo)"),
        (0, "Notebook §12 = same protocol with the animation"),
    ], size=14.5)
    notes(s, "23:45–25:15 — Connect back to the earlier discussion: our project "
             "'measures' M and E exactly like a lab: equilibrate, sample, average, "
             "error-bar with τ. The instrument is validated against exact enumeration "
             "and the exact Tc. The β-fit against real material data is a stated plan, "
             "not yet done — keep that boundary clear.")

    # ----------------------------------------------------------17 limits
    s = prs.slides.add_slide(blank)
    title_bar(s, "5 · Limitations — read before quoting numbers", 17, N)
    add_bullets(s, 0.6, 1.4, 12.2, 5.4, [
        (0, "Quick mode is preliminary: L ≤ 32,5 sizes for z fits,3 reps — "
            "full mode (L to64, ≥1000·τ) is the final word", {"bold": False}),
        (0, "1000·τ warnings recorded per row: A13/36 (|m|), B5/45 "
            "(only Metropolis L = 24,32), C3/54, E3/6 — τ estimates near the cap "
            "are noisy: same condition gave τ|m| =255 (A),210 (B), ≈142 (notebook)"),
        (0, "Peak coincidence T_peak(c) = T_peak(τ) only within0.031 grid spacing; "
            "finite-L pseudocritical ≠ thermodynamic Tc"),
        (0, "z(E) < z(|m|) for Metropolis — observable-dependent; literature2.17 "
            "refers to the order parameter"),
        (0, "Units: cluster τ in sweep-equivalents (×⟨K⟩); ACF figure in native "
            "updates; wall-clock separate — stated in every caption"),
        (0, "All shipped numbers = sandbox (e2b.local) quick mode, stamped per row "
            "and per figure — never mixed with local runs in one plot"),
    ], size=15.5, spacing=1.2)
    notes(s, "25:15–26:15 — Integrity slide: say out loud that quick numbers are "
             "preliminary, list the warning counts, and that no fit was tuned toward "
             "literature values. If challenged on scatter, quote the255/210/142 "
             "honest run-to-run spread.")

    # ----------------------------------------------------------18 reproduce
    s = prs.slides.add_slide(blank)
    title_bar(s, "5 · Reproduce everything", 18, N)
    add_box(s, 0.5, 1.4, 7.4, 4.9, fill=RGBColor(0x1E, 0x1E, 0x2E), line=None)
    cmd = (
        "python3 -m venv .venv\n"
        ".venv/bin/pip install -r requirements.txt\n"
        ".venv/bin/python -m pytest            #10 tests\n"
        ".venv/bin/python scripts/run_benchmarks.py --quick   # ~5 min\n"
        ".venv/bin/python scripts/run_benchmarks.py --full    # final\n"
        ".venv/bin/python scripts/run_benchmarks.py \\\n"
        "    --only figures,presentation\n"
        ".venv/bin/jupyter nbconvert --execute --inplace \\\n"
        "    MCMC_Ising_Algorithmic_Overlaps.ipynb\n"
        ".venv/bin/python scripts/build_pptx.py  # this deck"
    )
    add_text(s, 0.75, 1.6, 7.0, 4.5, cmd, size=13.5,
             color=RGBColor(0xE6, 0xE6, 0xE6), font="Consolas")
    add_text(s, 8.3, 1.45, 4.6, 0.45, "Repository map", size=17, bold=True,
             color=DARK)
    add_bullets(s, 8.3, 1.95, 4.6, 4.6, [
        (0, "ising/ — samplers, τ, N_eff, metadata"),
        (0, "tests/ — exact enumeration, AR(1), N_eff"),
        (0, "scripts/run_benchmarks.py — analyses A–E, resume, seeds"),
        (0, "results/ — CSV/JSON + per-row host/mode tags"),
        (0, "figures/ + presentation_figures/ (8 talk figures)"),
        (0, "notebook — narrative + §12 animation"),
        (0, "handout.typ → PDF companion"),
    ], size=14)
    notes(s, "26:15–26:45 — One slide, one breath: everything is scripted and "
             "resumable (--quick / --full / --only / --fresh / --seed). Tests first. "
             "No hidden manual steps.")

    # ----------------------------------------------------------19 take-home
    s = prs.slides.add_slide(blank)
    title_bar(s, "Take-home", 19, N)
    add_box(s, 0.6, 1.35, 12.13, 1.7, fill=LIGHT, line=METRO)
    add_rich(s, 0.9, 1.5, 11.6, 1.4, [
        [("Metropolis stays correct at T", {"size": 20}),
         ("c", {"size": 14}),
         (" but slows as τ ∝ L", {"size": 20}), ("2.24", {"size": 14}),
         ("  →  ", {"size": 20}),
         ("≈ L", {"size": 20}), ("4.2", {"size": 14}),
         (" cost per independent |m| sample.", {"size": 20})],
        [("Cluster algorithms keep the same equilibrium and change the exponent: "
          "z ≈ 0.22.", {"size": 20})],
    ], line_spacing=1.2)
    cards = [
        ("Controls passed", "E: low acceptance ≠ high τ\nC: T = 3.5 reverses the ranking\n"
         "D: no hidden RAM cost", SW),
        ("Validation", "exact enumeration ±0.009\npytest10/10\nTc = Onsager value", METRO),
        ("Honest scope", "quick-mode numbers (sandbox)\nfull mode for final z\n"
         "β-fit to lab data = plan", WOLFF),
    ]
    for i, (head, body, col) in enumerate(cards):
        x = 0.6 + i * 4.18
        add_box(s, x, 3.4, 3.95, 3.1, fill=WHITE, line=col)
        add_text(s, x + 0.2, 3.6, 3.55, 0.5, head, size=17, bold=True, color=col,
                 align=PP_ALIGN.CENTER)
        add_text(s, x + 0.2, 4.25, 3.55, 2.0, body, size=14.5, color=BLACK,
                 align=PP_ALIGN.CENTER)
    notes(s, "26:45–28:00 — Restate the message with the exponent; then the three "
             "honesty cards: controls passed, instrument validated, scope is quick-mode. "
             "This is the slide people should photograph.")

    # ----------------------------------------------------------20 QA
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0,
                            prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK
    bg.line.fill.background()
    bg.shadow.inherit = False
    add_text(s, 0.8, 1.5, 11.7, 1.0, "Thank you — questions?", size=40,
             color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 2.9, 11.7, 0.5,
             "Key references", size=16, color=RGBColor(0xBF, 0xD3, 0xE6),
             align=PP_ALIGN.CENTER, bold=True)
    refs = (
        "Onsager (1944) exact2D Ising  ·  Metropolis et al. (1953)  ·  "
        "Swendsen–Wang (1987)  ·  Wolff (1989)  ·  Sokal windowing (1989)\n"
        "Janke, Phys. Rep. 384 (2003)  ·  z = 2.1665(12): arXiv:1404.0209  ·  "
        "Pilé, Deng & Shchur, PRB 114, 014101 (2026), arXiv:2604.10254"
    )
    add_text(s, 0.8, 3.4, 11.7, 1.0, refs, size=13,
             color=RGBColor(0x9A, 0xB4, 0xCC), align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 5.0, 11.7, 0.9,
             "Repo: github.com/AmirhoseynpowAsghari/computation_physics_2026\n"
             "Handout: Critical_Slowing_Down_Handout.pdf  ·  Animation: "
             "presentation_figures/03_metropolis_animation.html",
             size=13, color=WHITE, align=PP_ALIGN.CENTER)
    notes(s, "28:00–30:00 — Q&A buffer. If asked about literature: exponents were "
             "reference points, never fit targets. If asked about experiments: the "
             "β = 1/8 overlay with lab M(T)/E(T) is the concrete next step. "
             "Backup material: handout PDF, RESULTS.md limitations.")

    out = os.path.join(ROOT, "Critical_Slowing_Down_Talk_30min.pptx")
    prs.core_properties.title = "Critical Slowing Down of Metropolis MC in the 2D Ising Model"
    prs.core_properties.author = "computation_physics_2026"
    prs.save(out)
    print(f"saved {out} ({os.path.getsize(out)/1e6:.2f} MB, {len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
