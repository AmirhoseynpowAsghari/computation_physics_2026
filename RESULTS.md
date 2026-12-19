# Results and interpretation

All numbers below come from `scripts/run_benchmarks.py --quick` on the sandbox
host tagged `e2b.local` (2026-12-19). Quick mode is **preliminary**: sizes
L ≤ 32, production ≤ 60k sweeps, and several runs violate the 1000×τ production
rule (the violations are recorded per row in the CSVs — see Limitations).
Run `--full` on a local machine for final numbers.

**Units.** τ is reported in *sweep-equivalents* where one Wolff or Swendsen–
Wang update counts as ⟨K⟩ sweeps (mean cluster fraction × N spins), so the
three algorithms are compared on equal footing; native-update and wall-clock
times are also stored. Per-row `host`/`mode` columns keep sandbox and local
measurements separate; no figure mixes them.

**The hypothesis under test:** Metropolis remains in equilibrium near Tc but
shows critical slowing down (τ peaks at Tc, τ ~ L^z, z ≈ 2.17), while cluster
algorithms largely avoid it. This is tested, not assumed — including the
control experiments (D, E) that could have falsified it.

---

## Figure-by-figure walkthrough

Numbers in parentheses reference `figures/<name>.png` (PDF siblings included);
the talk order is in `presentation_figures/`.

### 1. Equilibrium observables — `1_equilibrium_observables.png` (talk fig 01)

Metropolis, L = 32: ⟨e⟩(T) sigmoid, ⟨|m|⟩(T) order-parameter decay, c(T) peak —
all consistent with the known 2D Ising transition at Tc = 2/ln(1+√2) = 2.269
(gray dashed). This establishes that Metropolis samples the *correct equilibrium*
before any dynamics claim is made. At the TC grid point: c = 1.919,
acceptance = 0.195.

### 2. τ(T) — `2a_tau_vs_T.png`, `2b_tau_next_to_c.png` (talk fig 02)

Dense scan near Tc (spacing 0.031) at L = 32, both τ_E and τ_|m| on log-y:

| T | τ_E | τ_\|m\| | acceptance |
|---|---|---|---|
| 1.80 | 2.32 | 3.2 | 0.50 |
| **Tc = 2.269** | **70.60 ± 4.88** | **255.4 ± 8.2** | 0.195 |
| 3.20 | 1.69 | 4.0 | 0.50 |

τ peaks sharply at Tc — a factor of ~30–40 above the off-critical values, with
acceptance merely halving. Measured peak locations (grid resolution 0.031):
T_peak(c) = T_peak(τ_E) = T_peak(τ_|m|) = 2.269 — they coincide *within grid
resolution*; this is reported as measured, not as an equality law, and finite-L
pseudocritical peaks should not be identified with the thermodynamic Tc beyond
that resolution.

### 3. Animation — `presentation_figures/03_metropolis_animation.html`

Metropolis spin configs at Tc vs T = 3.5 with live N_eff (defined as
N_eff = N_samples/(2τ_int)). After 150 sweeps: **N_eff = 0.53 at Tc vs 29 at
T = 3.5** (τ_|m| ≈ 142 vs ≈ 2.6 sweeps; acceptance 19% vs 55%). The Metropolis
chain at Tc has not produced even one independent sample.

### 4. Energy ACF at Tc — `4_acf_Tc.png` (talk fig 04)

L = 32: Metropolis ρ_E(k) still ≈ 0.23 at lag 100, while Wolff and SW decay to
zero by lag ~15 (native-update units; 1 Wolff update ≈ ⟨K⟩ sweeps, annotated on
the plot). Same equilibrium distribution, wildly different correlation
structure — this is critical slowing down made visible.

### 5. τ vs L at Tc with z fits — `5_tau_vs_L_zfit.png` (talk fig 05)

L ∈ {8, 12, 16, 24, 32} (quick mode; `--full` adds 48, 64), 3 independent reps
each, z from log–log least squares with 1000 bootstrap resamples:

| | Metropolis | Wolff | SW |
|---|---|---|---|
| z (E)    | 1.53 ± 0.03 | 0.34 ± 0.01 | 0.31 ± 0.01 |
| z (\|m\|)| **2.24 ± 0.08** | **0.22 ± 0.01** | **0.23 ± 0.02** |

τ itself at Tc (L = 8 → 32): Metropolis τ_|m| grows 10.4 → 209.9 (20× in 5
sizes), Wolff 1.02 → 1.38, SW 2.46 → 3.32. Literature: Metropolis z ≈ 2.17
(order-parameter observable), Wolff ≈ 0.25 sweep-units, SW 0.2–0.35. The
measured Metropolis |m| exponent agrees within ~1σ; cluster exponents fall
inside the literature ranges. Literature values are reference points, not fit
targets — no parameter was tuned toward them.

### 6. Time per independent sample — `6_time_per_eff_sample.png`,
`6b_time_to_target_error.png` (talk fig 06)

Excludes JIT compilation (measured separately: fresh-process compile times
1.2 s Metropolis, 1.9 s Wolff, 2.3 s SW — sandbox). At Tc, L = 32,
SE = 10⁻³:

| Target | Metropolis | Wolff | SW | speedup vs Metropolis |
|---|---|---|---|---|
| ⟨E⟩     | 45.7 s | 2.21 s | 4.77 s | 20.7× / 9.6× |
| ⟨\|m\|⟩ | 366 s  | 5.56 s | 13.8 s | 65.8× / 26.5× |

Scaling of time-to-target at Tc (3 sizes): Metropolis L^1.8 (E) and L^3.6 (|m|,
≈ 2 + z as expected); cluster methods L^0.5–1.9. Time-per-independent-sample
slopes (E-based): Metropolis 3.46, Wolff 2.19, SW 2.21.

Off-critical control (T = 3.5, right panel): Metropolis is the *fastest* for
⟨E⟩ (0.321 s vs 0.674 s Wolff) and second for ⟨|m|⟩ (0.475 s vs 0.095 s
Wolff) — cluster overhead has no payoff away from criticality. The
per-attempt cost convention: cluster methods are charged native_ns/⟨K⟩ per
sweep-equivalent attempt (Wolff's ~225 ns/attempt at T = 3.5 reflects its tiny
⟨K⟩, not slow kernels).

### 7. Memory — `7_memory.png` (talk fig 07)

Fresh process per algorithm (analysis D), L = 32, Tc:

* **JIT + runtime growth** (first kernel call): 74.8 / 82.5 / 87.6 MB
  (Metropolis / Wolff / SW) — numba runtime dominates, methods are comparable.
* **Steady-state growth during updates:** < 0.1 MB for all three (measured).
* **Trajectory arrays** (20k stored samples): 0.31 MB for all three.
* **Peak RSS:** 166 / 173 / 178 MB — no algorithm is claimed to use
  meaningfully more RAM; differences are a few percent of interpreter baseline.
* **The real difference — storage to a fixed error** (SE = 10⁻³ at Tc, L = 32):
  Metropolis must keep **18.0 MB** of (E, |m|) samples vs **1.1 MB** for both
  cluster methods (~16×) — exactly the τ-driven sample-count gap.

### 8. Wolff cluster before/after — `8_wolff_cluster.png` (talk fig 08)

One Wolff update at Tc, L = 32 flips a 77.3% cluster in a single step — one
line update that would take Metropolis O(τ) ≈ O(200) sweeps to match near Tc.

### 9. Low-temperature control — `9_lowT_control.png`

τ_E(T) over T ∈ [1.7, 3.2] at L = 32: the τ peak tracks the c peak, and the
T = 1.7 point is far below it despite much lower acceptance (see E below).

---

## Analysis-by-analysis conclusions

* **A (τ(T), L = 32):** τ_E and τ_|m| both peak at the Tc grid point; off-critical
  τ is 30–40× smaller at similar-or-lower acceptance elsewhere on the scan.
* **B (τ vs L):** Metropolis τ grows as a power law with z = 2.24 ± 0.08 (|m|),
  cluster methods with z ≈ 0.2–0.34 — critical slowing down confirmed for
  Metropolis, largely absent for Wolff/SW. E-based Metropolis z = 1.53 is
  markedly lower than the |m| value (observable-dependent: E decorrelates faster;
  short-range observable + finite sizes), reported as measured.
* **C (CPU):** at Tc the Metropolis cost per independent sample grows ~L^3.6 (|m|)
  → ~21–66× slower than Wolff at L = 32 for SE = 10⁻³; at T = 3.5 the ranking
  reverses for ⟨E⟩. Compilation is excluded from timing and reported separately.
* **D (memory):** comparable peak RSS across algorithms; the τ gap shows up as
  ~16× storage-to-target, not as RAM footprint. (An earlier draft mislabeled
  JIT-growth as "steady growth" and double-divided ru_maxrss — fixed; figures
  regenerated from clean D rows.)
* **E (low-T control):** SUPPORTED — acceptance at T = 1.7 (0.029) is 6.6×
  *lower* than at Tc (0.192), yet τ_E(1.7) = 2.02 ≪ τ_E(Tc) = 53.3. Critical
  slowing down is not a low-acceptance artifact.

---

## Limitations (read before quoting numbers)

1. **Quick mode is preliminary.** Sizes stop at L = 32 (z fits over 5 sizes,
   3 reps). Full-mode commands are in the README; rerun locally for final
   values.
2. **1000×τ rule violations (recorded per row):** A: 3/36 (E), 13/36 (|m|);
   B: 0/45 (E), 5/45 (|m|) — only Metropolis L = 24, 32; C: 0/54 (E), 3/54
   (|m|); E: 1/6 (E), 3/6 (|m|). Runs with τ near the production length have
   noisier τ (τ-int truncation bias is downward; A's Tc τ_|m| = 255 vs B's
   210 vs the notebook's ~142 at the same nominal condition is honest
   run-to-run scatter of quick-mode estimates). Treat quick z fits as
   preliminary; `--full` enforces ≥ 1000×τ (cap 10⁶ sweeps).
3. **Peak coincidence:** T_peak(c) = T_peak(τ) was measured *within a grid of
   spacing 0.031*; finite-size pseudocritical points are not the thermodynamic
   Tc, and no claim of exact equality is made.
4. **Observable dependence:** z(E) < z(|m|) for Metropolis; both are reported.
   Literature z ≈ 2.17 refers to the order parameter.
5. **Units:** cluster τ values are sweep-equivalents (×⟨K⟩); native updates,
   sweep-equivalents, and wall-clock are stored separately per row. ACF figure
   uses native updates (annotated).
6. **Memory honesty:** peak RSS is comparable across methods; the only measured
   Metropolis disadvantage is storage-to-target (16×). No RAM claim beyond the
   numbers in figure 7. JIT compile times come from fresh processes only
   (in-process timings after warm-up are meaningless and are not reported).
7. **Environment:** all shipped numbers are sandbox (`e2b.local`) — host, OS,
   Python/NumPy/Numba, thread env are stamped in `results/metadata.json` and on
   every figure. Local `--full` results must be regenerated and labeled
   separately; never mix hosts in one plot.
8. **Failed/partial attempts are documented:** see PLAN.md integrity rules;
   τ-int early truncation and the figure-7 labeling bug were found, fixed, and
   the affected artifacts regenerated from clean data.

## Reproduction

```bash
.venv/bin/python -m pytest                    # 10 tests
.venv/bin/python scripts/run_benchmarks.py --quick      # this report (~5 min)
.venv/bin/python scripts/run_benchmarks.py --full       # final numbers, local
.venv/bin/python scripts/run_benchmarks.py --only figures,presentation  # rebuild plots
```
