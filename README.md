# Critical slowing down in the 2D Ising model — and how cluster algorithms fix it

This project demonstrates **critical slowing down**: near the 2D Ising critical
temperature, Metropolis single-spin-flip Monte Carlo still produces *correct*
equilibrium samples, but consecutive configurations stay strongly correlated.
The integrated autocorrelation time τ peaks at the transition and grows with
system size as **τ ~ L^z with z ≈ 2.17**, so the cost of obtaining one
*independent* sample explodes — while the **Wolff** single-cluster and
**Swendsen–Wang** cluster algorithms largely remove this effect (z ≈ 0.2–0.35).

Everything in this repository serves that one message: Metropolis remains valid
near Tc but becomes increasingly expensive per independent sample; cluster
methods change the scaling, not just the constant.

## Repository layout

| Path | What it is |
|---|---|
| `ising/` | Reusable, numba-accelerated module: `core.py` (exact 4×4 enumeration + 2D lattice), `sampling.py` (Metropolis / Wolff / Swendsen–Wang, overlap measures, sweep-equivalent τ), `analysis.py` (τ_int, N_eff, ACF, fits, bootstrap, error targets), `metadata.py` (hardware/software stamps) |
| `tests/test_ising.py` | 10 pytest tests: exact 4×4 enumeration vs all three samplers, N_eff formula, τ_int on synthetic AR(1), overlap limits |
| `scripts/run_benchmarks.py` | Analyses A–E with `--quick` / `--full` / `--only`, checkpoints & resume (`results/state.json`), independent per-run seeds |
| `MCMC_Ising_Algorithmic_Overlaps.ipynb` | 30-minute-talk narrative notebook with animation (§12) |
| `results/` | CSV/JSON data + `metadata.json` (sandbox vs local hosts are tagged per row, never mixed) |
| `figures/` | All analysis figures (PNG + PDF, ≥200 dpi, projector-sized fonts) |
| `presentation_figures/` | The 8 talk figures in presentation order (plus extras) |
| `PLAN.md` | Task breakdown and integrity rules this work follows |

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                       # tests: 10 passed
.venv/bin/python scripts/run_benchmarks.py --quick   # sandbox-scale run (~5 min)
.venv/bin/python scripts/run_benchmarks.py --full    # full run, local machine
```

* `--quick` = sizes L ≤ 32, production ≤ 60k sweeps — **preliminary** numbers,
  produced in the sandbox and labelled as such.
* `--full` = all sizes up to L = 64, production up to 1000×τ (10^6 sweep cap),
  ≥ 3 independent repetitions per condition — use this for final numbers.
* `--only A,B,C,D,E,figures,presentation` runs a subset; results resume from
  `results/state.json`; `--fresh` starts over; `--seed N` sets the base seed
  (every run derives an independent stream from it).
* The notebook: `.venv/bin/jupyter nbconvert --execute --inplace MCMC_Ising_Algorithmic_Overlaps.ipynb`.

## Key results (quick mode, sandbox `e2b.local`, 2026-12-19)

### τ at Tc, per size (sweep-equivalents, mean of 3 reps; `results/B_tau_vs_L.csv`)

| L | τ_E Metropolis | τ_E Wolff | τ_E SW | τ_\|m\| Metropolis | τ_\|m\| Wolff | τ_\|m\| SW | ⟨K⟩ Wolff |
|---|---|---|---|---|---|---|---|
| 8  | 6.98  | 1.12 | 2.58 | 10.39 | 1.02 | 2.46 | 0.646 |
| 12 | 12.41 | 1.24 | 2.87 | 21.08 | 1.08 | 2.68 | 0.585 |
| 16 | 17.80 | 1.43 | 3.26 | 35.77 | 1.19 | 2.98 | 0.545 |
| 24 | 38.84 | 1.57 | 3.75 | 121.37 | 1.28 | 3.28 | 0.492 |
| 32 | 55.97 | 1.81 | 3.84 | 209.88 | 1.38 | 3.32 | 0.457 |

### Fitted exponents τ ~ L^z at Tc (`results/B_zfits.json`, 1000 bootstrap resamples)

| Observable | Metropolis | Wolff | Swendsen–Wang | Literature reference |
|---|---|---|---|---|
| E       | 1.53 ± 0.03 | 0.34 ± 0.01 | 0.31 ± 0.01 | Metropolis z ≈ 2.17 (order-parameter observable); clusters z ≈ 0.2–0.35 |
| \|m\|   | **2.24 ± 0.08** | **0.22 ± 0.01** | **0.23 ± 0.02** | Metropolis 2.17 ± 0.02; Wolff ≈ 0.25 in sweep units; SW 0.2–0.35 |

The order-parameter (`|m|`) exponent for Metropolis agrees with the literature
value within ~1σ; E is systematically lower (short-range observable, see
`RESULTS.md` limitations). Cluster exponents sit inside the literature ranges.

### Time per independent sample at Tc, SE = 10⁻³ (L = 32, mean of 3 reps; `results/C_benchmarks.csv`)

| Target | Metropolis | Wolff | Swendsen–Wang | Metropolis/Wolff |
|---|---|---|---|---|
| ⟨E⟩        | 45.7 s  | 2.21 s | 4.77 s  | **20.7×** |
| ⟨\|m\|⟩    | 366 s   | 5.56 s | 13.8 s  | **65.8×** |

Time-to-target scaling at Tc: Metropolis **L^1.8** (E) and **L^3.6** (|m|)
versus L^0.5–1.9 for the cluster methods (3 sizes, quick mode). Off-critical
control at T = 3.5: Metropolis is the *fastest* for ⟨E⟩ (0.32 s vs 0.67 s
Wolff) — the slowdown is specific to criticality.

### Memory (`results/D_memory.csv`, `D_storage.json`, fresh process per algorithm)

| | Metropolis | Wolff | Swendsen–Wang |
|---|---|---|---|
| Peak RSS (fresh process) | 166 MB | 173 MB | 178 MB |
| JIT + runtime growth | 74.8 MB | 82.5 MB | 87.6 MB |
| Trajectory arrays (20k samples) | 0.31 MB | 0.31 MB | 0.31 MB |
| Storage to reach SE = 10⁻³ at Tc | **18.0 MB** | 1.1 MB | 1.1 MB |

Peak RSS is comparable across algorithms (interpreter + numba runtime dominate;
no method is claimed to use more RAM than measured). The real difference is
*storage*: Metropolis needs ~16× more kept samples to reach the same error.

### Low-temperature control (E)

At T = 1.7 the Metropolis acceptance is 0.029 — six times *lower* than at Tc
(0.192) — yet τ_E(1.7) = 2.02 ≪ τ_E(Tc) = 53.3. Critical slowing down is not
driven by the raw acceptance rate (`results/E_verdict.json`: SUPPORTED).

## Talk figures

`presentation_figures/` holds the 8 figures in presentation order (equilibrium
observables → τ(T) next to c(T) → Tc-vs-3.5 animation → energy ACF → τ vs L
with z fits → time per independent sample → memory comparison → Wolff cluster
before/after). See `RESULTS.md` for the figure-by-figure interpretation and all
limitations.
