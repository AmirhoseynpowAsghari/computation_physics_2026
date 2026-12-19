# PLAN — Critical slowing down of Metropolis (2D Ising)

Status: written **before** any code changes, per task. Adapted to what actually exists in the repo.

## 0. Repository inventory (as explored)

| File | Contents |
|---|---|
| `MCMC_Ising_Algorithmic_Overlaps.ipynb` | **Only code artifact.** 30 cells / 14 sections, companion to Pilé–Deng–Shchur PRB 114, 014101 (2026) |
| `.gitignore` | `.venv/`, `metropolis_slowdown_Tc.html` |
| *(untracked local)* | `.venv/` (numpy 2.4.6, matplotlib 3.11.2, numba 0.68.1), `metropolis_slowdown_Tc.html` |

Functions found in the notebook (all `@njit` unless noted):

- cell 1: `TC = 2/ln(1+√2)`, `SEED = 2026`, `NAMES`
- cell 3: `neighbors(L)`, `energy(s, nn)` (+ inline asserts)
- cell 5: `metropolis(s, nn, T)` → acceptance rate (1 sweep = N attempts)
- cell 7: `wolff(s, nn, T)` → boolean cluster mask
- cell 9: `root`, `swendsen_wang(s, nn, T)`, `seed_rng`
- cell 13: `simulate(L, nn, T, method, thermal, samples, lag, seed)` → `(E, M, U, A, K)`
- cell 15: exact 4×4 enumeration check (T = 2.3)
- cell 24: `acf(x, max_lag)` (plain Python)
- cell 26: `trajectory`, `magnet_series`, `tau_int(rho)` (Sokal windowing, §12 animation)
- No `README.md`, no `ising/`, no `scripts/`, no `tests/`, no `results/`, no `figures/` — all to be created.

**Adaptation note (branch):** the task asks for a new branch `critical-slowing-down`. This
session is bound to the branch `arena/e6cd76ef-computation-physics-2026` (renaming/creating
other branches is not possible here), so all work is committed to that branch and the final
PR is opened from it to `main`. No history is rewritten; PR #1 (§12 animation) is already
merged into `main`.

## 1. Required fixes → where they land

| # | Fix | Locations |
|---|---|---|
| F1 | `N_eff = N_samples / (2 τ_int)` everywhere (no `N/τ`) | notebook §12 print + animation counters + §12 markdown; `ising/sampling.py::n_eff()`; all benchmark outputs |
| F2 | Same **spin overlap** for all 3 methods in `simulate`; cluster overlap kept as separate Wolff-only output `UC` | notebook cell 13 (+ cells 15/17 unpacking, §6/§10 markdown); `ising/sampling.py::simulate()` |
| F3 | τ from **E and \|m\|**, never signed m | notebook §12 `magnet_series` (trace may stay signed, τ must not); all benchmarks |
| F4 | Wolff times in **sweep-equivalents = τ_native × ⟨K⟩**; state in captions | benchmarks B/C + figure captions; helper `sweep_equivalents()` |
| F5 | Automatic τ windowing kept (stop when `w ≥ c·τ`, c = 5); **warn** when run length < ~1000·τ | `ising/sampling.py::tau_int()` + `measure_tau()`; warnings recorded in results/RESULTS.md |

## 2. New analyses (each: figure + saved data in `results/`)

- **A** τ(T) for Metropolis, L = 32, dense grid around Tc → log-y τ_E, τ_|m| with Tc marked;
  two-panel next to c(T). Also record e, |m|, c for the equilibrium figure. Report measured
  T_peak(c) and T_peak(τ) separately (no assumption they coincide; distinguish Tc(thermo) from T_peak(L)).
- **B** τ(Tc) vs L ∈ {8,12,16,24,32} (+48,64 in full mode) for all 3 algorithms
  (Wolff in sweep-equivalents), log-log, bootstrap fit τ ~ L^z with error bars.
  Literature values (2.17 / 0.2–0.35 / ≈0.25) treated as **reference, not targets**.
- **C** CPU benchmark at Tc and T = 3.5: wall/CPU time per update (JIT excluded, compile
  time reported separately), ns per spin attempt, time per effective sample
  (= time per sweep-equivalent × 2τ), time-to-target-error (SE = 1e-3 for ⟨E⟩/N via
  `σ = sqrt(2τ·Var/N)`). ≥ 3 reps. Hardware/software metadata recorded with every run;
  sandbox results labeled, never mixed unlabeled with local ones.
- **D** Memory: peak RSS + tracemalloc in a **fresh subprocess per algorithm**; separate
  JIT / steady-state working memory / trajectory storage (analytic + measured).
  No RAM claims unless measured — expected result is “working memory ~equal, O(N)”.
- **E** Low-T control at T = 1.7 vs Tc (L = 32): test — do not assume — whether
  acceptance(1.7) < acceptance(Tc) while τ_E(1.7) < τ_E(Tc).

## 3. Engineering

- `ising/` module (`core.py`, `sampling.py`, `analysis.py`, `metadata.py`) extracted from
  the notebook (notebook stays self-contained and working).
- `scripts/run_benchmarks.py`: `--quick` (< 5 min, small L, short runs) / `--full`,
  `--only A,B,…`, `--seed`, per-rep CSV append + `state.json` checkpoint/resume, elapsed
  budget guard (skip + record remaining conditions if time runs out).
- Reproducibility: every run gets an explicit derived seed (independent seeds per rep);
  single-threaded (OMP/MKL/NUMBA threads = 1 recorded in metadata).
- Outputs: `results/*.csv|json`, `figures/*.png|pdf` (dpi ≥ 200, large fonts, projector
  readable). Colors: Metropolis `#1f77b4`, Wolff `#ff7f0e`, SW `#2ca02c`, Tc gray dashed.
- Tests (`pytest`): 4×4 exact enumeration vs each algorithm at T = 2.3 (within statistical
  error, z-score bound); `n_eff` formula; `tau_int` on synthetic AR(1) with
  τ = (1+φ)/(2(1−φ)).

## 4. Execution order

1. ✅ explore + this PLAN (commit first)
2. `ising/` module with F1–F5 applied → `pytest` green
3. Notebook fixes F1–F3 (simulate overlap + UC, §12 |m|/N_eff text, re-render animation,
   markdown numbers updated only from actual output) → full notebook re-execution check
4. `scripts/run_benchmarks.py` → run `--quick` in sandbox (budget-guarded, ~3–5 min)
5. figures 1–8 → `presentation_figures/` (animation HTML for slot 3)
6. `README.md`, `RESULTS.md` — **every number copied from saved result files only**
7. commit → push → PR with summary (fixes, key numbers, local `--full` commands)

## 5. Scientific integrity rules adopted (from task)

Hypotheses, not conclusions; no tuning of parameters/ranges to match literature; validate
existing code before believing reported bugs; pilot runs set equilibration/production
lengths; ≥ 3 independent reps per condition where feasible; quick-mode results labeled
preliminary; native updates vs sweep-equivalents vs CPU time always distinguished;
failures and inconclusive results reported as measured; full mode command documented if
the sandbox cannot run it.
