# Plan: Critical slowing down of Metropolis vs cluster algorithms

## Repository inventory (before changes)

Branch `main` at `8bf2902` contains only:

- `MCMC_Ising_Algorithmic_Overlaps.ipynb` — 30 cells (notebook with saved outputs, including HTML animations)
- `.gitignore` (ignores `.venv/`, `metropolis_slowdown_Tc.html`)

The notebook defines (cell indices are 0-based):

| Cell | Content |
|---|---|
| 1 | Imports (`numpy`, `matplotlib`, `numba.njit`, IPython `HTML`, `FuncAnimation`, `perf_counter`), `TC = 2/ln(1+sqrt(2))`, `SEED = 2026`, `NAMES = ['Metropolis', 'Wolff', 'Swendsen–Wang']` |
| 3 | `neighbors(L)` (periodic 4-neighbour table), `energy(s, nn)` (energy per spin, `@njit`) |
| 5 | `metropolis(s, nn, T)` (`@njit`, one sweep = N proposals with replacement, returns acceptance rate) |
| 7 | `wolff(s, nn, T)` (`@njit`, one cluster flip, returns boolean membership mask) |
| 9 | `root(parent, i)`, `swendsen_wang(s, nn, T)` (`@njit`, union–find FK clusters + random signs), `seed_rng(seed)` |
| 11 | Wolff before/cluster/after figure (L=32) |
| 13 | `simulate(L, nn, T, method, thermal, samples, lag, seed)` (`@njit`; currently returns `E, M, U, A, K`; **uses cluster overlap for Wolff and spin overlap for Metropolis/SW**; `M` is already `abs(mean(s))`) |
| 15 | exact 4×4 enumeration check at T=2.3 |
| 17 | temperature scan (`SIZES=[16,32]`, 9 temperatures, `THERMAL=1200`, `SAMPLES=1800`, `LAG=2`) into `results` dict |
| 19 | equilibrium observables figure (e, \|m\|, c) |
| 21–22 | overlap mean/variance figures and Metropolis overlap vs acceptance |
| 24 | `acf(x, max_lag)`, energy ACF at Tc (L=32, 6000 samples, native lags) |
| 26 | `trajectory(...)`, `magnet_series(...)`, `tau_int(rho)` (window `w >= 5*tau`), animation Tc vs T=3.5. **Text/printout uses `N/tau` for independent samples (should be `N/(2 tau_int)`), and τ is computed from signed magnetization `M`, not \|m\| or E** |
| 28 | optional live Metropolis vs Wolff animation (L=24) |
| 29 | conclusions/limitations |

Found issues relative to the task:
1. `NFRAMES/tauT` and `i/tauT` in cell 26 use `N/tau` instead of `N/(2*tau_int)`.
2. `simulate` mixes cluster-mask overlap (Wolff) with spin overlap (Metropolis/SW).
3. τ in the animation is estimated from signed `m`; τ in new analyses must come from energy `E` and `|m|`.
4. Wolff updates have no sweep-equivalent conversion (`⟨K⟩/N`).
5. `tau_int` has a hard-coded window `5*tau` and no run-length ≥ 1000 τ warning.

## Implementation plan

1. **`ising/` package**
   - `ising/core.py`: move the existing Numba kernels unchanged in physics (`neighbors`, `energy`, `metropolis`, `wolff`, `swendsen_wang`, `seed_rng`), plus seeded wrappers and `simulate` returning spin overlap `U` for **all** methods and a separate Wolff-only cluster overlap `U_cluster` (and cluster fraction `K`). Add sweep-equivalent conversion for Wolff (`f = ⟨K⟩/N`).
   - `ising/stats.py`: `acf`, automatic-window `tau_int(rho, c=6)` with `N_eff = N/(2 τ)`, run-length warning helper (`n >= 1000 τ`), bootstrap errors over seeds/blocks, log–log power-law fit with bootstrap over seeds.
   - `ising/memory.py`: RSS/tracemalloc worker helpers; fresh-subprocess memory worker measures JIT separately from steady-state working memory and trajectory storage.
   - `ising/experiments.py`: analyses A–E, equilibrium scan, overlap scan, 4×4 validation, ACF, animations. Every run takes explicit seed; pilot run estimates τ to set thermalization/production lengths. Checkpoint each completed condition to disk (JSON/CSV) and resume when present; respect a wall-clock budget.
2. **Scripts**
   - `scripts/run_benchmarks.py` with `--mode quick|full`, `--seed`, `--outdir results`, `--figdir figures`, `--time-budget`, `--force`. Quick mode is capped to finish under ~5 min; full mode targets publication quality (L up to 48, optional 64), ≥3 seeds, run length ≥ 1000 τ (or explicit warning/cap), exact local commands documented.
   - `scripts/memory_worker.py`: fresh-process measurement per (L, algorithm).
   - `scripts/make_figures.py`: reads saved CSV/NPZ/JSON only (never hand-edited numbers), produces `figures/*.png|pdf` and `presentation_figures/` ordered 01–08 with quick-mode/sandbox labels.
3. **Metadata**: every benchmark records CPU model, core counts, RAM, OS, Python/NumPy/Numba/Matplotlib versions, single-threaded setting, git commit, mode, seed, timestamp in `results/metadata_*.json`; plots label quick sandbox results.
4. **Notebook fixes**: update `simulate` overlap, animation `N/(2τ)` and τ from `|m|` (not signed m), `tau_int` window/warning, and matching markdown; import/reuse `ising` where practical while keeping cells runnable standalone. Keep outputs consistent.
5. **Tests** (`tests/`): exact 4×4 vs each algorithm at T=2.3 within statistical error; `N_eff` formula; `tau_int` on synthetic AR(1) with known `τ=(1+φ)/(2(1−φ))`; overlap consistency; Wolff sweep-equivalent conversion; checkpoint/resume smoke test.
6. **Results & docs**: run quick mode locally in sandbox, save raw `results/*`, figures, presentation figures; write `RESULTS.md` (figures, interpretation, limitations, measured vs expected story incl. honest memory and low-T control test) and update `README.md` with results tables/commands. Run tests. Commit on `critical-slowing-down`, push, open PR with summary comment.

### Scientific safeguards
- Pilot τ estimates set run lengths; production warns if `samples < 1000 τ`.
- At least 3 independent seeds per benchmark condition when feasible (quick mode may use shorter chains — results labelled preliminary).
- Literature exponents are reference values only; fit range chosen a priori from available sizes and reported explicitly.
- Time-to-target-error formula `σ = sqrt(2 τ_int Var(O) / N_samples)`, target 1e-3; report both E and |m|.
- Memory: report measured working memory (fresh-process RSS + tracemalloc) separately from derived storage requirement; never claim Metropolis uses more RAM unless measurements show it.
- Low-T control (T=1.7 vs Tc) treated as a test whose outcome is reported as measured.
