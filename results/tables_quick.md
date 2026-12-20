### QUICK MODE — PRELIMINARY SANDBOX RESULTS

Generated from saved files in `results/*_quick.csv|json`. Host: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz, 2 physical / 4 logical cores, 7.884 GB RAM, Windows-10-10.0.19044-SP0; Python 3.14.10, NumPy 2.5.5, Numba 0.68.1; Numba threads = 1.

#### Autocorrelation time and cost at Tc (mean ± SEM over seeds; Wolff in sweep-equivalents)

| L | Method | τ_E (sweep-eq) | τ_\|m\| (sweep-eq) | ⟨K⟩ | time/ind. sample (\|m\|) | time-to-target SE=1e-3, E | time-to-target SE=1e-3, \|m\| | N≥1000τ seeds |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Metropolis | 5.99 ± 0.28 | 8.81 ± 0.37 | 1 | 0.060 ms | 3.68 s | 2.58 s | 3/3 |
| 8 | Wolff | 0.96 ± 0.09 | 0.92 ± 0.08 | 0.655 | 0.013 ms | 1.20 s | 0.510 s | 3/3 |
| 8 | Swendsen–Wang | 2.65 ± 0.25 | 2.50 ± 0.21 | 1 | 0.032 ms | 3.31 s | 1.45 s | 3/3 |
| 12 | Metropolis | 11.74 ± 1.86 | 20.72 ± 4.00 | 1 | 0.352 ms | 9.51 s | 13.0 s | 3/3 |
| 12 | Wolff | 1.41 ± 0.11 | 1.30 ± 0.19 | 0.586 | 0.028 ms | 1.42 s | 1.10 s | 3/3 |
| 12 | Swendsen–Wang | 2.76 ± 0.23 | 2.76 ± 0.24 | 1 | 0.072 ms | 3.44 s | 2.72 s | 3/3 |
| 16 | Metropolis | 20.53 ± 0.51 | 39.43 ± 1.06 | 1 | 1.031 ms | 15.8 s | 35.2 s | 3/3 |
| 16 | Wolff | 1.54 ± 0.05 | 1.28 ± 0.08 | 0.558 | 0.052 ms | 1.81 s | 1.84 s | 3/3 |
| 16 | Swendsen–Wang | 3.32 ± 0.24 | 3.04 ± 0.24 | 1 | 0.155 ms | 5.37 s | 5.98 s | 3/3 |
| 24 | Metropolis | 38.10 ± 1.03 | 93.29 ± 11.84 | 1 | 6.958 ms | 42.6 s | 224 s | 3/3 |
| 24 | Wolff | 1.82 ± 0.10 | 1.46 ± 0.00 | 0.490 | 0.119 ms | 2.30 s | 3.95 s | 3/3 |
| 24 | Swendsen–Wang | 3.74 ± 0.08 | 3.06 ± 0.08 | 1 | 0.291 ms | 5.38 s | 9.52 s | 3/3 |

#### Dynamic exponent fits τ ~ L^z (unweighted log–log OLS; error = bootstrap over seeds)

| Method | Observable | z ± bootstrap error | 95% CI | OLS err | fit range | sizes |
|---|---|---:|---|---:|---|---|
| Metropolis | E | 1.70 ± 0.05 | [1.61, 1.80] | 0.05 | L=8–24 | [8, 12, 16, 24] |
| Metropolis | \|m\| | 2.15 ± 0.10 | [1.92, 2.33] | 0.02 | L=8–24 | [8, 12, 16, 24] |
| Wolff | E | 0.56 ± 0.08 | [0.41, 0.72] | 0.11 | L=8–24 | [8, 12, 16, 24] |
| Wolff | \|m\| | 0.39 ± 0.07 | [0.28, 0.54] | 0.13 | L=8–24 | [8, 12, 16, 24] |
| Swendsen–Wang | E | 0.33 ± 0.07 | [0.20, 0.45] | 0.07 | L=8–24 | [8, 12, 16, 24] |
| Swendsen–Wang | \|m\| | 0.20 ± 0.07 | [0.07, 0.31] | 0.05 | L=8–24 | [8, 12, 16, 24] |

#### Cost-per-independent-sample exponents (time ∝ L^p)

| T | Method | Observable | p ± bootstrap error | fit range |
|---|---|---|---:|---|
| Tc | Metropolis | E | 3.85 ± 0.15 | L=8–24 |
| Tc | Metropolis | \|m\| | 4.29 ± 0.19 | L=8–24 |
| Tc | Wolff | E | 2.22 ± 0.07 | L=8–24 |
| Tc | Wolff | \|m\| | 2.05 ± 0.04 | L=8–24 |
| Tc | Swendsen–Wang | E | 2.19 ± 0.09 | L=8–24 |
| Tc | Swendsen–Wang | \|m\| | 2.05 ± 0.08 | L=8–24 |
| T=3.5 | Metropolis | E | 2.10 ± 0.17 | L=8–24 |
| T=3.5 | Metropolis | \|m\| | 2.37 ± 0.19 | L=8–24 |
| T=3.5 | Wolff | E | 1.31 ± 0.17 | L=8–24 |
| T=3.5 | Wolff | \|m\| | 0.86 ± 0.20 | L=8–24 |
| T=3.5 | Swendsen–Wang | E | 1.82 ± 0.03 | L=8–24 |
| T=3.5 | Swendsen–Wang | \|m\| | 1.46 ± 0.05 | L=8–24 |

#### Working memory (fresh process per L/algorithm at Tc) and derived storage at Tc

| L | Method | JIT compile (s) | baseline RSS (MB) | peak RSS (MB) | ΔRSS (MB) | tracemalloc kernel peak (KB) | kernel workspace bytes (source) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | Metropolis | 6.41 | 133.9 | 133.9 | 0.059 | 2.7 | 0 |
| 8 | Wolff | 5.41 | 134.2 | 134.2 | 0.062 | 3.0 | 576 |
| 8 | Swendsen–Wang | 5.70 | 134.0 | 134.0 | 0.074 | 3.4 | 1088 |
| 16 | Metropolis | 6.03 | 133.7 | 133.8 | 0.066 | 2.9 | 0 |
| 16 | Wolff | 6.83 | 133.9 | 133.9 | 0.062 | 4.6 | 2304 |
| 16 | Swendsen–Wang | 3.73 | 134.1 | 134.2 | 0.062 | 6.4 | 4352 |
| 24 | Metropolis | 4.05 | 134.7 | 134.8 | 0.059 | 2.9 | 0 |
| 24 | Wolff | 3.81 | 134.4 | 134.4 | 0.070 | 7.5 | 5184 |
| 24 | Swendsen–Wang | 3.86 | 134.0 | 134.0 | 0.066 | 11.4 | 9792 |
| 128 | Metropolis | 3.77 | 134.5 | 134.6 | 0.062 | 2.9 | 0 |
| 128 | Wolff | 3.74 | 134.2 | 134.3 | 0.105 | 146.4 | 147456 |
| 128 | Swendsen–Wang | 3.70 | 134.9 | 134.9 | 0.066 | 258.4 | 278528 |

Storage required to keep a chain reaching N_eff=1000 (|m|) or standard error 1e-3 for |m| / E is derived from measured τ and variance (not allocated):

| L | Method | samples for N_eff=1000 | configs for N_eff=1000 (MB, int8) | observables for SE(\|m\|)=1e-3 (MB, f64) | configs for SE(\|m\|)=1e-3 (MB, int8) |
|---:|---|---:|---:|---:|---:|
| 8 | Metropolis | 17612 | 1.07 | 11.47 | 45.9 |
| 8 | Wolff | 2804 | 0.17 | 1.74 | 7.0 |
| 8 | Swendsen–Wang | 4993 | 0.30 | 3.43 | 13.7 |
| 12 | Metropolis | 41442 | 5.69 | 22.56 | 203.0 |
| 12 | Wolff | 4439 | 0.61 | 2.61 | 23.5 |
| 12 | Swendsen–Wang | 5511 | 0.76 | 3.18 | 28.6 |
| 16 | Metropolis | 78865 | 19.25 | 41.05 | 656.8 |
| 16 | Wolff | 4603 | 1.12 | 2.50 | 39.9 |
| 16 | Swendsen–Wang | 6075 | 1.48 | 3.54 | 56.7 |
| 24 | Metropolis | 186581 | 102.49 | 92.17 | 3318.1 |
| 24 | Wolff | 5965 | 3.28 | 3.01 | 108.5 |
| 24 | Swendsen–Wang | 6124 | 3.36 | 3.06 | 110.0 |

#### Checks

- Exact 4×4 enumeration at T=2.3: Metropolis E/N=-1.53943 vs exact -1.54131 (Δ=+0.00188, z=+0.67, agrees within 2σ=True); Wolff E/N=-1.54338 vs exact -1.54131 (Δ=-0.00207, z=-1.17, agrees within 2σ=True); Swendsen–Wang E/N=-1.54041 vs exact -1.54131 (Δ=+0.00090, z=+0.37, agrees within 2σ=True).
- Low-temperature control (L=16): acceptance 0.0295 at T=1.7 vs 0.1866 at Tc; τ_E 2.11 vs 21.06 sweeps. acceptance lower at 1.7 = True, τ_E lower at 1.7 = True, hypothesis supported = True.
- τ(T) quick grid (L=16): grid maximum of c at T=2.3000, τ_E at T=2.3500, τ_|m| at T=2.3500 (exact Tc=2.269185; grid resolution is finite and the peaks are not assumed to coincide).

