# Class presentation script — "Critical slowing down of Metropolis Monte Carlo"

**Audience:** fellow graduate students / advanced undergrads in a computational-physics or statistical-mechanics class.
**Length:** ~18–22 min read aloud at a calm pace. Optional cuts marked **[CUT]** bring it to ~12 min.
**How to use:** speak the plain text; lines in *[brackets]* are stage directions; lines in **[SHOW: file]** tell you which figure to put on screen. Every figure named already exists in the repo — see the **Reference Figures** table at the end.

---

## 0 · Before you start (setup)
Open the notebook `Critical_Slowing_Down_Presentation.ipynb` or have these files ready:
- `presentation_figures/03_metropolis_animation.html` (the live animation — open in a browser tab)
- `films/example_ising_quench.gif` (a static fallback of the animation)

---

## 1 · Hook — why this talk exists (≈1 min)
*[SHOW: nothing yet, or the title slide]*

"Good morning. I want to tell you about a problem you will hit the first time you run a Monte Carlo simulation near a phase transition — and why the obvious fix is not what you'd expect.

We all learn Metropolis first. It's the textbook algorithm: pick a spin, compute the energy change, flip it with probability min(1, e^(−βΔE)). It's simple, it's correct, and for most temperatures it's fine. But at the critical point it quietly falls apart — not because it's wrong, but because it's *slow*. We call this **critical slowing down**, and today I'll show you what it looks like, measure it, and show you two algorithms that sidestep it entirely."

---

## 2 · The model (≈2 min)
*[SHOW: Figure A — `figures/1_equilibrium_observables.png` (talk `01_equilibrium_observables.png`)]*

"I'll work on the 2D Ising model on a periodic square lattice. Nearest-neighbour coupling, and I set k_B = 1 and J = 1 so the only control parameter is the temperature T. The Hamiltonian is H = −J Σ ⟨ij⟩ s_i s_j, with every spin s = ±1.

The model has an exact phase transition at Tc = 2 / ln(1 + √2) ≈ 2.269. Below Tc the system is ferromagnetic; above it, disordered.

Before I say anything about *dynamics*, I want to prove the simulator is sampling the **right equilibrium**. This figure shows, for Metropolis at L = 32, three observables measured as a function of T: the energy per spin ⟨e⟩ (the sigmoid), the order parameter ⟨|m|⟩ (which decays to zero as you cross Tc), and the specific heat c(T) (the peak). All three sit right on the known transition at Tc = 2.269, shown as the gray dashed line. So: the Monte Carlo is statistically correct. Everything that follows is about *how long* it takes, not *whether* it's right."

---

## 3 · Why "2D"? — real materials (≈2 min)  **[CUT if short]**
*[SHOW: keep Figure A, or a slide of material names]*

"You might ask why we care about a toy 2D lattice in 2026. The reason is that van-der-Waals ferromagnets have made the 2D Ising model physically real.

- **CrI₃** — exfoliated down to a single monolayer that is a ferromagnet below ~45 K.
- **Fe₃GeTe₂** — tunable, higher-Tc, and can be stacked.
- **MnBi₂Te₄** — an intrinsic magnetic topological insulator.

These are made by mechanical exfoliation, by molecular-beam epitaxy, and by chemical vapour deposition. The point for us is: the *physics* these materials exhibit — a 2D Ising-like phase transition — is exactly what our simulation captures. So the model is a sandbox for ideas we later test on real films."

---

## 4 · The three update rules (≈3 min)
*[SHOW: Figure G — `figures/8_wolff_cluster.png` (one Wolff cluster flip)]*

"Now the heart of the talk. Three algorithms that sample the *same* equilibrium distribution but move very differently.

**Metropolis** — local. One sweep proposes N single-spin flips. Pick a spin, Δ E can only be ±4 or ±8 (in our units), so we precompute e^(−4/T) and e^(−8/T) once; flip with probability min(1, e^(−βΔE)). It flips *one spin at a time*.

**Swendsen–Wang** — builds Fortuin–Kasteleyn bonds: between every pair of aligned neighbours, add a bond with probability p = 1 − e^(−2β). Then each connected cluster is flipped as a whole, with a *random* sign. No acceptance test at all — every step is accepted.

**Wolff** — the single-cluster variant: grow *one* cluster from a random seed by the same bond rule, then flip just that cluster.

Look at this picture: the blue region is the spins Wolff flips in a *single* update. Metropolis would need hundreds of individual proposals to turn that whole region over. That contrast — flip one spin, or flip a whole correlated domain at once — is the entire story."

---

## 5 · How we measure "slow" (≈3 min)
*[SHOW: Figure C — `figures/4_acf_Tc.png` (energy ACF at Tc)]*

"To say an algorithm is slow, we need a number. The right number is the **autocorrelation time** τ.

Take any observable — energy, or |magnetization| — and look at its time series. Successive samples are not independent; they're correlated. The autocorrelation function ρ(k) = ⟨(x_t − μ)(x_{t+k} − μ)⟩ / ⟨(x_t − μ)²⟩ falls off as ρ(k) ≈ e^(−k/τ). τ tells you how many updates separate two effectively independent samples.

This figure plots ρ_E(k) at Tc for the three methods. Metropolis (blue) is still at about 0.23 correlation at lag 100 — it has barely decayed. Wolff and Swendsen–Wang have already hit zero by lag ~15. Same equilibrium, completely different correlation structure. **That gap is critical slowing down, made visible.**

From τ we compute an effective sample size: N_eff = N_samples / (2 τ). If τ is huge, N_eff is tiny — you've done a million updates but learned almost nothing."

---

## 6 · Result A — τ(T) spikes at Tc (≈2 min)
*[SHOW: Figure B — `figures/2b_tau_next_to_c.png` (τ next to c(T))]*

"Here's the first result. We scan T across the transition at L = 32 and measure τ for both energy and |m|.

The autocorrelation time is *flat* away from the critical point — a few sweeps. But at Tc it explodes: τ_E = 70.6 ± 4.9, and τ_|m| = 255 ± 8. That's a factor of 30–40 above the off-critical value, while the acceptance rate only drops from ~0.5 to 0.195. So it's not that Metropolis is 'rejecting' more — it's that near Tc, flipping one spin at a time can't reorganise the large correlated domains that the system needs to explore. The peak lines up with the specific-heat peak, i.e. with Tc, within our temperature resolution."

---

## 7 · The animation — the punchline (≈2 min)
*[SHOW: the animation `presentation_figures/03_metropolis_animation.html`, or fallback `films/example_ising_quench.gif`]*

"Numbers are one thing; this is the picture I want you to remember. We run Metropolis from two starts: on the left, ordered (all spins up) at Tc; on the right, a random start at T = 3.5, well above Tc.

Watch the effective sample size counter. After 150 sweeps at Tc the chain has reached **N_eff = 0.53** — it hasn't even produced *one* independent sample. On the right, at T = 3.5, N_eff = 29. Same algorithm, same number of sweeps, ~55× more information just because we're away from the critical point. At Tc, Metropolis is effectively stuck."

---

## 8 · Result B — the dynamic exponent z (≈2 min)
*[SHOW: Figure D — `figures/5_tau_vs_L_zfit.png` (τ vs L with z fits)]*

"If τ blows up at Tc, *how fast* does it blow up as the system gets bigger? We measure τ at L = 8, 12, 16, 24, 32 and fit τ ∼ L^z in a log–log plot. The slope z is the **dynamic exponent**, and it's different for each algorithm:

- Metropolis: **z ≈ 2.24** for the order parameter
- Wolff: **z ≈ 0.22**
- Swendsen–Wang: **z ≈ 0.23**

So as you double the lattice size, Metropolis's autocorrelation time more than *quadruples*, while the cluster methods' τ is essentially flat. Literature values — Metropolis z ≈ 2.17, cluster z ≈ 0.25 — sit right on top of ours, which is a good sanity check that the measurement is honest. (I'll be careful about these in a moment — some are quick-mode.)"

---

## 9 · Result C — real time, not just sweeps (≈2 min)
*[SHOW: Figure E — `figures/6_time_per_eff_sample.png` (time per independent sample)]*

"Sweeps aren't the whole story — cluster updates are more expensive per update. So we measure wall-clock time to reach a fixed statistical error, SE = 10⁻³, at Tc and L = 32.

To hit that accuracy on the magnetization:
- Metropolis: **366 seconds**
- Wolff: **5.6 seconds**
- Swendsen–Wang: **13.8 seconds**

That's a **66× speedup** for Wolff. Even including the extra cost per cluster update, the cluster methods win by orders of magnitude *because* their τ is tiny — the time-to-target scales as τ itself.

Important honesty point: away from Tc this reverses. At T = 3.5, Metropolis is actually the *fastest* for the energy, because the cluster machinery has nothing to gain and just pays overhead. Cluster methods earn their keep only near the transition."

---

## 10 · Result D — memory (≈1 min)  **[CUT if short]**
*[SHOW: Figure F — `figures/7_memory.png` (measured memory)]*

"A quick myth-bust on memory. People sometimes assume cluster algorithms eat RAM. We measured it in fresh processes: steady-state growth during the updates is under 0.1 MB for all three, and peak RSS is 166 / 173 / 178 MB — a few percent difference, dominated by the Python/numba interpreter, not the algorithm.

The *real* storage difference shows up in the trajectory: to reach SE = 10⁻³ at Tc, Metropolis has to keep ~18 MB of (E, |m|) samples versus ~1.1 MB for either cluster method — a 16× gap, again just the τ-driven sample-count difference. So: no algorithm is RAM-hungry; the cluster methods just need far fewer stored samples."

---

## 11 · Result E — off-critical control (≈1 min)  **[CUT if short]**
*[SHOW: Figure H — `figures/10_quench_Tc_vs_T35.png` (ordered vs random quench)]*

"One more check that the comparison is fair. If I start Metropolis *ordered at Tc*, it takes a long time to melt. If I start it *random at T = 3.5*, it equilibrates fast. This ordered-start slowdown is a separate effect from critical slowing down, and the animation and this quench figure show both sides — it's why we always report equilibration separately from the τ measurement, and why we don't mix sandbox and local runs in one plot."

---

## 12 · Limitations — read before you quote me (≈1.5 min)
*[SHOW: keep Figure D or none]*

"Two honesty caveats, because they matter for your own work:

First, the z fits here are **quick mode** — 3 independent replicas per size, sizes up to 32. They're preliminary; the `--full` run adds L = 48, 64 and more reps. Treat the exponent as a demonstration, not a precision claim.

Second, all timings are from **this sandbox** (CPU, fresh process, JIT excluded). They're real measurements on *this* machine, not a claim about your laptop. The ordering of the methods is robust; the absolute seconds are not portable.

What I will stand behind: at the critical point, Metropolis's autocorrelation time grows with system size with z ≈ 2, the cluster methods' z ≈ 0, and that difference is tens-of-× in wall-clock time to a fixed error."

---

## 13 · Take-home (≈1 min)
*[SHOW: title / all figures off]*

"Three things to walk away with:

1. **Metropolis is correct but slow at Tc** — τ for |m| hits ~255 sweeps and N_eff drops below 1. It flips one spin; the system needs to flip domains.
2. **Wolff and Swendsen–Wang fix the dynamics, not the physics** — same equilibrium, ~flat τ, ~66× faster to a fixed error at the critical point.
3. **The fix only matters near the transition** — off Tc, Metropolis is fine and cluster overhead isn't worth it.

If you ever run a Monte Carlo near a critical point and it 'won't converge' — check τ before you check your code. The algorithm is probably just critically slowed down."

---

## Reference Figures (already in the repo)

| Label | File | Use it at section |
|---|---|---|
| **A** | `figures/1_equilibrium_observables.png` (also `presentation_figures/01_equilibrium_observables.png`) | §2 model, §3 materials |
| **B** | `figures/2b_tau_next_to_c.png` (talk `02_tau_next_to_c.png`) | §6 τ(T) peak at Tc |
| **G** | `figures/8_wolff_cluster.png` | §4 the three update rules |
| **C** | `figures/4_acf_Tc.png` (talk `04_energy_acf_Tc.png`) | §5 how we measure τ |
| **D** | `figures/5_tau_vs_L_zfit.png` (talk `05_tau_vs_L_zfit.png`) | §8 the exponent z |
| **E** | `figures/6_time_per_eff_sample.png` (talk `06_time_per_eff_sample.png`) | §9 real time / cost |
| **F** | `figures/7_memory.png` (talk `07_memory_comparison.png`) | §10 memory |
| **H** | `figures/10_quench_Tc_vs_T35.png` | §11 off-critical control |
| **Anim** | `presentation_figures/03_metropolis_animation.html` (fallback `films/example_ising_quench.gif`) | §7 the punchline |

PDF siblings (≥200 dpi, projector-sized) live next to every PNG in `figures/`. For a printed handout use the PDFs.
