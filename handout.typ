// Presentation handout — Critical slowing down of Metropolis MC in the 2D Ising model
// Build: .venv/bin/python -c "import typst; typst.compile('handout.typ', output='Critical_Slowing_Down_Handout.pdf', root='.')"

#set page(
  paper: "a4",
  margin: (x: 2.1cm, y: 2.2cm),
  footer: context align(center, counter(page).display("1 / 1", both: true)),
)
#set text(size: 10.5pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.")
#show heading: set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show figure.caption: set text(size: 9pt)
#show raw.where(block: true): it => block(
  fill: luma(246), stroke: 0.5pt + luma(70%), inset: 8pt, radius: 3pt,
  width: 100%, text(size: 9pt, it),
)

#let c-metro = rgb("#1f77b4")
#let c-wolff = rgb("#e07010")
#let c-sw = rgb("#2ca02c")
#let c-tc = rgb("#707070")
#let metro = (s) => text(c-metro, weight: "bold", s)
#let wolff = (s) => text(c-wolff, weight: "bold", s)
#let sw = (s) => text(c-sw, weight: "bold", s)

#show table: set text(size: 8.5pt)
#set table(inset: 5pt, stroke: 0.4pt + luma(65%), align: (col, row) => if row == 0 { center + horizon } else { center + horizon })

// ----------------------------------------------------------------- title
#align(center)[
  #text(size: 22pt, weight: "bold")[Critical Slowing Down of Metropolis Monte Carlo \ in the 2D Ising Model] \
  #v(4pt)
  #text(size: 13pt)[And how the Wolff and Swendsen--Wang cluster algorithms remove it] \
  #v(8pt)
  #text(size: 10.5pt)[Presentation handout -- 19 December 2026] \
  #text(size: 9.5pt, fill: luma(35%))[
    Repository: `AmirhoseynpowAsghari/computation_physics_2026` -- analyses A--E, tests, figures and data
    in `scripts/run_benchmarks.py`, `results/`, `figures/`]
]

#v(6pt)
#block(fill: rgb("#f4f7fb"), stroke: 0.8pt + rgb("#3b6ea5"), inset: 11pt, radius: 4pt)[
  *The message of this talk.* Near the critical temperature, #metro[Metropolis]
  single-spin-flip Monte Carlo still produces #emph[correct] equilibrium samples,
  but consecutive configurations remain strongly correlated: the integrated
  autocorrelation time $tau$ peaks at $T_c$ and grows with system size as
  $tau prop L^z$ with $z approx 2.17$. The cost of one #emph[independent] sample
  therefore explodes as roughly $L^4$. The #wolff[Wolff] and #sw[Swendsen--Wang]
  cluster algorithms sample the same equilibrium distribution but change the
  scaling itself: $z approx 0.2$--$0.35$. Every figure in this handout serves
  that single statement -- including the controls that could have falsified it.
]

= Model and equilibrium

Square lattice of Ising spins $s_i = plus.minus 1$ with periodic boundaries,
Hamiltonian and exact critical temperature of the two-dimensional model:

$ H = -J sum_("<i,j>") s_i s_j - h sum_i s_i , #h(2em)
  T_c = (2 J) / (k_B ln(1 + sqrt(2))) approx 2.269185 J / k_B $

Measured observables are the energy per spin $e = H / N$, the magnetisation per
spin $m = (1/N) sum_i s_i$ (we use $abs(m)$ as order parameter -- never the
signed $m$, which tunnels between $plus.minus m$ states and corrupts
autocorrelation estimates), and the specific heat per spin obtained from the
energy variance,

$ c = (1 / (N k_B T^2)) ( ⟨ E^2 ⟩ - ⟨ E ⟩^2 ) . $

Before any statement about dynamics, we verify that each algorithm reproduces
the exact equilibrium behaviour (tests and #ref(<fig:eq>)).

#figure(
  image("figures/1_equilibrium_observables.png", width: 100%),
  caption: [Equilibrium observables from Metropolis at $L = 32$: energy per
    spin, order parameter $abs(m)$, and specific heat $c(T)$ -- all consistent
    with the exact transition at $T_c$ (gray dashed).],
) <fig:eq>

= Three update rules

#metro[Metropolis (single spin flip).] One attempted flip per spin per sweep
(sweep = $N$ attempts). For spin $s_i$ with local field from neighbours
$s_delta$,

$ Delta E = 2 J s_i sum_delta s_delta , #h(2em)
  P_"acc" = min(1, e^(-beta Delta E)) . $

Near $T_c$ only a small fraction of attempts succeeds, and each success moves
the configuration only slightly -- the microscopic rearrangement that
ultimately causes critical slowing down.

#wolff[Wolff (single cluster).] Pick a seed spin, grow a cluster through
aligned neighbours with bond probability $p = 1 - e^(-2 beta J)$, then flip the
whole cluster. One update reverses a macroscopic fraction $⟨ K ⟩$
of the lattice (#ref(<fig:cluster>)).

#sw[Swendsen--Wang (multi cluster).] Form all satisfied bonds with probability
$p$, then flip each resulting cluster independently with probability $1/2$.

*Time convention (used everywhere).* Cluster updates are counted in
#emph[sweep-equivalents]: one Wolff/SW update counts as $⟨ K ⟩$
sweeps, where $⟨ K ⟩ = ⟨ |C| ⟩ / N$ is the mean
cluster fraction. Native updates, sweep-equivalents and wall-clock seconds are
stored separately in every results row, and captions state which unit a plot
uses.

#figure(
  image("figures/8_wolff_cluster.png", width: 96%),
  caption: [One Wolff update at $T_c$, $L = 32$: a single cluster covering
    $77.3%$ of the lattice is grown and flipped in one step -- a move for which
    Metropolis needs $O(tau) approx O(200)$ sweeps.],
) <fig:cluster>

= Measuring correlation: $rho(k)$, $tau_"int"$, $N_"eff"$

For observable $O$ (we use $E$ and $abs(m)$ -- never signed $m$), the
autocorrelation function and the integrated autocorrelation time are

$ rho(k) = ( ⟨ O(t) O(t + k) ⟩ - ⟨ O ⟩^2 ) / "Var"(O),
  #h(2em)
  tau_"int" = 1/2 + sum_(k = 1)^w rho(k) . $

The summation window $w$ is chosen #emph[automatically]: stop as soon as
$w >= c tau_"int"$ with $c = 5.5$, using $max_k = N_"samples" / 2$ as a hard
cap (Sokal windowing). Every run aims for production length
$>= 1000 tau_"int"$; rows that violate this carry an explicit warning column
in the CSV files. From $tau_"int"$,

$ N_"eff" = N_"samples" / (2 tau_"int") , #h(2em)
  "SE"(O) = sqrt( 2 tau_"int" "Var"(O) / N_"sweeps" ) . $

Both are stated with the factor $2 tau_"int"$ -- never $N / tau$. The
animation slide uses exactly this definition of $N_"eff"$.

#figure(
  image("figures/4_acf_Tc.png", width: 74%),
  caption: [Energy autocorrelation at $T_c$, $L = 32$, in native-update units:
    Metropolis still correlates at lag 100, while cluster methods decorrelate by
    lag $approx 15$ (1 Wolff update $approx ⟨ K ⟩$ sweeps).],
) <fig:acf>

= Five analyses, five figures-sets

== A -- $tau(T)$ at $L = 32$: the peak at criticality

Question: does $tau$ actually peak where the transition is, and how sharp is
it? We scanned 13 temperatures across $[1.8, 3.2]$ with a dense spacing of
$0.031$ near $T_c$ (3 independent repetitions, seeds recorded).

#figure(
  image("figures/2b_tau_next_to_c.png", width: 100%),
  caption: [Analysis A: $tau_E$ and $tau_(abs m)$ (log scale, left axis) next
    to the specific heat $c(T)$, $L = 32$. The $tau$ peaks coincide with the
    $c$ peak within the grid spacing of $0.031$ -- reported as measured, not as
    an exact identity (finite-size pseudocritical point).],
) <fig:tauT>

#figure(
  image("figures/2a_tau_vs_T.png", width: 66%),
  caption: [Analysis A companion: absolute $tau$ curves on log-$y$.],
) <fig:tauT2>

#align(center)[
  #figure(
    table(
      columns: 4,
      table.header([*$T$*], [*$tau_E$ (sweeps)*], [*$tau_(abs m)$ (sweeps)*], [acceptance]),
      [`1.80`], [`2.32`], [`3.2`], [`--`],
      [#text(weight: "bold")[`T_c = 2.269`]], [#text(weight: "bold")[`70.6 +/- 4.9`]],
        [#text(weight: "bold")[`255 +/- 8`]], [#text(weight: "bold")[`0.195`]],
      [`3.20`], [`1.69`], [`4.0`], [`0.500`],
    ),
    caption: [Analysis A key values at $L = 32$ (mean of 3 runs).],
  ) <tab:A>
]

Off-critical $tau$ is 30--40 times smaller than at $T_c$, while the acceptance
only changes by a factor of two to three -- the first hint that raw acceptance
rate is not the driver (confirmed in analysis E). $tau$ peaks at
$T = 2.269185$ for $c$, $tau_E$ and $tau_(abs m)$ alike, within the grid
resolution.

== B -- $tau$ versus $L$ at $T_c$: the exponent $z$

Question: how does the peak value grow with system size? Sizes
$L in {8, 12, 16, 24, 32}$ (quick mode; `--full` adds 48 and 64), three
repetitions each, fitted $tau = A L^z$ on log-log axes with 1000 bootstrap
resamples.

#figure(
  image("figures/5_tau_vs_L_zfit.png", width: 100%),
  caption: [Analysis B: $tau$ vs $L$ at $T_c$ in sweep-equivalents, log-log,
    with power-law fits and bootstrap error bands. Metropolis climbs steeply;
    the cluster methods are nearly flat.],
) <fig:zfit>

#align(center)[
  #figure(
    table(
      columns: 7,
      table.header([*$L$*], [*$tau_E$ Metro.*], [*$tau_E$ Wolff*], [*$tau_E$ SW*],
        [*$tau_(abs m)$ Metro.*], [*$tau_(abs m)$ Wolff*], [*$tau_(abs m)$ SW*]),
      [`8`], [`6.98`], [`1.12`], [`2.58`], [`10.4`], [`1.02`], [`2.46`],
      [`12`], [`12.4`], [`1.24`], [`2.87`], [`21.1`], [`1.08`], [`2.68`],
      [`16`], [`17.8`], [`1.43`], [`3.26`], [`35.8`], [`1.19`], [`2.98`],
      [`24`], [`38.8`], [`1.57`], [`3.75`], [`121`], [`1.28`], [`3.28`],
      [`32`], [`56.0`], [`1.81`], [`3.84`], [`210`], [`1.38`], [`3.32`],
    ),
    caption: [$tau$ at $T_c$ per size (sweep-equivalents, mean of 3 runs);
      analysis B, sandbox quick mode.],
  ) <tab:B>
]

#align(center)[
  #figure(
    table(
      columns: 4,
      table.header([observable], [#metro[Metropolis]], [#wolff[Wolff]], [#sw[Swendsen--Wang]]),
      [$E$], [`1.53 +/- 0.03`], [`0.34 +/- 0.01`], [`0.31 +/- 0.01`],
      [$abs(m)$], [#text(weight: "bold")[`2.24 +/- 0.08`]],
        [#text(weight: "bold")[`0.22 +/- 0.01`]], [#text(weight: "bold")[`0.23 +/- 0.02`]],
    ),
    caption: [Fitted exponents $tau prop L^z$ (bootstrap, 1000 resamples).
      Literature reference values: Metropolis $z approx 2.17$ for the order
      parameter, cluster methods $z in [0.2, 0.35]$ -- reference points, not
      fit targets.],
  ) <tab:z>
]

The order-parameter exponent of Metropolis agrees with the literature within
about one standard deviation; both cluster exponents land inside the
literature range. The $E$-based exponent is systematically lower than the
$abs(m)$ one -- autocorrelation is observable-dependent, and both are reported.
The raw growth of $tau_(abs m)$ for Metropolis over these five sizes is a
factor of 20 (10.4 to 210), versus 1.35 for Wolff.

== C -- CPU cost per independent sample

Question: what does this cost in #emph[real time]? Wall-clock and CPU time per
update, #emph[excluding] JIT compilation (warm-up first; true compile times
come from separate fresh processes: $1.2" s" / 1.9" s" / 2.3" s"$ for
Metropolis / Wolff / SW). Cluster attempts are charged natively, then divided
by $⟨ K ⟩$ to sweep-equivalents.

#figure(
  image("figures/6_time_per_eff_sample.png", width: 100%),
  caption: [Analysis C: time per independent sample at $T_c$ vs $L$ (sweeps to
    one independent sample times measured cost per sweep).],
) <fig:time1>

#figure(
  image("figures/6b_time_to_target_error.png", width: 100%),
  caption: [Analysis C: time to reach ${"SE"} = 10^(-3)$ at $T_c$ (left) and at
    the off-critical control $T = 3.5$ (right). Away from criticality the
    ranking reverses for $⟨ E ⟩$: Metropolis is #emph[fastest]
    there -- the slowdown is specific to the critical region.],
) <fig:time2>

#align(center)[
  #figure(
    table(
      columns: 5,
      table.header([target, $L = 32$, $T_c$], [#metro[Metropolis]], [#wolff[Wolff]],
        [#sw[SW]], [speedup vs Metropolis]),
      [$⟨ E ⟩$, ${"SE"} = 10^(-3)$], [`45.7 s`], [`2.21 s`], [`4.77 s`],
        [`20.7x` / `9.6x`],
      [$⟨ abs(m) ⟩$, ${"SE"} = 10^(-3)$], [`366 s`], [`5.56 s`], [`13.8 s`],
        [#text(weight: "bold")[`65.8x` / `26.5x`]],
      [$⟨ E ⟩$ at $T = 3.5$], [#text(weight: "bold")[`0.321 s`]],
        [`0.674 s`], [`0.336 s`], [Metropolis fastest],
    ),
    caption: [Analysis C: time to target error, mean of 3 runs (quick mode).
      Speedups are the headline result of the talk.],
  ) <tab:C>
]

Scaling of the time-to-target at $T_c$ (three sizes, quick mode): Metropolis
$approx L^1.8$ for $⟨ E ⟩$ and $approx L^3.6$ for
$⟨ abs(m) ⟩$ (the expected $2 + z$), versus $L^0.5$--$1.9$ for the
cluster methods. At $T = 3.5$ Wolff is actually the #emph[slowest] for
$⟨ E ⟩$ ($0.67$ s) -- cluster overhead without criticality buys
nothing, which is exactly the honest control this analysis was designed to
show.

== D -- Memory: measured, not assumed

Question: does Metropolis pay in RAM as well? Each algorithm runs in a #emph[fresh
process] (separate JIT, steady-state, and trajectory storage phases; Linux
`getrusage` peak RSS, `tracemalloc` for Python-level allocations).

#figure(
  image("figures/7_memory.png", width: 100%),
  caption: [Analysis D: RSS growth split into JIT + runtime footprint,
    steady-state growth during updates, and trajectory arrays (left); peak RSS
    of the fresh process (right); storage actually needed to hit
    ${"SE"} = 10^(-3)$ (footnote).],
) <fig:mem>

#align(center)[
  #figure(
    table(
      columns: 4,
      table.header([quantity], [#metro[Metropolis]], [#wolff[Wolff]], [#sw[SW]]),
      [peak RSS, fresh process], [`166 MB`], [`173 MB`], [`178 MB`],
      [JIT + runtime growth], [`74.8 MB`], [`82.5 MB`], [`87.6 MB`],
      [steady growth during updates], [`< 0.1 MB`], [`< 0.1 MB`], [`< 0.1 MB`],
      [trajectory arrays, 20k samples], [`0.31 MB`], [`0.31 MB`], [`0.31 MB`],
      [storage to ${"SE"} = 10^(-3)$ at $T_c$], [#text(weight: "bold")[`18.0 MB`]],
        [`1.1 MB`], [`1.1 MB`],
    ),
    caption: [Analysis D: peak RSS is comparable for all three algorithms --
      no method is claimed to use more RAM than measured. The real difference
      is storage to a fixed error: Metropolis needs about 16x more kept
      samples.],
  ) <tab:D>
]

== E -- Low-temperature control: not an acceptance-rate artefact

Question: is $tau$ at $T_c$ large merely because acceptance is low? At
$T = 1.7$ the Metropolis acceptance is $0.029$ -- #emph[six times lower] than
at $T_c$ ($0.192$) -- yet

$ tau_E (T = 1.7) = 2.0 "sweeps" #h(1em) << #h(1em)
  tau_E (T_c) = 53.3 "sweeps" . $

#block(fill: rgb("#eef7ee"), stroke: 0.8pt + rgb("#2ca02c"), inset: 10pt, radius: 4pt)[
  *Verdict (SUPPORTED).* Critical slowing down is #emph[not] driven by the raw
  acceptance rate. Near $T_c$ the system instead gets stuck in long-lived
  collective modes that single-flip dynamics can only relax diffusively.
]

#figure(
  image("figures/9_lowT_control.png", width: 88%),
  caption: [Analysis E: $tau_E(T)$ at $L = 32$ with the low-$T$ control point;
    acceptance printed per temperature.],
) <fig:lowT>

= The eight talk figures, in order

#align(center)[
  #figure(
    table(
      columns: 3,
      table.header([slide], [file in `presentation_figures/`], [what it shows]),
      [`01`], [`01_equilibrium_observables.png`], [equilibrium sanity check, #ref(<fig:eq>)],
      [`02`], [`02_tau_next_to_c.png`], [$tau(T)$ beside $c(T)$, #ref(<fig:tauT>)],
      [`03`], [`03_metropolis_animation.html`],
        [$T_c$ vs $T = 3.5$ animation; $N_"eff" = 0.53$ vs $29$ after 150 sweeps],
      [`04`], [`04_energy_acf_Tc.png`], [energy ACF at $T_c$, three algorithms, #ref(<fig:acf>)],
      [`05`], [`05_tau_vs_L_zfit.png`], [$tau$ vs $L$ with $z$ fits, #ref(<fig:zfit>)],
      [`06`], [`06_time_per_eff_sample.png`], [time per independent sample, #ref(<fig:time1>)],
      [`07`], [`07_memory_comparison.png`], [memory comparison, honest, #ref(<fig:mem>)],
      [`08`], [`08_wolff_cluster.png`], [Wolff before / cluster / after, #ref(<fig:cluster>)],
    ),
    caption: [Presentation order. Slide 03 is the HTML animation (open in a
      browser; regenerate from notebook cell 26).],
  ) <tab:talk>
]

= Limitations -- read before quoting any number

+ *Quick mode is preliminary.* Sizes stop at $L = 32$; $z$ fits use five sizes
  and three repetitions. Final numbers require
  `scripts/run_benchmarks.py --full` on a local machine.
+ *Production-length warnings are recorded, not hidden.* Rows violating the
  $1000 tau$ rule: analysis A $3/36$ ($E$) and $13/36$ ($abs m$); B $0/45$ and
  $5/45$ (Metropolis $L = 24, 32$ only); C $0/54$ and $3/54$; E $1/6$ and
  $3/6$. Runs near the length cap have noisier $tau$ estimates: independent
  quick runs at the same nominal $(T_c, L = 32)$ gave $tau_(abs m)$ of 255
  (analysis A), 210 (analysis B) and about 142 (notebook) -- honest scatter of
  quick-mode estimators, one reason the full mode exists.
+ *Peaks coincide only within grid resolution.* $T_"peak"(c) = T_"peak"(tau)$
  was measured on a grid of spacing $0.031$; finite-size pseudocritical points
  are not the thermodynamic $T_c$.
+ *Observable dependence.* $z(E) < z(abs m)$ for Metropolis; literature
  $z approx 2.17$ refers to the order parameter. No reliable claim is made
  beyond the sizes actually simulated.
+ *Units.* Cluster $tau$ in sweep-equivalents ($x ⟨ K ⟩$); native
  updates, sweep-equivalents and wall-clock are separate columns in every CSV.
  The ACF figure uses native updates (annotated on the plot).
+ *Memory.* Peak RSS is comparable across algorithms; the only measured
  Metropolis disadvantage is storage-to-target ($approx 16x$). Compile times
  are quoted from fresh processes only.
+ *Environments are never mixed.* All shipped numbers are sandbox quick mode
  (host tag `e2b.local`, stamped on every figure and CSV row); local full-mode
  results must be regenerated and labelled separately.

= Reproduction

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                                 # 10 tests
.venv/bin/python scripts/run_benchmarks.py --quick         # sandbox-scale (~5 min)
.venv/bin/python scripts/run_benchmarks.py --full          # final numbers, local
.venv/bin/python scripts/run_benchmarks.py --only figures,presentation
.venv/bin/jupyter nbconvert --execute --inplace MCMC_Ising_Algorithmic_Overlaps.ipynb
.venv/bin/python -c "import typst; typst.compile('handout.typ', output='Critical_Slowing_Down_Handout.pdf', root='.')"
```

Results resume from `results/state.json`; `--fresh` starts over; `--seed N`
changes the base seed (each run derives an independent stream). Tests cover the
exact $4 times 4$ enumeration against all three samplers at $T = 2.3$, the
$N_"eff"$ formula, and $tau_"int"$ on a synthetic AR(1) chain with known
$tau = (1 + phi) / (2(1 - phi))$.

= References

+ E. Ising, *Beitrag zur Theorie des Ferromagnetismus*, Z. Phys. *31*, 253 (1925).
+ L. Onsager, *Crystal statistics. I. A two-dimensional model with an order-disorder
  transition*, Phys. Rev. *65*, 117 (1944).
+ N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller & E. Teller,
  *Equation of state calculations by fast computing machines*, J. Chem. Phys.
  *21*, 1087 (1953).
+ R. H. Swendsen & J.-S. Wang, *Nonuniversal critical dynamics in Monte Carlo
  simulations*, Phys. Rev. Lett. *58*, 86 (1987).
+ U. Wolff, *Collective Monte Carlo dynamics for the simulation of lattice field
  theory models*, Phys. Rev. Lett. *62*, 361 (1989).
+ A. D. Sokal, *Monte Carlo methods in statistical mechanics: foundations and
  new algorithms*, Cours de 3e cycle, Universite de Geneve (1989) -- origin of
  the automatic summation window used here.
+ W. Janke, *Monte Carlo methods for spin systems*, Phys. Rep. *384*, 1 (2003).
+ Two-dimensional Metropolis critical exponent $z = 2.1665(12)$ and cluster
  reference ranges: arXiv:1404.0209.
+ M. Pile, L. Deng & O. V. Shchur, *Overlap dynamics in the two-dimensional
  Ising model*, Phys. Rev. B *114*, 014101 (2026), arXiv:2604.10254 --
  cluster algorithms bypass the microscopic rearrangements that plague local
  updates; Metropolis dynamics in the critical region track the spin-flip
  (acceptance) frequency.