"""Run critical-slowing-down benchmarks in quick or full mode.

Examples
--------
Quick mode (CI / sandbox, < 5 min):
    python scripts/run_benchmarks.py --quick

Full mode (publication-quality, long; resumable):
    python scripts/run_benchmarks.py --full --time-budget 21600

Every completed run is checkpointed under results/checkpoints/<mode>/ and
skipped on the next invocation, so an interrupted run resumes where it
stopped.  Use --force to recompute from scratch.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

# Single-threaded by default; set before importing NumPy/Numba.
for _var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from ising.core import (
    TC, NAMES, METHOD_KEYS, SEED, neighbors, run_updates, simulate_detailed,
    metropolis, wolff, swendsen_wang, trajectory,
)
from ising.experiments import (
    MODES, Budget, TimeBudgetExceeded, CheckpointStore, collect_metadata, save_json,
    run_tau_vs_T, run_tau_vs_L, run_timing, aggregate_benchmark, fit_tau_exponents,
    fit_cost_exponents, run_memory, build_memory_summary, run_lowT_control,
    run_validation, run_equilibrium, run_acf_Tc, run_wolff_snapshot, run_animation,
    derive_seed,
)


def measure_jit_compilation():
    """Time first-call Numba compilation of each kernel, separately from timing."""
    out = {}
    nn = neighbors(4)
    kernels = {"metropolis": metropolis, "wolff": wolff,
               "swendsen_wang": swendsen_wang}
    out["kernels_first_call_s"] = {}
    for mk, fn in kernels.items():
        s = np.ones(16, dtype=np.int8)
        t0 = time.perf_counter()
        fn(s, nn, float(TC))
        out["kernels_first_call_s"][mk] = time.perf_counter() - t0

    t0 = time.perf_counter()
    run_updates(np.ones(16, dtype=np.int8), nn, float(TC), 0, 1, 1)
    out["run_updates_loop_first_call_s"] = time.perf_counter() - t0

    out["simulate_detailed_first_call_s"] = {}
    for m_idx in range(3):
        t0 = time.perf_counter()
        simulate_detailed(4, nn, float(TC), m_idx, 0, 1, 1, 2 + m_idx)
        out["simulate_detailed_first_call_s"][METHOD_KEYS[m_idx]] = time.perf_counter() - t0

    s0 = np.ones(16, dtype=np.int8)
    t0 = time.perf_counter()
    trajectory(nn, float(TC), s0, 1, 3)
    out["trajectory_first_call_s"] = time.perf_counter() - t0
    out["note"] = ("first call per kernel; simulation/timing measurements start after "
                   "this warm-up and exclude JIT compilation")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_const", const="quick", dest="mode",
                   help="quick preliminary mode (< 5 min)")
    g.add_argument("--full", action="store_const", const="full", dest="mode",
                   help="full publication-quality mode (long, resumable)")
    ap.add_argument("--seed", type=int, default=SEED, help="base seed")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="wall-clock budget in seconds (default: mode default)")
    ap.add_argument("--force", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--include-64", action="store_true",
                    help="full mode only: also include L=64 (expensive; disabled by default)")
    ap.add_argument("--only", default=None,
                    help="comma-separated subset of analyses (debugging only)")
    args = ap.parse_args(argv)

    mode = args.mode
    cfg = dict(MODES[mode])
    if args.include_64:
        for key in ("tau_sizes", "memory_Ls"):
            if 64 not in cfg[key]:
                cfg[key] = sorted(cfg[key] + [64])
    base_seed = int(args.seed)
    budget_s = cfg["time_budget_default"] if args.time_budget is None else args.time_budget
    if args.time_budget == 0:
        budget_s = 0.0
    budget = Budget(budget_s)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    store = CheckpointStore(results_dir / "checkpoints" / mode, force=args.force)

    meta = collect_metadata(mode=mode, seed=base_seed, label=cfg["label"])
    meta["config"] = cfg
    meta["time_budget_s"] = budget_s
    meta["jit_compile"] = measure_jit_compilation()
    meta["thread_env"] = {k: os.environ.get(k) for k in
                          ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    meta["numba_threads"] = int(__import__("numba").get_num_threads())
    meta["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(results_dir / f"metadata_{mode}.json", meta)
    print(f"[{mode}] metadata saved; time budget {budget_s} s", flush=True)

    only = set(args.only.split(",")) if args.only else None
    def wanted(name):
        return only is None or name in only

    status = {}
    state = {"tauTc": None, "timingTc": None, "benchTc": None, "perseedTc": None,
             "tauHot": None, "timingHot": None, "benchHot": None,
             "perseedHot": None, "memory": None, "tauT": None}

    steps = [
        ("validation", lambda: run_validation(cfg, store, budget, base_seed)),
        ("equilibrium", lambda: run_equilibrium(cfg, store, budget, base_seed)),
        ("tau_L_Tc", lambda: state.__setitem__("tauTc", run_tau_vs_L(cfg, store, budget, base_seed, "Tc", float(TC)))),
        ("timing_Tc", lambda: state.__setitem__("timingTc", run_timing(cfg, store, budget, base_seed, "Tc", float(TC)))),
        ("bench_Tc", lambda: _do_bench(state, cfg, store, budget, float(TC), "Tc", base_seed)),
        ("tau_L_hot", lambda: state.__setitem__("tauHot", run_tau_vs_L(cfg, store, budget, base_seed, "hot35", float(cfg["hot_T"])))),
        ("timing_hot", lambda: state.__setitem__("timingHot", run_timing(cfg, store, budget, base_seed, "hot35", float(cfg["hot_T"])))),
        ("bench_hot", lambda: _do_bench(state, cfg, store, budget, float(cfg["hot_T"]), "hot35", base_seed, hot=True)),
        ("fits_Tc", lambda: fit_tau_exponents(cfg, state["tauTc"], "Tc", "Tc") if state["tauTc"] else None),
        ("fits_hot", lambda: fit_tau_exponents(cfg, state["tauHot"], "hot35", "hot35") if state["tauHot"] else None),
        ("cost_fits", lambda: fit_cost_exponents(cfg, state["perseedTc"], "Tc", base_seed) if state["perseedTc"] else None),
        ("cost_fits_hot", lambda: fit_cost_exponents(cfg, state["perseedHot"], "hot35", base_seed) if state["perseedHot"] else None),
        ("memory", lambda: state.__setitem__("memory", run_memory(cfg, store, budget, base_seed))),
        ("memory_summary", lambda: build_memory_summary(cfg, state["memory"], state["tauTc"]) if state["memory"] and state["tauTc"] else None),
        ("tau_T", lambda: state.__setitem__("tauT", run_tau_vs_T(cfg, store, budget, base_seed))),
        ("lowT_control", lambda: run_lowT_control(cfg, store, budget, base_seed)),
        ("acf_Tc", lambda: run_acf_Tc(cfg, store, budget, base_seed)),
        ("wolff_snapshot", lambda: run_wolff_snapshot(cfg, store, budget, base_seed)),
        ("animation", lambda: _do_animation(cfg, store, budget, base_seed, state)),
    ]

    for name, fn in steps:
        if not wanted(name):
            status[name] = "not_requested"
            continue
        budget.require(name)
        try:
            t0 = time.perf_counter()
            fn()
            status[name] = "done"
            print(f"[{mode}] {name}: done ({time.perf_counter() - t0:.1f} s, "
                  f"elapsed {budget.elapsed():.1f} s, ckpt hits={store.hits})", flush=True)
        except TimeBudgetExceeded as exc:
            status[name] = "skipped_time_budget"
            print(f"[{mode}] {name}: SKIPPED ({exc})", flush=True)
            # do not break: remaining steps will immediately hit the same check;
            # mark them and finish quickly.
        except Exception as exc:
            status[name] = f"error: {type(exc).__name__}: {exc}"
            print(f"[{mode}] {name}: ERROR {exc}", flush=True)
            traceback.print_exc()

    meta["status"] = status
    meta["elapsed_s"] = budget.elapsed()
    meta["checkpoint_hits"] = store.hits
    meta["checkpoint_writes"] = store.writes
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(results_dir / f"metadata_{mode}.json", meta)
    print(f"[{mode}] finished in {budget.elapsed():.1f} s; status={status}", flush=True)

    if not args.skip_figures:
        import subprocess
        cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"),
                             "--mode", mode], cwd=str(ROOT))
        if cp.returncode != 0:
            print(f"[{mode}] figure generation returned code {cp.returncode}", flush=True)

    # Non-zero only on unexpected errors (not on budget skips; resume works).
    if any(str(v).startswith("error:") for v in status.values()):
        return 1
    return 0


def _do_bench(state, cfg, store, budget, T, tag, base_seed, hot=False):
    tau_rows = state["tauHot"] if hot else state["tauTc"]
    timing_rows = state["timingHot"] if hot else state["timingTc"]
    if not tau_rows or not timing_rows:
        raise RuntimeError(f"missing tau/timing rows for {tag}")
    bench, perseed = aggregate_benchmark(cfg, tau_rows, timing_rows, T, tag, base_seed)
    if hot:
        state["benchHot"], state["perseedHot"] = bench, perseed
    else:
        state["benchTc"], state["perseedTc"] = bench, perseed


def _do_animation(cfg, store, budget, base_seed, state):
    L = int(cfg["anim_L"])
    def tau_from(rows, tag):
        if not rows:
            return float("nan")
        vals = [float(r["tau_M_native_mean"]) for r in rows
                if int(r["L"]) == L and r["method_key"] == "metropolis"]
        return vals[0] if vals else float("nan")
    tau_Tc = tau_from(state["benchTc"], "Tc")
    tau_hot = tau_from(state["benchHot"], "hot35")
    if not np.isfinite(tau_Tc) or not np.isfinite(tau_hot):
        raise RuntimeError(f"animation needs Metropolis tau_M at L={L} (Tc + hot)")
    run_animation(cfg, store, budget, base_seed, tau_Tc, tau_hot)


if __name__ == "__main__":
    sys.exit(main())
