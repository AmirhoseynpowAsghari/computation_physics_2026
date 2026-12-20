"""Fresh-process memory measurement worker.

Run one algorithm/lattice condition in an isolated process so RSS and JIT
compilation are not shared with other algorithms.  JIT compilation is timed
and completed before the steady-state RSS baseline is recorded.

Outputs one JSON object on stdout.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

# Make repo root importable when invoked as a script.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _rss_bytes(proc, psutil):
    try:
        return int(proc.memory_info().rss)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--T", type=float, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--obs-samples", type=int, default=1000)
    ap.add_argument("--config-samples", type=int, default=100)
    args = ap.parse_args()

    import numpy as np
    import psutil
    import tracemalloc

    from ising.core import neighbors, run_updates, method_index

    method = method_index(args.method)
    proc = psutil.Process()
    result = {
        "L": args.L, "method": args.method, "T": args.T, "seed": args.seed,
        "updates": args.updates, "pid": os.getpid(),
    }

    # 1) JIT compilation (separate from steady state).  Compile the kernels
    #    used by this method on a tiny lattice, timing the first call.
    nn_small = neighbors(4)
    s_small = np.ones(16, dtype=np.int8)
    t0 = time.perf_counter()
    run_updates(s_small, nn_small, float(args.T), method, 1, args.seed)
    result["jit_compile_s"] = time.perf_counter() - t0

    # 2) Warm up target lattice (still before baseline RSS).
    nn = neighbors(args.L)
    s = np.ones(args.L * args.L, dtype=np.int8)
    t0 = time.perf_counter()
    run_updates(s, nn, float(args.T), method, 2, args.seed + 1)
    result["target_warmup_s"] = time.perf_counter() - t0

    gc.collect()
    base = proc.memory_info()
    result["baseline_rss_mb"] = base.rss / 2**20
    peak_wset = getattr(base, "peak_wset", None)
    result["baseline_peak_wset_mb"] = peak_wset / 2**20 if peak_wset else None

    # 3) Steady-state update loop: poll RSS in a background thread and trace
    #    Python/NumPy allocations with tracemalloc.
    stop = threading.Event()
    sampled = {"peak": base.rss}

    def poll():
        while not stop.is_set():
            r = _rss_bytes(proc, psutil)
            if r is not None and r > sampled["peak"]:
                sampled["peak"] = r
            time.sleep(0.001)

    th = threading.Thread(target=poll, daemon=True)
    tracemalloc.start()
    tracemalloc.reset_peak()
    th.start()
    t0 = time.perf_counter()
    c0 = time.process_time()
    run_updates(s, nn, float(args.T), method, int(args.updates), args.seed + 2)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    stop.set()
    th.join(timeout=1.0)
    cur_tm, peak_tm = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    after = proc.memory_info()
    result.update({
        "wall_s": wall,
        "cpu_s": cpu,
        "time_per_update_s": wall / args.updates,
        "cpu_per_update_s": cpu / args.updates,
        "ns_per_update": wall / args.updates * 1e9,
        "peak_rss_mb": sampled["peak"] / 2**20,
        "after_rss_mb": after.rss / 2**20,
        "working_rss_delta_mb": (sampled["peak"] - base.rss) / 2**20,
        "tracemalloc_peak_update_loop_kb": peak_tm / 2**10,
        "tracemalloc_current_update_loop_kb": cur_tm / 2**10,
        "peak_wset_mb": (getattr(after, "peak_wset", None) / 2**20
                         if getattr(after, "peak_wset", None) else None),
    })

    # 4) Trajectory storage measured explicitly in Python/NumPy buffers.
    #    Observable time series: E and |m| as float64 per sample.
    gc.collect()
    rss_before_obs = proc.memory_info().rss
    tracemalloc.start()
    tracemalloc.reset_peak()
    E = np.empty(args.obs_samples, dtype=np.float64)
    A = np.empty(args.obs_samples, dtype=np.float64)
    E[:] = 1.0
    A[:] = 0.5
    cur_obs, peak_obs = tracemalloc.get_traced_memory()
    rss_after_obs = proc.memory_info().rss
    tracemalloc.stop()
    result.update({
        "obs_samples": args.obs_samples,
        "obs_storage_expected_bytes": 2 * 8 * args.obs_samples,
        "obs_storage_tracemalloc_current_bytes": cur_obs,
        "obs_storage_tracemalloc_peak_bytes": peak_obs,
        "obs_storage_rss_delta_mb": (rss_after_obs - rss_before_obs) / 2**20,
    })
    del E, A
    gc.collect()

    # Full configurations: int8 per spin per stored sample.
    rss_before_cfg = proc.memory_info().rss
    tracemalloc.start()
    tracemalloc.reset_peak()
    cfgs = np.empty((args.config_samples, args.L * args.L), dtype=np.int8)
    cfgs[:] = 1
    cur_cfg, peak_cfg = tracemalloc.get_traced_memory()
    rss_after_cfg = proc.memory_info().rss
    tracemalloc.stop()
    result.update({
        "config_samples": args.config_samples,
        "config_storage_expected_bytes": args.L * args.L * args.config_samples,
        "config_storage_tracemalloc_current_bytes": cur_cfg,
        "config_storage_tracemalloc_peak_bytes": peak_cfg,
        "config_storage_rss_delta_mb": (rss_after_cfg - rss_before_cfg) / 2**20,
        "bytes_per_spin": 1,
    })
    del cfgs
    # Theoretical per-update kernel workspace arrays (from the kernel source):
    # Metropolis O(1); Wolff mask(bool N)+queue(int64 N); SW parent(int64 N)+
    # sizes(int64 N)+signs(int8 N).
    N = args.L * args.L
    key = {0: "metropolis", 1: "wolff", 2: "swendsen_wang"}[method]
    result["theoretical_workspace_bytes"] = {
        "metropolis": 0, "wolff": N * (1 + 8), "swendsen_wang": N * (8 + 8 + 1)
    }[key]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
