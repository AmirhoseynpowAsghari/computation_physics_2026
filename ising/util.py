"""Metadata, file helpers, and resumable checkpoints."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _cpu_name():
    system = platform.system()
    try:
        if system == "Windows":
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if system == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            )
            return out.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def _git_branch():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_metadata(mode=None, seed=None, label="sandbox"):
    """Record hardware/software metadata for every benchmark run."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_gb = vm.total / 2**30
        phys = psutil.cpu_count(logical=False)
        logi = psutil.cpu_count(logical=True)
    except Exception:
        ram_gb = phys = logi = None
    try:
        import numba
        numba_version = numba.__version__
        numba_threads = int(numba.get_num_threads())
    except Exception:
        numba_version = None
        numba_threads = None
    try:
        import matplotlib
        mpl_version = matplotlib.__version__
    except Exception:
        mpl_version = None
    env_threads = {
        k: os.environ.get(k)
        for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "MKL_NUM_THREADS")
    }
    return {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "seed": seed,
        "result_label": label,
        "hostname": platform.node(),
        "os": platform.platform(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "cpu_model": _cpu_name(),
        "physical_cores": phys,
        "logical_cores": logi,
        "ram_gb": round(ram_gb, 3) if ram_gb else None,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "numba": numba_version,
        "matplotlib": mpl_version,
        "psutil": _version("psutil"),
        "numba_threads": numba_threads,
        "parallel_execution": False,
        "thread_env": env_threads,
        "git_commit": _git_commit(),
        "git_branch": _git_branch(),
    }


def _version(name):
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class CheckpointStore:
    """One JSON file per completed run; resume skips existing keys."""

    def __init__(self, root, force=False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.force = bool(force)
        self.hits = 0
        self.writes = 0

    def _path(self, key):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))
        return self.root / f"{safe}.json"

    def get(self, key):
        p = self._path(key)
        if not self.force and p.exists():
            try:
                rec = load_json(p)
                self.hits += 1
                return rec
            except Exception:
                return None
        return None

    def put(self, key, record):
        save_json(self._path(key), record)
        self.writes += 1
        return record

    def run_or_load(self, key, fn):
        rec = self.get(key)
        if rec is not None:
            return rec
        rec = fn()
        self.put(key, rec)
        return rec
