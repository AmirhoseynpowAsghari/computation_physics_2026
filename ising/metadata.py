"""Hardware/software metadata recorded with every benchmark (task requirement)."""

import os
import platform
import socket
import subprocess
import sys
import time


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _total_ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        return None


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def collect_metadata(mode, seed, extra=None):
    """Snapshot of the environment a run was produced on.

    ``mode`` is 'quick' or 'full'; the hostname labels results so sandbox and
    local numbers are never mixed without a label (task requirement).
    """
    import numba
    import matplotlib
    import numpy

    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "seed": seed,
        "hostname": socket.gethostname(),
        "label": f"{mode}@{socket.gethostname()}",
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "numba": numba.__version__,
        "matplotlib": matplotlib.__version__,
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": _total_ram_gb(),
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                      "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "git_commit": _git_commit(),
    }
    if extra:
        meta.update(extra)
    return meta
