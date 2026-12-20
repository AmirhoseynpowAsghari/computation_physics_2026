"""Numba kernels for the 2D Ising model and reproducible simulation wrappers.

The kernels ``neighbors``, ``energy``, ``metropolis``, ``wolff`` and
``swendsen_wang`` preserve the algorithm definitions from the original
notebook (cell indices 3, 5, 7 and 9):

* ``metropolis(s, nn, T)``  -- one sweep (N single-spin proposals), returns acceptance.
* ``wolff(s, nn, T)``       -- one cluster flip, returns boolean membership mask.
* ``swendsen_wang(s, nn, T)`` -- one full-lattice cluster update (union-find FK clusters).

Python-level wrappers always seed Numba's RNG explicitly.  The Numba RNG is a
process-global state, so all runs are intentionally single-threaded.
"""
from __future__ import annotations

import numpy as np
from numba import njit

TC = 2.0 / np.log(1.0 + np.sqrt(2.0))
NAMES = ["Metropolis", "Wolff", "Swendsen-Wang"]
# ASCII aliases useful for file names / columns
METHOD_KEYS = ["metropolis", "wolff", "swendsen_wang"]
SEED = 2026


def neighbors(L: int) -> np.ndarray:
    """Periodic 4-neighbour table, shape (L*L, 4): up, down, right, left."""
    a = np.arange(L * L).reshape(L, L)
    return np.stack(
        [np.roll(a, 1, 0), np.roll(a, -1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)],
        axis=-1,
    ).reshape(-1, 4)


@njit(cache=False)
def energy(s, nn):
    """Energy per spin.  Each undirected bond is counted once (down + right)."""
    e = 0.0
    for i in range(s.size):
        e -= s[i] * (s[nn[i, 1]] + s[nn[i, 3]])
    return e / s.size


@njit(cache=False)
def metropolis(s, nn, T):
    """One Metropolis sweep: N single-spin proposals with replacement."""
    p4, p8 = np.exp(-4.0 / T), np.exp(-8.0 / T)
    accepted = 0
    for _ in range(s.size):
        i = np.random.randint(s.size)
        dE = 2 * s[i] * (
            s[nn[i, 0]] + s[nn[i, 1]] + s[nn[i, 2]] + s[nn[i, 3]]
        )
        if dE <= 0 or np.random.random() < (p4 if dE == 4 else p8):
            s[i] = -s[i]
            accepted += 1
    return accepted / s.size


@njit(cache=False)
def wolff(s, nn, T):
    """One Wolff cluster update; returns the boolean cluster membership mask."""
    N = s.size
    p = 1.0 - np.exp(-2.0 / T)
    seed = np.random.randint(N)
    original = s[seed]
    mask = np.zeros(N, dtype=np.bool_)
    queue = np.empty(N, dtype=np.int64)
    mask[seed] = True
    queue[0] = seed
    head = 0
    tail = 1
    while head < tail:
        i = queue[head]
        head += 1
        for k in range(4):
            j = nn[i, k]
            if not mask[j] and s[j] == original and np.random.random() < p:
                mask[j] = True
                queue[tail] = j
                tail += 1
    for k in range(tail):
        i = queue[k]
        s[i] = -s[i]
    return mask


@njit(cache=False)
def root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=False)
def swendsen_wang(s, nn, T):
    """One Swendsen-Wang update (FK clusters identified by union-find)."""
    N = s.size
    p = 1.0 - np.exp(-2.0 / T)
    parent = np.arange(N)
    sizes = np.ones(N, dtype=np.int64)
    for i in range(N):
        for k in (1, 3):  # each bond once: down and right
            j = nn[i, k]
            if s[i] == s[j] and np.random.random() < p:
                a, b = root(parent, i), root(parent, j)
                if a != b:
                    if sizes[a] < sizes[b]:
                        a, b = b, a
                    parent[b] = a
                    sizes[a] += sizes[b]
    signs = np.empty(N, dtype=np.int8)
    for i in range(N):
        signs[i] = 1 if np.random.random() < 0.5 else -1
    for i in range(N):
        s[i] = signs[root(parent, i)]


@njit(cache=False)
def seed_rng(seed):
    np.random.seed(np.int64(seed) % (2**32))


def method_index(method) -> int:
    """Accept 0/1/2, full names ('Swendsen-Wang') or file keys."""
    if isinstance(method, (int, np.integer)):
        m = int(method)
        if m not in (0, 1, 2):
            raise ValueError(f"unknown method index {m}")
        return m
    key = str(method).strip().lower().replace("–", "-").replace("_", "-")
    table = {
        "metropolis": 0,
        "wolff": 1,
        "swendsen-wang": 2,
        "swendsenwang": 2,
        "sw": 2,
    }
    if key not in table:
        raise ValueError(f"unknown method {method!r}")
    return table[key]


def make_state(L: int, seed: int | None = None, ordered: bool = True) -> np.ndarray:
    """Return an int8 spin configuration (ordered or random)."""
    if ordered or seed is None:
        return np.ones(L * L, dtype=np.int8)
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=L * L)


def _one_update(s, nn, T, method):
    if method == 0:
        return metropolis(s, nn, T)
    if method == 1:
        return wolff(s, nn, T)
    return swendsen_wang(s, nn, T)


def equilibrate(s, nn, T, method, thermal, seed):
    """Run ``thermal`` native updates in place with an explicit seed."""
    method = method_index(method)
    seed_rng(seed)
    for _ in range(int(thermal)):
        _one_update(s, nn, T, method)
    return s


@njit(cache=False)
def run_updates(s, nn, T, method, n_updates, seed):
    """Run ``n_updates`` native updates in place; returns mean Metropolis acceptance.

    Used for pure-update timing so Python call overhead is negligible.
    """
    np.random.seed(np.int64(seed) % (2**32))
    acc = 0.0
    for _ in range(n_updates):
        if method == 0:
            acc += metropolis(s, nn, T)
        elif method == 1:
            wolff(s, nn, T)
        else:
            swendsen_wang(s, nn, T)
    return acc / n_updates if method == 0 else np.nan


@njit(cache=False)
def simulate_detailed(L, nn, T, method, thermal, samples, lag, seed):
    """Sample a chain and return all per-sample observables.

    Returns six float64 arrays of length ``samples``:

    ``E``         energy per spin ``energy(s, nn)``
    ``absM``      absolute magnetization ``|mean(s)|``
    ``U_spin``    spin overlap ``mean(old == s)`` -- SAME definition for all methods
    ``U_cluster`` Wolff cluster-mask overlap ``mean(old_mask & last_mask)``
                  (NaN for Metropolis and Swendsen-Wang -- Wolff-only output)
    ``A``         Metropolis acceptance averaged over the ``lag`` updates (NaN otherwise)
    ``K``         Wolff mean cluster fraction ``mean(mask)`` of the last update
                  (NaN for Metropolis and Swendsen-Wang)

    Every call seeds Numba's RNG with ``seed``.  One sample = ``lag`` native
    updates (one Metropolis sweep, one Wolff cluster flip, or one SW sweep).
    """
    np.random.seed(np.int64(seed) % (2**32))
    N = L * L
    s = np.ones(N, dtype=np.int8)
    last_mask = np.zeros(N, dtype=np.bool_)
    for _ in range(thermal):
        if method == 0:
            metropolis(s, nn, T)
        elif method == 1:
            last_mask = wolff(s, nn, T)
        else:
            swendsen_wang(s, nn, T)

    E = np.empty(samples)
    absM = np.empty(samples)
    U_spin = np.empty(samples)
    U_cluster = np.full(samples, np.nan)
    A = np.full(samples, np.nan)
    K = np.full(samples, np.nan)

    for t in range(samples):
        old = s.copy()
        old_mask = last_mask.copy()
        acc = 0.0
        for _ in range(lag):
            if method == 0:
                acc += metropolis(s, nn, T)
            elif method == 1:
                last_mask = wolff(s, nn, T)
            else:
                swendsen_wang(s, nn, T)

        # Spin overlap for ALL algorithms (fixes the old Wolff-only cluster overlap).
        equal = 0
        for i in range(N):
            if old[i] == s[i]:
                equal += 1
        U_spin[t] = equal / N

        if method == 1:
            inter = 0
            ksum = 0
            for i in range(N):
                if last_mask[i]:
                    ksum += 1
                if old_mask[i] and last_mask[i]:
                    inter += 1
            U_cluster[t] = inter / N
            K[t] = ksum / N

        if method == 0:
            A[t] = acc / lag
        E[t] = energy(s, nn)
        m = 0.0
        for i in range(N):
            m += s[i]
        absM[t] = abs(m) / N
    return E, absM, U_spin, U_cluster, A, K


@njit(cache=False)
def trajectory(nn, T, s0, n, seed):
    """Metropolis trajectory: configurations, signed/abs magnetization, acceptance."""
    np.random.seed(np.int64(seed) % (2**32))
    s = s0.copy()
    N = s.size
    lat = np.empty((n, N), dtype=np.int8)
    M = np.empty(n)
    absM = np.empty(n)
    A = np.empty(n)
    for t in range(n):
        A[t] = metropolis(s, nn, T)
        m = 0.0
        for i in range(N):
            m += s[i]
        M[t] = m / N
        absM[t] = abs(m) / N
        lat[t] = s
    return lat, M, absM, A


def simulate(L, nn, T, method, thermal, samples, lag, seed):
    """Backward-compatible wrapper returning ``(E, M, U, A, K)``.

    ``U`` is now the **spin overlap** for all three methods.  Use
    :func:`simulate_detailed` to also get the Wolff-only cluster overlap.
    ``M`` is ``|m|`` (absolute magnetization), never signed ``m``.
    """
    E, absM, U, _Uc, A, K = simulate_detailed(
        L, nn, float(T), method_index(method), int(thermal), int(samples),
        int(lag), int(seed),
    )
    return E, absM, U, A, K
