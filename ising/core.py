"""Core kernels for the 2D Ising model (J = k_B = 1, periodic square lattice).

Extracted verbatim from the notebook cells 3/5/7/9 so that scripts and tests
use exactly the same (validated) implementations.
"""

import numpy as np
from numba import njit


def neighbors(L):
    """(L*L, 4) array of nearest-neighbour indices: columns = up, down, left, right."""
    a = np.arange(L * L).reshape(L, L)
    return np.stack([np.roll(a, 1, 0), np.roll(a, -1, 0),
                     np.roll(a, 1, 1), np.roll(a, -1, 1)], axis=-1).reshape(-1, 4)


@njit
def energy(s, nn):
    """Energy per spin; each bond counted once (down and right neighbours)."""
    e = 0.
    for i in range(s.size):
        e -= s[i] * (s[nn[i, 1]] + s[nn[i, 3]])
    return e / s.size


@njit
def metropolis(s, nn, T):
    """One sweep = N single-spin proposals. Returns the acceptance rate."""
    p4, p8 = np.exp(-4 / T), np.exp(-8 / T)
    accepted = 0
    for _ in range(s.size):
        i = np.random.randint(s.size)
        dE = 2 * s[i] * (s[nn[i, 0]] + s[nn[i, 1]] + s[nn[i, 2]] + s[nn[i, 3]])
        if dE <= 0 or np.random.random() < (p4 if dE == 4 else p8):
            s[i] = -s[i]
            accepted += 1
    return accepted / s.size


@njit
def wolff(s, nn, T):
    """One single-cluster update. Returns the boolean cluster mask."""
    N = s.size
    p = 1 - np.exp(-2 / T)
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


@njit
def root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit
def swendsen_wang(s, nn, T):
    """One full-lattice Fortuin-Kasteleyn cluster update (in place)."""
    N = s.size
    p = 1 - np.exp(-2 / T)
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
        signs[i] = 1 if np.random.random() < .5 else -1
    for i in range(N):
        s[i] = signs[root(parent, i)]


@njit
def seed_rng(seed):
    np.random.seed(seed)
