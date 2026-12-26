"""
4D hypercubic Ising model — Numba JIT kernels.

Conventions (match Lundow & Markström, arXiv:1202.3031):
  * J = k_B = 1, so the coupling is encoded purely in temperature T.
  * K = J / (k_B T) = 1 / T is the Boltzmann weight argument.
  * K_c = 0.1496947 +/- 5e-7  =>  T_c = 1/K_c ~ 6.68026.
  * Periodic boundary conditions on an L^4 lattice; 8 nearest neighbours.

Lattice geometry
----------------
Spins are indexed by a flattened site id 0 .. L^4 - 1.  The four
coordinates (x0, x1, x2, x3) each run 0 .. L-1.  Neighbour offsets are
the 8 signed unit vectors along each axis:

    (±1, 0, 0, 0), (0, ±1, 0, 0), (0, 0, ±1, 0), (0, 0, 0, ±1)

with each coordinate taken modulo L.

Energy normalisation
--------------------
The Hamiltonian is

    H = -J * sum_{<i,j>} s_i s_j,   J = 1,

where the sum runs over all distinct nearest-neighbour bonds.  With 8
neighbours per site and N = L^4 spins there are N_bonds = 4 * N bonds
(half of 8*N because each bond is shared).  Hence the energy per spin is

    E/N = -(1/N) * sum_{<i,j>} s_i s_j  ∈  [-4, 0]

at the extreme points: E/N = -4 for a fully aligned ferromagnet
(all s_i = +1 → every bond contributes -1, N_bonds = 4N → E = -4N);
E/N = 0 is approached in the infinite-temperature limit (each bond
random sign, average 0).

The Numba `energy4d` function below computes E/N by counting each bond
once (positive-direction neighbours only: +1 in each of the four axes),
giving exactly -4 * <s_i s_{i+δ}> (where δ runs over the 4 positive
unit vectors) which sits in [-4, 0].

Compatibility with the existing 2D codebase
--------------------------------------------
The public signatures mirror the 2D `ising.core` API so that the
`ising.sampling` runners (simulate, record_series, acf, tau_int, …)
can be called unmodified.  The only difference is the neighbour table
shape: (N, 8) instead of (N, 4), and the energy function uses the new
8-neighbour count.
"""

from numba import njit
import numpy as np


# ---------------------------------------------------------------------------
# Lattice geometry
# ---------------------------------------------------------------------------

def neighbors4d(L):
    """Return an (N, 8) array of nearest-neighbour indices for an L^4 lattice.

    Columns are, in order: +x0, -x0, +x1, -x1, +x2, -x2, +x3, -x3.
    Periodic boundary conditions on all four axes.

    Parameters
    ----------
    L : int
        Linear size of the hypercubic lattice.  Total spins N = L^4.

    Returns
    -------
    nn : ndarray of shape (L**4, 8), dtype=np.int64
    """
    N = L ** 4
    # Build the L×L×L×L index grid once.
    # We flatten in C order: index = x0*L^3 + x1*L^2 + x2*L + x3
    # Equivalently, np.arange(N).reshape(L,L,L,L) gives a 4D view.
    grid = np.arange(N, dtype=np.int64).reshape(L, L, L, L)

    def shift(ax, delta):
        """Return the grid shifted by +delta along axis `ax`, flattened."""
        return np.roll(grid, delta, axis=ax).ravel()

    # 8 neighbours: (+x0, -x0, +x1, -x1, +x2, -x2, +x3, -x3)
    return np.stack([
        shift(0,  1), shift(0, -1),
        shift(1,  1), shift(1, -1),
        shift(2,  1), shift(2, -1),
        shift(3,  1), shift(3, -1),
    ], axis=-1)


# ---------------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------------

@njit
def energy4d(s, nn):
    """Energy per spin E/N ∈ [-4, 0] for the 4D Ising model.

    Each of the 4 positive-direction bonds per site is counted once.
    The 4 negative-direction bonds are the same bonds counted from the
    neighbour's perspective, so we avoid double-counting.  Result:

        E/N = -(1/N) * sum_i sum_{δ in +x0,+x1,+x2,+x3} s_i * s_{i+δ}

    where δ runs over the 4 positive unit vectors (columns 0,2,4,6 of
    the neighbour table).

    Parameters
    ----------
    s : ndarray of shape (N,), dtype=np.int8  (spin values ±1)
    nn : ndarray of shape (N, 8), dtype=np.int64  (neighbour table)

    Returns
    -------
    e_per_spin : float  (E/N, in [-4, 0])
    """
    N = s.size
    e = 0.0
    # Columns 0, 2, 4, 6 are the positive-direction neighbours.
    for i in range(N):
        e -= s[i] * (s[nn[i, 0]] + s[nn[i, 2]] + s[nn[i, 4]] + s[nn[i, 6]])
    return e / N


@njit
def magnetization_abs(s):
    """Absolute magnetisation per spin |m| = |sum_i s_i| / N."""
    N = s.size
    m = 0
    for i in range(N):
        m += s[i]
    return abs(m) / N


# ---------------------------------------------------------------------------
# Monte Carlo updates (single sweep / single cluster)
# ---------------------------------------------------------------------------

@njit
def metropolis4d(s, nn, T):
    """One full-lattice Metropolis sweep (N single-spin proposals).

    Energy change for a single spin flip at site i:

        dE = 2 * s_i * sum_{k=0..7} s_{nn[i,k]}

    because flipping s_i → -s_i changes the contribution of the 8
    incident bonds from -s_i * s_j to +s_i * s_j, a change of 2*s_i*s_j
    per bond.

    Acceptance: Metropolis criterion; proposal accepted if
      - dE <= 0  (always), or
      - random() < exp(-dE / T)   (dE > 0)

    Parameters
    ----------
    s : ndarray of shape (N,), dtype=np.int8  (in/out)
    nn : ndarray of shape (N, 8), dtype=np.int64
    T : float  (temperature, k_B = 1)

    Returns
    -------
    acc_rate : float  (fraction of proposed flips accepted)
    """
    N = s.size
    accepted = 0
    for _ in range(N):
        i = np.random.randint(N)
        # sum over all 8 neighbours
        nb_sum = (s[nn[i, 0]] + s[nn[i, 1]] +
                  s[nn[i, 2]] + s[nn[i, 3]] +
                  s[nn[i, 4]] + s[nn[i, 5]] +
                  s[nn[i, 6]] + s[nn[i, 7]])
        dE = 2 * s[i] * nb_sum
        if dE <= 0:
            s[i] = -s[i]
            accepted += 1
        else:
            # dE is a multiple of 4 (since nb_sum is a sum of 8 ±1 terms,
            # always even, so 2*s_i*nb_sum is multiple of 4)
            if np.random.random() < np.exp(-dE / T):
                s[i] = -s[i]
                accepted += 1
    return accepted / N


@njit
def wolff4d(s, nn, T):
    """One Wolff single-cluster update on the 4D lattice.

    Cluster growth probability (Fortuin–Kasteleyn bond probability):

        p = 1 - exp(-2 * J / (k_B T)) = 1 - exp(-2 / T)   (J = 1)

    A seed site is chosen uniformly; the cluster is grown by adding
    aligned neighbours with probability p.  After growth, all spins in
    the cluster are flipped.

    Parameters
    ----------
    s : ndarray of shape (N,), dtype=np.int8  (in/out)
    nn : ndarray of shape (N, 8), dtype=np.int64
    T : float  (temperature)

    Returns
    -------
    mask : ndarray of shape (N,), dtype=np.bool_  (True for flipped sites)
    """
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
        for k in range(8):          # all 8 neighbours in 4D
            j = nn[i, k]
            if not mask[j] and s[j] == original and np.random.random() < p:
                mask[j] = True
                queue[tail] = j
                tail += 1

    # Flip the cluster
    for k in range(tail):
        i = queue[k]
        s[i] = -s[i]

    return mask


@njit
def seed_rng(seed):
    """Seed the Numba-RNG (called once at the start of a run)."""
    np.random.seed(seed)
