"""Cross-check of the sampled evaluation against Qiskit Aer.

The energy is computed here from Aer measurement counts by a separate,
direct calculation for the Ising chain, and compared with the estimates of
`sampled_expectations` at the same circuit, point and number of shots."""
import math

import numpy as np
import pytest
from qiskit_aer import AerSimulator
from scipy.stats import ks_2samp

from src.exact import bind, expectation
from src.sampling import sampled_expectations
from src.subjects import ising_ansatz, ising_hamiltonian

SHOTS = 2048
RUNS = 300


def aer_counts(circ, x_basis, seed):
    """Counts from Aer after measuring every qubit in the Z or the X basis."""
    qc = circ.copy()
    if x_basis:
        qc.h(range(qc.num_qubits))
    qc.measure_all()
    return AerSimulator(seed_simulator=seed).run(qc, shots=SHOTS).result().get_counts()


def aer_ising_energy(circ, n, seed):
    """Ising energy (J = h = 1) from two Aer runs. In a count key the
    rightmost character is qubit 0."""
    zz = 0.0
    for key, count in aer_counts(circ, False, 2 * seed).items():
        bits = [1 - 2 * int(c) for c in reversed(key)]
        zz += count * sum(bits[i] * bits[i + 1] for i in range(n - 1))
    x = 0.0
    for key, count in aer_counts(circ, True, 2 * seed + 1).items():
        x += count * sum(1 - 2 * int(c) for c in key)
    return -(zz + x) / SHOTS


@pytest.mark.parametrize("n,layers", [(4, 5), (6, 3)])
def test_energy_estimates_match_aer_in_distribution(n, layers):
    H, A = ising_hamiltonian(n), ising_ansatz(n, layers)
    theta = np.random.default_rng(5).uniform(-math.pi, math.pi, len(A.parameters))
    bound = bind(A, theta)
    ours = np.array([sampled_expectations(A, [H], theta, SHOTS, s)[0] for s in range(RUNS)])
    aer = np.array([aer_ising_energy(bound, n, s) for s in range(RUNS)])
    exact = expectation(A, H, theta)
    # both are centred on the exact energy
    assert abs(aer.mean() - exact) < 4 * aer.std(ddof=1) / math.sqrt(RUNS)
    assert abs(ours.mean() - exact) < 4 * ours.std(ddof=1) / math.sqrt(RUNS)
    # same spread, and no detectable difference between the two distributions
    assert 0.8 < ours.std(ddof=1) / aer.std(ddof=1) < 1.25
    assert ks_2samp(ours, aer).pvalue > 0.001
