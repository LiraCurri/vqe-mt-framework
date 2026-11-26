# vqe-mt-framework

Code for a study of which checks expose which faults in
Variational Quantum Eigensolver (VQE) programs.

## Contents

- `src/subjects.py`               Hamiltonian, symmetry operator, ansatz, exact reference energies
- `src/exact.py`                  exact expectation values
- `src/sampling.py`               expectation values estimated from measurement shots
- `src/seeds.py`                  derivation of all random seeds
- `src/vqe.py`                    one VQE run (SPSA) with every energy evaluation recorded
- `src/faults.py`                 fault operators on the ansatz and the initial state, and controls
- `src/measurement_faults.py`     fault operators on the Hamiltonian and the measurement path
- `src/relations.py`              valid relations on the circuit
- `src/hamiltonian_relations.py`  valid relations on the Hamiltonian
- `tests/`                        checks that the stated properties of the subject, faults,
                                  relations, sampling, seeds and runs hold

## Setup

Python 3.11. To run the tests:

    pip install qiskit==2.5.2 qiskit-aer==0.17.2 qiskit-algorithms==0.4.0 numpy scipy pytest

`requirements.txt` lists the full environment used on Windows.

## Running the tests

    python -m pytest