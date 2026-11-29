# vqe-mt-framework

Code for a study of which checks expose which faults in
Variational Quantum Eigensolver (VQE) programs.

## Contents

- `src/subjects.py`               Ising chain: Hamiltonian, symmetry operator, ansatz, exact reference energies
- `src/h2.py`                     hydrogen molecule: Hamiltonian, symmetry operators, reference state, ansatz
- `src/xxz.py`                    XXZ chain: Hamiltonian, symmetry operators, reference state, ansatz
- `src/exact.py`                  exact expectation values
- `src/sampling.py`               expectation values estimated from measurement shots
- `src/noise.py`                  gate and readout noise for the measurement path
- `src/seeds.py`                  derivation of all random seeds
- `src/vqe.py`                    one VQE run (SPSA) with every energy evaluation recorded
- `src/faults.py`                 fault operators on the ansatz and the initial state, and controls
- `src/measurement_faults.py`     fault operators on the Hamiltonian and the measurement path
- `src/optimizer_faults.py`       fault operators on the optimizer loop
- `src/relations.py`              valid relations on the circuit
- `src/hamiltonian_relations.py`  valid relations on the Hamiltonian
- `src/optimizer_relations.py`    valid relations between complete runs
- `src/optimizer_checks.py`       consistency of a recorded run with the SPSA update rule
- `src/instances.py`              placement of fault instances
- `src/labels.py`                 properties of each fault instance, by bound or by exhibited point
- `src/ising_properties.py`       properties of the fault operators on the Ising chain
- `src/h2_properties.py`          properties of the fault operators on the hydrogen molecule
- `src/xxz_properties.py`         properties of the fault operators on the XXZ chain
- `src/signals.py`                signals of a two-run comparison, fixed-parameter statistics, decision threshold
- `src/tolerance.py`              decision rules whose tolerance comes from the program under test
- `src/baselines.py`              checks taken from the literature, used as baselines
- `tests/`                        checks that the stated properties of the subjects, faults,
                                  relations, sampling, noise, seeds, runs,signals, decision rules and baselines hold".

## Setup

Python 3.12. To run the tests:

    pip install qiskit==2.5.2 qiskit-aer==0.17.2 qiskit-algorithms==0.4.0 numpy scipy pytest

`requirements.txt` lists the full environment used on Windows.

## Running the tests

    python -m pytest
