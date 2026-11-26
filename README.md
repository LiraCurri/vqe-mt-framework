# vqe-mt-framework

Code for a study of which checks expose which faults in
Variational Quantum Eigensolver (VQE) programs.

## Contents

- `src/subjects.py`   Hamiltonian, symmetry operator, ansatz, exact reference energies
- `src/faults.py`     fault operators
- `src/relations.py`  valid relations (transformations that leave the energy unchanged)
- `src/exact.py`      exact expectation values
- `tests/`            checks, in exact simulation, that the stated properties
                      of the subject, faults and relations hold

## Setup

Python 3.11. To run the tests:

    pip install qiskit==2.5.2 numpy scipy pytest

`requirements.txt` lists the full environment used on Windows.

## Running the tests

    python -m pytest
