# vqe-fault-check-study

Code for a study of which checks expose which faults in
Variational Quantum Eigensolver programs.

- `src/`    subjects, fault operators, valid relations, exact evaluation
- `tests/`  verification that the stated properties of subjects, faults
            and relations hold in exact simulation

Run the checks:

    python -m pytest

Tested with Python 3.11 and Qiskit 2.5.2.