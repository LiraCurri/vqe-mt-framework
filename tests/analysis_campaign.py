"""A small stored campaign with every kind of run and evaluation, shared by
the tests of the analysis. Executed once per test session."""
from src.campaign import characterizations, complete_runs, execute, fixed_evaluations, run_relations

NAME = "analysed"
ROOTS = dict(pilot=41, calibration=42, evaluation=43)
SUBJECT = dict(subject="ising", n_qubits=4, layers=1)
BUDGET, SHOTS = 6, 256
CHECKPOINT = 3
SECOND = dict(subject="h2", n_qubits=4, layers=1)       # a subject that reports further symmetry operators
SECOND_INSTANCES = [("A2", "A2", None), ("I1", "I1", None), ("M3", "M3", {})]
CALIBRATION, EVALUATION = 40, 6
INSTANCES = [("A1", "A1", None), ("A4", "A4", None), ("M1(term=0)", "M1", dict(term=0)), ("M7(group=0)", "M7", dict(group=0)),
             ("O3", "O3", {}), ("O4", "O4", {}), ("O8", "O8", {})]
NOISY_INSTANCES = [("A1", "A1", None), ("A6", "A6", None), ("C1", "C1", None)]
CONTROLLED_INSTANCES = [("A1", "A1", None), ("A6", "A6", None), ("C1", "C1", None), ("O4", "O4", {}), ("O8", "O8", {})]
FULL_RANGE_INSTANCES = [("A1", "A1", None), ("O3", "O3", {})]
PROGRAMS = [("A4", "A4", None), ("M3", "M3", {}), ("M6", "M6", {}), ("M7(group=0)", "M7", dict(group=0)),
            ("M1(term=3)", "M1", dict(term=3)), ("M2(term=0)", "M2", dict(term=0))]
RELATIONS = [("R9", "R9", dict(b=1.0)), ("R5(a=-1)", "R5", dict(a=-1.0)), ("R6a", "R6a", dict(order=[6, 5, 4, 3, 2, 1, 0])),
             ("R4", "R4", dict(perm=[1, 2, 3, 0])), ("NEG", "NEG", {})]
NOISY_RELATIONS = [("R2", "R2", {}), ("RC", "RC", {}), ("R4", "R4", dict(perm=[1, 2, 3, 0]))]


def tasks():
    runs = dict(campaign=NAME, block="1b", mode="shots", shots=SHOTS, budget=BUDGET, roots=ROOTS, checkpoints=(CHECKPOINT,), **SUBJECT)
    noisy = dict(runs, mode="noisy", noise="N1")
    second = dict(runs, **SECOND)
    at_fixed = dict(campaign=NAME, block="4b", mode="shots", shots=SHOTS, roots=ROOTS, parameter_points=5, **SUBJECT)
    return (complete_runs(points=range(CALIBRATION), set_name="calibration", **runs)
            + complete_runs(points=range(3), set_name="pilot", designs=(), valid_pairs=(), **runs)
            + complete_runs(points=range(EVALUATION), instances=INSTANCES, **runs)
            + complete_runs(points=range(CALIBRATION), set_name="calibration", **noisy)
            + complete_runs(points=range(4), instances=NOISY_INSTANCES, **noisy)
            + complete_runs(points=range(CALIBRATION), set_name="calibration", **second)
            + complete_runs(points=range(4), instances=SECOND_INSTANCES, **second)
            + complete_runs(**dict(runs, mode="exact", shots=0, checkpoints=()), points=range(3), designs=("optimizer-shared",),
                            instances=[("A4", "A4", None), ("O3", "O3", {})])
            + run_relations(NAME, mode="shots", shots=SHOTS, budget=BUDGET, points=range(3), roots=ROOTS,
                            operators=("O1", "O4", "O8"), **SUBJECT)
            + fixed_evaluations(points=range(CALIBRATION), set_name="calibration", **at_fixed)
            + fixed_evaluations(points=range(5), programs=PROGRAMS, relations=RELATIONS, **at_fixed)
            + fixed_evaluations(**dict(at_fixed, mode="noisy", noise="N1"), points=range(2), relations=NOISY_RELATIONS)
            + fixed_evaluations(**dict(at_fixed, mode="exact", shots=0), points=range(2), programs=PROGRAMS[1:2], relations=RELATIONS[:2])
            + characterizations(NAME, points=range(EVALUATION), roots=ROOTS, instances=INSTANCES[:3], starts=1, **SUBJECT)
            + complete_runs(**dict(runs, block="3c", checkpoints=()), points=range(3), designs=("controlled",), valid_pairs=("R0", "R1"),
                            instances=CONTROLLED_INSTANCES)
            + complete_runs(**dict(runs, block="3", checkpoints=(), settings="full-range"), points=range(CALIBRATION),
                            set_name="calibration", designs=("optimizer-shared",))
            + complete_runs(**dict(runs, block="3", checkpoints=(), settings="full-range"), points=range(EVALUATION),
                            designs=("optimizer-shared",), valid_pairs=("R0",), instances=FULL_RANGE_INSTANCES))


def build(results):
    outcome = execute(tasks(), results)
    assert outcome.complete, outcome.failed[:1]
    return results
