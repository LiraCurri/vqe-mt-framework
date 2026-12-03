"""The pilot analysed as a study: pilot points that play the calibration and
evaluation sets, and labels of Block 0 taken from another campaign."""
import csv
import io
import json

import numpy as np
import pytest

from src import analysis as an
from src import inference, report, signals
from src.campaign import characterizations, complete_runs, execute, fixed_evaluations

ROOTS = dict(pilot=51, calibration=52, evaluation=53)
SUBJECT = dict(subject="ising", n_qubits=4, layers=1)
RUNS = dict(block="1b", mode="shots", shots=256, budget=6, roots=ROOTS, **SUBJECT)
FIXED = dict(block="1a", mode="shots", shots=256, roots=ROOTS, parameter_points=5, **SUBJECT)
INSTANCES = [("A1", "A1", None), ("A4", "A4", None), ("M1(term=0)", "M1", dict(term=0)), ("O3", "O3", {})]
EVALUATION, CALIBRATION = range(3), range(5, 45)     # 40: enough for each half of Combined at 0.025
SPLIT = an.PilotSplit((0, 2), (5, 44))


def runs(campaign):
    return (complete_runs(campaign, points=EVALUATION, set_name="pilot", instances=INSTANCES, valid_pairs=(), **RUNS)
            + complete_runs(campaign, points=CALIBRATION, set_name="pilot", valid_pairs=("R0",), **RUNS)
            + fixed_evaluations(campaign, points=EVALUATION, set_name="pilot", programs=[("A1", "A1", None), ("A4", "A4", None)], **FIXED)
            + fixed_evaluations(campaign, points=CALIBRATION, set_name="pilot", **FIXED))


def labels(campaign, instances=INSTANCES[:3], roots=ROOTS, settings="primary"):
    return characterizations(campaign, points=EVALUATION, roots=roots, set_name="pilot", instances=instances, starts=1,
                             settings=settings, **SUBJECT)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    base = tmp_path_factory.mktemp("pilot")
    assert execute(runs("pil"), base / "runs").complete
    assert execute(labels("lab"), base / "labels").complete
    return base


@pytest.fixture(scope="module")
def view(stored):
    return an.pilot_view(an.Store(stored / "runs", "pil"), SPLIT, an.Store(stored / "labels", "lab"))


RUN_CELL = an.Cell("pil", "1b", "ising", 4, 1, "shots", "", 6, 256)
FIXED_CELL = an.Cell("pil", "1a", "ising", 4, 1, "shots", "", 0, 256)


def test_the_split_is_checked():
    with pytest.raises(ValueError, match="overlap"):
        an.PilotSplit((0, 10), (5, 44))
    with pytest.raises(ValueError, match="first not above last"):
        an.PilotSplit((3, 2), (5, 44))
    assert SPLIT.role(2) == "evaluation" and SPLIT.role(5) == "calibration" and SPLIT.role(3) is None


def test_pilot_points_play_the_two_sets(view):
    assert view.points(RUN_CELL, "evaluation") == [0, 1, 2] and view.points(RUN_CELL, "calibration") == list(CALIBRATION)
    assert view.points(FIXED_CELL, "calibration") == list(CALIBRATION) and not view.identities(RUN_CELL, "pilot")
    rows = an.regression_runs(view, RUN_CELL)
    assert {row["point"] for row in rows} == {0, 1, 2} and {row["run"] for row in rows} == {"A1", "A4", "M1(term=0)", "O3"}
    assert all(row["calibration_pairs"] == 40 and row["flags"]["final"] is not None for row in rows)
    fixed_rows = an.regression_fixed(view, FIXED_CELL)
    assert {row["run"] for row in fixed_rows} == {"A1", "A4", "FF+R0"} and all(row["calibration_pairs"] == 40 for row in fixed_rows)


def test_thresholds_come_from_the_calibration_points_only(stored, view):
    raw = an.Store(stored / "runs", "pil")
    for design in an.DESIGNS:
        pairs = [(raw.get(RUN_CELL.identity("pilot", p, "source", "source")), raw.get(RUN_CELL.identity("pilot", p, design, "R0")))
                 for p in CALIBRATION]
        expected = signals.threshold([an.pair_scores(a, b)["final"] for a, b in pairs], 0.05)
        assert an._calibration(view, RUN_CELL, design).cut("final", 0.05) == expected


def test_labels_are_taken_from_the_other_campaign_and_attached(stored, view):
    lab = an.Store(stored / "labels", "lab")
    rows = {(row["point"], row["design"], row["run"]): row for row in an.regression_runs(view, RUN_CELL)}
    for point in EVALUATION:
        stored_label = lab.get(an.Cell("lab", "0", "ising", 4, 1, "exact").identity("pilot", point, "labels", "A4"))
        assert rows[(point, "independent", "A4")]["labels"] == dict(of="circuit", **stored_label.labels)
        assert rows[(point, "independent", "O3")]["labels"] is None, "optimizer faults have no labels"
        assert rows[(point, "optimizer-shared", "M1(term=0)")]["labels"]["of"] == "measurement", "stored once, at point 0"
    fixed_rows = [row for row in an.regression_fixed(view, FIXED_CELL) if row["run"] == "A4"]
    assert len(fixed_rows) == 3 and all(row["labels"]["of"] == "circuit" for row in fixed_rows)


def test_a_label_of_another_instance_root_or_width_refuses_the_view(stored):
    raw = an.Store(stored / "runs", "pil")
    assert execute(labels("other", instances=[("A4", "A1", None)]), stored / "other").complete
    with pytest.raises(ValueError, match="describes another instance"):
        an.pilot_view(raw, SPLIT, an.Store(stored / "other", "other"))
    assert execute(labels("root", roots=dict(ROOTS, pilot=61)), stored / "root").complete
    with pytest.raises(ValueError, match="another seed root"):
        an.pilot_view(raw, SPLIT, an.Store(stored / "root", "root"))
    assert execute(labels("wide", instances=INSTANCES[:1], settings="full-range"), stored / "wide").complete
    with pytest.raises(ValueError, match="another width"):
        an.pilot_view(raw, SPLIT, an.Store(stored / "wide", "wide"))


def test_a_view_is_refused_where_sets_would_mix(stored):
    raw = an.Store(stored / "runs", "pil")
    with pytest.raises(ValueError, match="calibration point 2 holds"):
        an.pilot_view(raw, an.PilotSplit((0, 1), (2, 44)))
    assert an.pilot_view(raw, an.PilotSplit((0, 2), (6, 44))).left_out > 0, "point 5 belongs to neither range"
    assert execute(complete_runs("mix", points=range(2), set_name="calibration", **RUNS), stored / "mix").complete
    with pytest.raises(ValueError, match="pilot set only"):
        an.pilot_view(an.Store(stored / "mix", "mix"), SPLIT)


def test_the_report_writes_a_pilot_analysis_with_its_precision(stored, tmp_path):
    split = dict(set="pilot", evaluation=[0, 2], calibration=[5, 44], labels=dict(results=str(stored / "labels"), campaign="lab"),
                 planned=dict(S1=200, S2=200, S3=100, S3_H4a=50))
    (tmp_path / "split.json").write_text(json.dumps(split))
    roles = dict(s1=dict(block="1b", subject="ising", n_qubits=4, layers=1, mode="shots", budget=6, shots=256),
                 s1_fixed=dict(block="1a", subject="ising", n_qubits=4, layers=1, mode="shots", budget=0, shots=256))
    (tmp_path / "roles.json").write_text(json.dumps(roles))
    common = ["--results", str(stored / "runs"), "--campaign", "pil", "--out", str(tmp_path / "out"),
              "--roles", str(tmp_path / "roles.json"), "--pilot-split", str(tmp_path / "split.json")]
    assert report.main(common) == 0
    with open(tmp_path / "out" / "confirmatory.csv", encoding="utf-8") as handle:
        assert all(line.startswith("pilot: not a confirmatory") for line in list(handle)[1:])
    with open(tmp_path / "out" / "precision.csv", encoding="utf-8") as handle:
        text = handle.read()
    rows = {(row["test"], row["from_test"]): row for row in csv.DictReader(io.StringIO(text))}
    assert rows[("H1 S1", "H1 S1")]["available"] == "True" and int(rows[("H1 S1", "H1 S1")]["pilot_points"]) == 3
    assert int(rows[("H1 S1", "H1 S1")]["planned_points"]) == 200, "eligible at every pilot point: all 200 planned points"
    assert rows[("H10 (H2) S3", "H2 S1")]["planned_points"] == "100" and rows[("H10 (H4a) S3", "H4a S1")]["available"] == "False"
    assert report.main(common + ["--confirmatory", "--configuration", str(tmp_path / "split.json")]) == 2


def test_projection_of_the_pilot_statistics():
    d = [0.2, 0.0, 0.1, 0.3]
    found = inference._projected(d, 100, "non-inferiority")
    assert found["pilot_estimate"] == pytest.approx(0.15) and found["projected_se"] == pytest.approx(np.std(d, ddof=1) / 10)
    assert found["expected_low_single"] == pytest.approx(0.15 - 1.6448536 * found["projected_se"])
    assert found["informative_single"] and found["informative_holm_smallest"]
    wide = inference._projected([1.0, -1.0, 1.0, -1.0], 4, "equivalence")
    assert not wide["informative_single"], "a half-width near 1 cannot fit inside a margin of 0.10"
    assert inference._projected([0.0, 0.01, -0.01], 10_000, "equivalence")["informative_holm_smallest"]
    assert inference._projected([0.5, 0.5, 0.5], 200, "non-inferiority")["degenerate"] and not found["degenerate"]
    assert not inference._projected([0.0, 0.01, -0.01], 10_000, "superiority")["informative_single"], "no difference to show"


def test_the_precision_configuration_is_the_approved_one():
    from pathlib import Path
    from src import start
    here = Path(__file__).resolve().parent.parent / "configurations"
    configuration, _ = start.read_configuration(here / "precision.json")
    assert configuration["roots"] == dict(pilot=20261204, calibration=20261205, evaluation=20261206)
    cells = configuration["cells"]
    assert all(c["set"] == "pilot" and c["settings"] == "candidate-1" and c["shots"] == 2048 for c in cells)
    evaluation, calibration = dict(first=0, count=30), dict(first=40, count=79)
    runs = [c for c in cells if c["plan"] == "complete_runs"]
    assert all(c["budget"] == 1600 for c in runs)
    for subject in ("ising", "h2"):
        found = [c for c in runs if c["subject"] == subject and c["mode"] == "shots"]
        main = next(c for c in found if c["points"] == evaluation)
        names = [i["label"] for i in main["instances"]]
        assert len(names) == 24 and "O8" not in names and {"A1", "I1", "A4", "A5", "C1", "C2"} <= set(names)
        assert main["designs"] == ["independent", "optimizer-shared"] and main["valid_pairs"] == []
        cal = next(c for c in found if c["points"] == calibration)
        assert cal["instances"] == [] and cal["valid_pairs"] == ["R0"] and len(found) == 2
    noisy = [c for c in runs if c["mode"] == "noisy"]
    assert {i["label"] for i in noisy[0]["instances"]} == {"A1", "A3", "I1"} and all(c["designs"] == ["optimizer-shared"] for c in noisy)
    assert noisy[1]["points"] == calibration and noisy[1]["valid_pairs"] == ["R0"] and all(c["noise"] == "N1" for c in noisy)
    at_fixed = [c for c in cells if c["plan"] == "fixed_evaluations"]
    assert {(c["subject"], c["points"]["first"], len(c["programs"])) for c in at_fixed} == {("ising", 0, 8), ("ising", 40, 0), ("h2", 0, 8), ("h2", 40, 0)}
    split = json.loads((here / "precision_split.json").read_text())
    assert split["evaluation"] == [0, 29] and split["calibration"] == [40, 118] and split["labels"]["campaign"] == "pilot"
    roles = json.loads((here / "precision_roles.json").read_text())
    assert sorted(roles) == ["s1", "s1_fixed", "s1_noisy", "s2", "s2_fixed"]
