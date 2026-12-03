"""Checks of the tables written from a stored campaign."""
import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest

import analysis_campaign as ac
from src import analysis as an
from src import inference, report

REPOSITORY = Path(__file__).resolve().parent.parent
RUNS = an.Cell(ac.NAME, "1b", "ising", 4, 1, "shots", "", ac.BUDGET, ac.SHOTS)
ROLES = dict(s1=RUNS, s1_noisy=dataclasses.replace(RUNS, mode="noisy", noise="N1"),
             s1_fixed=an.Cell(ac.NAME, "4b", "ising", 4, 1, "shots", "", 0, ac.SHOTS))
NAMES = {"labels", "regression_runs", "regression_fixed", "exact_runs", "metamorphic_fixed", "run_relations", "known_values",
         "conformance", "baselines", "many_runs", "rates", "symmetry_signals", "budgets", "sensitivity", "areas", "ablation",
         "budgets_pilot", "controlled", "initialization", "spectrum"}


@pytest.fixture(scope="module")
def tables(analysed):
    return report.tables(an.Store(analysed, ac.NAME), roles=ROLES, resamples=2000)


def pick(rows, **wanted):
    return [row for row in rows if all(row[name] == value for name, value in wanted.items())]


def test_every_kind_of_check_has_its_own_table_with_rows(tables):
    assert set(tables) == NAMES | {"confirmatory", "hypotheses", "descriptive"} and all(len(rows) > 0 for rows in tables.values())
    assert len(tables["confirmatory"]) == 15 and len(tables["hypotheses"]) == 8


def test_rows_of_the_tables_say_what_the_verdicts_said(tables):
    a1 = pick(tables["regression_runs"], mode="shots", design="independent", run="A1")[0]
    assert a1["final"] == 1.0 and a1["points"] == ac.EVALUATION and a1["calibration_pairs"] == ac.CALIBRATION
    assert a1["circuit_outside_by_proof"] == ac.EVALUATION and a1["measurement_witness_outside"] == 0 and a1["share_outside"] == 1.0
    m1 = pick(tables["regression_runs"], mode="shots", design="independent", run="M1(term=0)")[0]
    assert m1["circuit_outside_by_proof"] == 0 and m1["measurement_witness_outside"] + m1["measurement_witness_inside"] == ac.EVALUATION
    o3 = pick(tables["regression_runs"], mode="shots", design="independent", run="O3")[0]
    assert o3["circuit_outside_by_proof"] + o3["circuit_inside_by_exhibited_point"] + o3["measurement_witness_outside"] == 0
    assert a1["shots_per_verdict"] == 2 * (77 + 3 * ac.BUDGET) * 2 * ac.SHOTS and a1["setup"] == 1.0
    assert pick(tables["regression_fixed"], mode="shots", run="M3")[0]["distribution_rate"] == "not applicable"
    noisy_r2 = pick(tables["metamorphic_fixed"], mode="noisy", program="FF", relation="R2")[0]
    assert noisy_r2["relation_applies"] is False and noisy_r2["rate"] == "not a relation in this mode"
    many = tables["many_runs"]
    assert {row["run"] for row in many} == {"M1(term=0)", "O3", "O4", "R0"} and {row["pairs_per_group"] for row in many} == {5}
    assert all(row["runs_per_verdict"] == 10 for row in many) and {row["status"] for row in tables["confirmatory"]} == {"rehearsal: not a confirmatory analysis"}
    assert pick(tables["metamorphic_fixed"], mode="shots", program="M6", relation="R9")[0]["rate"] == 1.0
    assert pick(tables["metamorphic_fixed"], mode="noisy", program="FF", relation="R2")[0]["largest_limit_violation"] > 1e-3
    assert pick(tables["run_relations"], run="O8")[0]["R8"] == 1.0 and pick(tables["run_relations"], run="O1")[0]["parts"] == "perturbation step"
    assert {row["check"] for row in tables["known_values"]} == {"symmetry value", "zero-point energy"}
    assert pick(tables["known_values"], check="symmetry value", mode="shots", design="independent", run="A1")[0]["rate"] == 1.0
    assert pick(tables["exact_runs"], run="R0")[0]["share_differing"] == 0.0 and pick(tables["exact_runs"], run="A4")[0]["earliest_first_difference"] == 0
    assert pick(tables["conformance"], mode="shots", design="independent", run="O4")[0]["parts"] == "budget"
    assert pick(tables["labels"], of="source")[0]["passes"] in (True, False)
    assert {row["alpha"] for row in tables["sensitivity"]} == {0.01, 0.05, 0.10}
    assert sum(row["available"] for row in tables["confirmatory"]) == 6


def test_tables_are_written_as_files_and_an_empty_table_still_has_its_file(tables, tmp_path):
    written = report.write(dict(tables, nothing=[]), tmp_path / "tables")
    assert {path.stem for path in written} == set(tables) | {"nothing"}
    with open(tmp_path / "tables" / "regression_runs.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(tables["regression_runs"]) and rows[0]["subject"] == tables["regression_runs"][0]["subject"] and "final" in rows[0]
    assert (tmp_path / "tables" / "nothing.csv").read_text(encoding="utf-8").strip() == ""


def test_the_command_writes_the_tables_and_refuses_what_it_should(analysed, tmp_path, capsys):
    out = tmp_path / "tables"
    assert report.main(["--results", str(analysed), "--campaign", ac.NAME, "--out", str(out)]) == 0
    assert {path.stem for path in out.glob("*.csv")} == NAMES, "without roles no table of tests"
    assert report.main(["--results", str(analysed), "--campaign", "absent", "--out", str(out)]) == 2
    assert report.main(["--results", str(analysed), "--campaign", ac.NAME, "--out", str(REPOSITORY / "tables")]) == 2
    assert "no tables written" in capsys.readouterr().err
    assert report.main(["--results", str(analysed), "--campaign", ac.NAME, "--out", str(out), "--confirmatory"]) == 2
    with pytest.raises(ValueError, match="refused"):
        report.tables(an.Store(analysed, ac.NAME), roles=ROLES, resamples=200, confirmatory=True)
    with pytest.raises(ValueError, match="unknown roles"):
        report.tables(an.Store(analysed, ac.NAME), roles=dict(s9=RUNS))
    with pytest.raises(ValueError, match="no stored files"):
        report.tables(an.Store(analysed, ac.NAME), roles=dict(s3=dataclasses.replace(RUNS, subject="xxz", n_qubits=6)))


def test_stored_files_are_compared_with_the_configuration(tmp_path, monkeypatch):
    """For the confirmatory analysis the stored files are those of the
    configuration, no fewer and no more."""
    import json

    from src import records, start
    real = records.environment()
    monkeypatch.setattr(records, "environment", lambda: {**real, "commit": "b" * 40})
    configuration = {"campaign": "small", "roles": None, "roots": {"pilot": 51, "calibration": 52, "evaluation": 53}, "cells": [
        {"plan": "complete_runs", "block": "1b", "subject": "ising", "n_qubits": 4, "layers": 1, "mode": "shots", "shots": 256,
         "budget": 2, "points": {"first": 0, "count": 2}, "designs": ["independent"], "instances": [{"label": "O3", "operator": "O3"}]}]}
    del configuration["roles"]
    path, results = tmp_path / "small.json", tmp_path / "results"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    import io
    assert start.start(path, results, out=io.StringIO()) == 0
    assert report.complete_campaign(an.Store(results, "small"), path, results) == []
    one = sorted((results / "small" / "1b").rglob("independent__O3.npz"))[0]
    kept = one.read_bytes()
    one.unlink()
    with pytest.raises(ValueError, match="1 runs of the configuration are not stored"):
        report.complete_campaign(an.Store(results, "small"), path, results)
    assert len(report.complete_campaign(an.Store(results, "small"), path, results, required=False)) == 1
    one.write_bytes(kept)
    configuration["cells"][0]["points"]["count"] = 1
    path.write_text(json.dumps(configuration), encoding="utf-8")
    with pytest.raises(ValueError, match="not part of the configuration"):
        report.complete_campaign(an.Store(results, "small"), path, results)
    configuration["campaign"] = "other"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    with pytest.raises(ValueError, match="not of 'small'"):
        report.complete_campaign(an.Store(results, "small"), path, results)


def test_rates_carry_exact_intervals_and_agree_with_the_wide_table(tables):
    wide = {(row["block"], row["settings"], row["mode"], row["subject"], row["design"], row["run"]): row for row in tables["regression_runs"]}
    assert len(tables["rates"]) == len(wide) * len(an.RULES + an.FURTHER)
    for row in tables["rates"]:
        assert row["rate"] == wide[(row["block"], row["settings"], row["mode"], row["subject"], row["design"], row["run"])][row["rule"]]
        if row["decided"]:
            assert (row["rate_low"], row["rate_high"]) == inference.rate_interval(row["flagged"], row["decided"])
            assert row["rate_low"] <= row["rate"] <= row["rate_high"] and row["rate"] == row["flagged"] / row["decided"]
    a1 = pick(tables["rates"], mode="shots", subject="ising", design="independent", run="A1", rule="final")[0]
    assert a1["flagged"] == a1["decided"] == ac.EVALUATION and a1["rate_high"] == 1.0 and 0.5 < a1["rate_low"] < 0.61
    assert all("rate_low" in row for name in ("known_values", "metamorphic_fixed") for row in tables[name])
    assert all(row["energy_rate"] is None or row["energy_rate_low"] <= row["energy_rate"] <= row["energy_rate_high"] for row in tables["regression_fixed"])


def test_further_symmetry_signals_and_budgets_have_their_own_tables(tables):
    signals = tables["symmetry_signals"]
    assert {row["subject"] for row in signals} == {"h2"} and {row["signal"] for row in signals} == {"number_squared", "spin_parity_02", "spin_parity_13"}
    assert len(signals) == 3 * len(pick(tables["regression_runs"], subject="h2"))
    assert not {"number_squared", "spin_parity_02"} & set(tables["regression_runs"][0]), "they are part of no rule and of no other table"
    budgets = tables["budgets"]
    assert {row["at_budget"] for row in budgets} == {ac.CHECKPOINT, ac.BUDGET} and "exact" not in {row["mode"] for row in budgets}
    early = pick(budgets, mode="shots", subject="ising", design="independent", run="A1", at_budget=ac.CHECKPOINT)[0]
    late = pick(budgets, mode="shots", subject="ising", design="independent", run="A1", at_budget=ac.BUDGET)[0]
    assert early["final"] == late["final"] == 1.0 and early["iterations_performed"] == ac.CHECKPOINT and early["points"] == ac.EVALUATION
    assert late["final"] == pick(tables["regression_runs"], mode="shots", subject="ising", design="independent", run="A1")[0]["final"]
    assert pick(budgets, mode="shots", subject="ising", design="independent", run="O4", at_budget=ac.CHECKPOINT)[0]["iterations_performed"] == ac.CHECKPOINT // 2
    assert early["share_outside"] == 1.0 and early["mean_true_gap"] > 0


def test_pooled_rates_and_areas_carry_intervals_from_resampled_points(tables):
    for row in tables["areas"]:
        assert row["area_low"] <= row["area"] <= row["area_high"] and row["points"] >= 4
    for row in tables["sensitivity"]:
        if row["fault_rate"] is not None:
            assert row["fault_rate_low"] <= row["fault_rate"] <= row["fault_rate_high"]
            assert row["valid_rate_low"] <= row["valid_rate"] <= row["valid_rate_high"]
    assert {row["rule"] for row in tables["ablation"]} == set(an.RULES) and all(0.0 <= row["largest_shortfall"] <= 1.0 for row in tables["ablation"])


def test_descriptive_comparisons_are_marked_and_have_no_verdict(analysed, tables):
    rows = tables["descriptive"]
    assert {row["status"] for row in rows} == {"descriptive: no verdict"} and not {"p", "adjusted_p", "rejected"} & set(rows[0])
    by_name = {row["comparison"]: row for row in rows}
    assert by_name["H6 S1 (independent, outside)"]["available"] and by_name["H6 S1 (independent, outside)"]["estimate"] == 0.0, "A1 is flagged at both budgets"
    assert by_name["H4b S2 (optimizer-shared)"]["reason"] == "no complete runs for the role s2"
    assert by_name["H9 S1 (independent)"]["available"] and by_name["H1 S1 against the best two-run rule"]["available"]
    assert by_name["H1 S1 against the best two-run rule"]["best_competitor"]
    second = an.Cell(ac.NAME, "1b", "h2", 4, 1, "shots", "", ac.BUDGET, ac.SHOTS)
    more = report.tables(an.Store(analysed, ac.NAME), roles=dict(ROLES, s2=second, s2_noisy=ROLES["s1_noisy"]), resamples=300)
    found = {row["comparison"]: row for row in more["descriptive"]}
    assert found["H4b S2 (optimizer-shared)"]["available"] and found["H4b S2 (optimizer-shared)"]["points"] == 4
    assert -1.0 <= found["H4b S2 (optimizer-shared)"]["interval_low"] <= found["H4b S2 (optimizer-shared)"]["estimate"] <= found["H4b S2 (optimizer-shared)"]["interval_high"] <= 1.0
    assert found["H8 (transfer) S2 under noise"]["available"], "a role used by descriptive comparisons only is accepted"
    assert [row["test"] for row in more["confirmatory"]] == [row["test"] for row in tables["confirmatory"]] and len(more["hypotheses"]) == 8


def test_runs_shared_between_the_designs_are_reported_once(tables):
    keys = [tuple(row[name] for name in report.CELL) + (row["design"], row["run"]) for row in tables["baselines"]]
    assert len(keys) == len(set(keys)), "one row per cell, design and run"
    sources = pick(tables["baselines"], block="1b", mode="shots", subject="ising", design="source")
    assert len(sources) == 1 and sources[0]["run"] == "source" and sources[0]["points"] == ac.EVALUATION
    for name in ("regression_runs", "conformance", "rates", "budgets", "many_runs", "symmetry_signals"):
        extra = tuple(column for column in ("rule", "at_budget", "pairs_per_group", "signal") if column in tables[name][0])
        keys = [tuple(row[column] for column in report.CELL + ("design", "run") + extra) for row in tables[name]]
        assert len(keys) == len(set(keys)), name


def test_an_interval_without_width_is_marked_in_the_sensitivity_table(tables):
    marked = 0
    for row in tables["sensitivity"]:
        for side in ("fault", "valid"):
            if row[f"{side}_rate"] is None:
                assert row[f"{side}_degenerate"] is None
            elif row[f"{side}_degenerate"]:
                marked += 1
                assert row[f"{side}_rate_low"] == row[f"{side}_rate"] == row[f"{side}_rate_high"]
            else:
                assert row[f"{side}_rate_low"] < row[f"{side}_rate_high"]
    assert marked > 0, "the valid pairs of the test campaign are flagged at no point by some rule"


def test_the_pilot_budget_table_applies_the_rule(tables):
    rows = pick(tables["budgets_pilot"], subject="ising", mode="shots")
    assert [row["budget"] for row in rows] == [ac.CHECKPOINT, ac.BUDGET] and all(row["runs"] == 3 for row in rows)
    expected = an.smallest_budget(rows)
    assert all(row["smallest_qualifying"] == expected and row["rule_share"] == 0.8 for row in rows)
    assert {row["mode"] for row in tables["budgets_pilot"]} == {"shots"}, "only cells with fault-free pilot runs"


def test_the_selection_table_applies_the_rule_to_stored_runs(tmp_path):
    from src import campaign as cp
    roots = dict(pilot=31, calibration=32, evaluation=33)
    tasks = []
    for settings in ("primary", "candidate-2"):
        tasks += cp.complete_runs("sel", "1b", "ising", 4, 1, "shots", 256, 6, range(3), roots, designs=(), valid_pairs=(),
                                  set_name="pilot", checkpoints=(3,), settings=settings)
    assert cp.execute(tasks, tmp_path).complete
    store = an.Store(tmp_path, "sel")
    rows = report.selection_table(store, dict(order=["primary", "candidate-2"], S1=["ising", 4, 1, [256]]))
    chosen = [row for row in rows if row["selected"]]
    assert len(chosen) == 1 and chosen[0]["subject"] == "S1" and chosen[0]["rule"] in ("a", "b", "c")
    shares = {settings: {"S1": {256: an.budget_shares(store, next(c for c in store.cells() if c.settings == settings))}}
              for settings in ("primary", "candidate-2")}
    expected = an.select_configuration(shares, ("S1",))
    assert (chosen[0]["configuration"], chosen[0]["rule"], chosen[0]["budget"]) == (expected["configuration"], expected["rule"],
                                                                                   expected["choices"]["S1"]["budget"])
    assert {row["optimizer"] for row in rows if not row["selected"]} == {"spsa-0", "spsa-2"}
    with pytest.raises(ValueError, match="no fault-free pilot runs for candidate-1"):
        report.selection_table(store, dict(order=["primary", "candidate-1"], S1=["ising", 4, 1, [256]]))


def test_the_budget_rule_is_applied_to_shot_based_runs_of_s1_and_s2_only(tmp_path):
    from src import campaign as cp
    roots = dict(pilot=41, calibration=42, evaluation=43)
    tasks = []
    for subject, n, mode in (("ising", 4, "shots"), ("ising", 4, "noisy"), ("xxz", 6, "shots")):
        tasks += cp.complete_runs("tim", "1b", subject, n, 1, mode, 256, 6, range(2), roots, designs=(), valid_pairs=(),
                                  set_name="pilot", checkpoints=(3,), noise="N1" if mode == "noisy" else "")
    assert cp.execute(tasks, tmp_path).complete
    store = an.Store(tmp_path, "tim")
    assert {(row["subject"], row["mode"]) for row in report.budget_table(store)} == {("ising", "shots")}
    timing = report.timing_table(store)
    assert {(row["subject"], row["mode"]) for row in timing} == {("ising", "shots"), ("ising", "noisy"), ("xxz", "shots")}
    assert all(row["runs"] == 2 and row["mean_seconds"] > 0 and row["evaluations_per_run"] > 6 for row in timing)
    out = tmp_path / "tables"
    assert report.main(["--results", str(tmp_path), "--campaign", "tim", "--out", str(out), "--timing"]) == 0
    assert sorted(path.name for path in out.iterdir()) == ["budgets_pilot.csv", "timing.csv"]
    assert report.main(["--results", str(tmp_path), "--campaign", "tim", "--out", str(out), "--timing",
                        "--selection", str(tmp_path / "x.json")]) == 2


def test_the_timing_configuration_is_the_decided_one():
    from src import start
    configuration, _ = start.read_configuration(REPOSITORY / "configurations" / "timing.json")
    assert configuration["roots"] == dict(pilot=20261204, calibration=20261205, evaluation=20261206)
    cells = configuration["cells"]
    assert all(c["set"] == "pilot" and c["settings"] == "candidate-1" and c["budget"] == 1600 and c["shots"] == 2048
               and c["designs"] == [] and c["checkpoints"] == [60, 120, 200, 400, 800] for c in cells)
    rule = [(c["subject"], c["n_qubits"], c["layers"], c["points"]["count"]) for c in cells if c["mode"] == "shots" and c["subject"] == "ising"]
    assert rule == [("ising", 6, 3, 30), ("ising", 8, 4, 30)]
    timing = {(c["subject"], c["n_qubits"], c["layers"], c["mode"]) for c in cells if c["points"]["count"] == 5}
    assert timing == {("xxz", 6, 2, "shots"), ("ising", 4, 2, "noisy"), ("h2", 4, 3, "noisy"), ("ising", 6, 3, "noisy"),
                      ("ising", 8, 4, "noisy"), ("xxz", 6, 2, "noisy")}
    assert all(c.get("noise") == "N1" for c in cells if c["mode"] == "noisy")


def test_the_controlled_comparison_reads_the_records_of_the_same_seeds(tables):
    rows = {row["run"]: row for row in tables["controlled"]}
    assert rows["R0"]["grade"] == rows["R1"]["grade"] == rows["C1 against A6"]["grade"] == "must be identical"
    assert rows["R0"]["share_differing"] == 0.0 and rows["R0"]["identity_violated_at"] == "none", "a replay gives the same record"
    assert rows["R1"]["share_differing"] == 0.0, "a barrier changes nothing in this simulation"
    assert rows["O4"]["grade"] == rows["O8"]["grade"] == "listed apart" and rows["A1"]["share_differing"] == 1.0
    assert rows["A1"]["earliest_first_difference"] == 0, "the fault changes the energy at the starting point"
    assert rows["A1"]["final_valid_band_independent"] is not None and rows["A1"]["points"] == 3


def test_the_full_range_initialization_is_compared_at_the_same_points(tables):
    rows = tables["initialization"]
    a1 = [row for row in rows if row["run"] == "A1" and row["rule"] == "final"]
    assert len(a1) == 1 and a1[0]["points"] == ac.EVALUATION and a1[0]["primary_rate"] is not None
    assert a1[0]["difference"] == pytest.approx(a1[0]["full_range_rate"] - a1[0]["primary_rate"])
    shares = [row for row in rows if row["run"].startswith("fault-free")]
    assert len(shares) == 2 and {row["points"] for row in shares} == {ac.CALIBRATION}
    assert {row["run"] for row in rows} >= {"A1", "O3", "R0", "fault-free (calibration set)"}


def test_block_1a_has_threshold_sensitivity_and_roc_areas(tables):
    fixed_rows = [row for row in tables["sensitivity"] if row["design"] == "fixed"]
    assert {(row["alpha"], row["rule"]) for row in fixed_rows} == {(a, c) for a in (0.01, 0.05, 0.10) for c in ("energy", "distribution")}
    at5 = next(row for row in fixed_rows if row["alpha"] == 0.05 and row["rule"] == "energy")
    assert at5["fault_rate"] is not None and at5["valid_rate"] is not None and at5["fault_rate_low"] <= at5["fault_rate"] <= at5["fault_rate_high"]
    assert next(row for row in fixed_rows if row["alpha"] == 0.01)["fault_rate"] is None, "40 calibration points cannot give the 1% level"
    areas = {row["signal"]: row for row in tables["areas"] if row["design"] == "fixed"}
    assert "energy" in areas and areas["energy"]["area_low"] <= areas["energy"]["area"] <= areas["energy"]["area_high"]


def test_the_spectrum_check_diagonalizes_the_built_hamiltonian(tables, analysed):
    """Through the stored records: the instance arguments are read back from the files and the operator rebuilt."""
    from src import driver, measurement_faults
    rows = {row["run"]: row for row in tables["spectrum"]}
    assert set(rows) == {"M3", "M1(term=3)", "M2(term=0)"}, "only M1, M2 and M3 build another Hamiltonian"
    store = an.Store(analysed, ac.NAME)
    stored = {identity.run: store.get(identity).program for identity in store.paths
              if store.kinds[identity] == "fixed" and identity.run in rows}
    assert stored["M1(term=3)"]["arguments"] == {"term": 3} and stored["M2(term=0)"]["arguments"] == {"term": 0}
    sub = driver.subject("ising", 4, 1)
    expected = {"M3": measurement_faults.absolute_coefficients(sub.operators[0]),
                "M1(term=3)": measurement_faults.flip_sign(sub.operators[0], term=3),
                "M2(term=0)": measurement_faults.drop_term(sub.operators[0], term=0)}
    for run, built in expected.items():
        lowest = float(np.linalg.eigvalsh(built.to_matrix())[0])
        assert rows[run]["lowest_of_built"] == pytest.approx(lowest) and rows[run]["ground_energy"] == pytest.approx(sub.ground_energy)
        assert rows[run]["flagged"] == (abs(lowest - sub.ground_energy) > 1e-9)
    assert not rows["M1(term=3)"]["flagged"] and not rows["M3"]["flagged"], "on S1 neither changes the lowest eigenvalue (P11, P12)"
    assert rows["M2(term=0)"]["flagged"], "dropping a coupling term changes it"
