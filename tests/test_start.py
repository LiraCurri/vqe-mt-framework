"""Checks of the command that starts a campaign from a configuration file:
what a configuration may contain, where results may be written, that a
listing executes nothing, and that a campaign is started, continued and
reported."""
import copy
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src import fixed, records, start

REPOSITORY = Path(__file__).resolve().parent.parent
CONFIGURATION = {
    "campaign": "trial",
    "roots": {"pilot": 11, "calibration": 12, "evaluation": 13},
    "cells": [
        {"plan": "complete_runs", "block": "1b", "subject": "ising", "n_qubits": 4, "layers": 1, "mode": "shots",
         "shots": 256, "budget": 4, "points": {"first": 0, "count": 2}, "designs": ["controlled"], "checkpoints": [2],
         "instances": [{"label": "A4", "operator": "A4"},
                       {"label": "M1(term=0)", "operator": "M1", "arguments": {"term": 0}}]},
        {"plan": "complete_runs", "block": "1b", "subject": "ising", "n_qubits": 4, "layers": 1, "mode": "shots",
         "shots": 256, "budget": 4, "points": {"first": 0, "count": 2}, "set": "calibration", "designs": ["controlled"]},
        {"plan": "run_relations", "subject": "ising", "n_qubits": 4, "layers": 1, "mode": "exact", "shots": 0,
         "budget": 4, "points": {"first": 3, "count": 1}, "operators": ["O4"]},
        {"plan": "fixed_evaluations", "block": "4b", "subject": "ising", "n_qubits": 4, "layers": 1, "mode": "noisy",
         "noise": "N1", "shots": 256, "points": {"first": 0, "count": 1}, "parameter_points": 2,
         "programs": [{"label": "M6", "operator": "M6"}],
         "relations": [{"label": "R9", "relation": "R9", "arguments": {"b": 1.0}},
                       {"label": "R4", "relation": "R4", "arguments": {"perm": [1, 2, 3, 0]}}]},
    ],
}
RUNS = [2 * (1 + 3 + 2), 2 * (1 + 1), 2 * 4, 2 * (2 + 2)]


COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(scope="module", autouse=True)
def committed_code():
    """The code counts as one committed version, whatever the state of the
    directory the tests run in."""
    patch = pytest.MonkeyPatch()
    real = records.environment
    patch.setattr(records, "environment", lambda: {**real(), "commit": COMMIT})
    yield patch
    patch.undo()


def written(tmp_path, configuration=CONFIGURATION, name="configuration.json"):
    path = tmp_path / name
    path.write_text(json.dumps(configuration), encoding="utf-8")
    return path


def changed(cell=0, **changes):
    configuration = copy.deepcopy(CONFIGURATION)
    for key, value in changes.items():
        if value is None:
            del configuration["cells"][cell][key]
        else:
            configuration["cells"][cell][key] = value
    return configuration


def files(results):
    return sorted(p.relative_to(results).as_posix() for p in Path(results).rglob("*") if p.is_file())


# ---------------------------------------------------------------- the configuration
def test_cells_of_the_three_plans_give_their_runs():
    cells = start.plan_tasks(CONFIGURATION)
    assert [len(tasks) for tasks in cells] == RUNS
    assert {task.identity.campaign for tasks in cells for task in tasks} == {"trial"}
    assert {task.root for task in cells[0]} == {13} and {task.root for task in cells[1]} == {12}
    assert [task.identity.point for task in cells[2]] == [3] * 8 and all(task.kind == "fixed" for task in cells[3])
    assert dict(cells[0][5].arguments) == {"term": 0} and cells[0][4].arguments is None and cells[0][4].operator == "A4"


@pytest.mark.parametrize("changes", [
    dict(budgt=4), dict(budget=None), dict(plan="other"), dict(plan=None), dict(set_name="pilot"), dict(campaign="x"),
    dict(roots={}), dict(points=[0, 1]), dict(points={"first": 0}), dict(points={"first": 0, "count": 0}),
    dict(points={"first": 0, "count": 2.0}), dict(n_qubits=True), dict(n_qubits="4"), dict(budget=4.0),
    dict(instances={"label": "A4", "operator": "A4"}), dict(instances=[{"label": "A4"}]),
    dict(instances=[{"label": "A4", "operator": "A4", "argument": {}}]), dict(instances=[["A4", "A4", None]]),
    dict(instances=[{"label": "M1", "operator": "M1", "arguments": [0]}]), dict(designs="controlled"),
    dict(mode="shot"), dict(set="test"), dict(shots=0)])
def test_a_cell_with_a_wrong_or_misspelt_entry_is_refused(changes):
    with pytest.raises(ValueError, match="cell 1"):
        start.plan_tasks(changed(**changes))


@pytest.mark.parametrize("change", [dict(campaign=""), dict(roots={"pilot": 1, "calibration": 2}),
                                    dict(roots={"pilot": 1, "calibration": 2, "evaluation": 2}),
                                    dict(roots={"pilot": 1, "calibration": 2, "evaluation": True}), dict(cells=[]),
                                    dict(cells={})])
def test_a_configuration_without_name_roots_or_cells_is_refused(change):
    with pytest.raises(ValueError):
        start.plan_tasks({**CONFIGURATION, **change})


def test_a_file_with_other_entries_or_a_name_given_twice_is_refused(tmp_path):
    for configuration in ({**CONFIGURATION, "workers": 8}, {k: v for k, v in CONFIGURATION.items() if k != "roots"}, []):
        with pytest.raises(ValueError):
            start.read_configuration(written(tmp_path, configuration))
    text = json.dumps(CONFIGURATION).replace('"budget": 4,', '"budget": 4, "budget": 8,', 1)
    (tmp_path / "twice.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="budget twice"):
        start.read_configuration(tmp_path / "twice.json")


# ---------------------------------------------------------------- where results go
def test_results_inside_the_repository_or_a_synchronized_folder_are_refused(tmp_path):
    for bad in (REPOSITORY, REPOSITORY / "results", REPOSITORY / "src" / "x", tmp_path / "OneDrive - University" / "results",
                tmp_path / "Dropbox" / "r"):
        with pytest.raises(ValueError):
            start.results_directory(bad)
    assert start.results_directory(tmp_path / "results") == (tmp_path / "results").resolve()
    assert start.results_directory(REPOSITORY.parent / "elsewhere") == REPOSITORY.parent / "elsewhere"


# ---------------------------------------------------------------- listing and starting
def test_listing_executes_and_writes_nothing(tmp_path):
    out, results = io.StringIO(), tmp_path / "results"
    assert start.start(written(tmp_path), results, list_only=True, out=out) == 0
    assert not results.exists()
    lines = out.getvalue().splitlines()
    assert len(lines) == 5 and lines[-1].startswith(f"all cells: {sum(RUNS)} runs, 0 files present") and lines[-1].endswith(f"{sum(RUNS)} without a file")
    assert "complete_runs 1b ising 4q 1l shots 256 shots" in lines[0] and "calibration" in lines[1], "the cell is named with its size and depth"


@pytest.fixture(scope="module")
def campaign_done(tmp_path_factory):
    base = tmp_path_factory.mktemp("started")
    out = io.StringIO()
    code = start.start(written(base), base / "results", workers=2, out=out)
    return base, base / "results", code, out.getvalue()


def test_a_started_campaign_stores_every_run_and_keeps_its_configuration(campaign_done):
    base, results, code, text = campaign_done
    assert code == 0 and "the campaign is complete" in text and f"stored {sum(RUNS)}, present before 0, failed 0" in text
    stored = [name for name in files(results) if name.endswith(".npz")]
    assert len(stored) == sum(RUNS) and records.unreadable(results) == []
    others = [name for name in files(results) if not name.endswith(".npz")]
    assert len(others) == 3 and "trial/manifest.json" in others
    assert (results / "trial" / "code-versions.txt").read_text(encoding="utf-8").split() == [COMMIT]
    kept = next(results / name for name in others if "configuration-" in name)
    assert json.loads(kept.read_text(encoding="utf-8")) == CONFIGURATION
    evaluations = [fixed.load(path) for path in (results / "trial" / "4b").rglob("*.npz")]
    assert len(evaluations) == RUNS[3] and all(e.identity.noise == "N1" and e.thetas.shape[0] == 3 for e in evaluations)
    runs = [records.load(path) for path in (results / "trial" / "1b").rglob("*.npz")]
    assert {len(r.checkpoint_theta) for r in runs if r.identity.set == "evaluation"} == {1}
    assert {len(r.checkpoint_theta) for r in runs if r.identity.set == "calibration"} == {0}


def test_starting_again_repeats_nothing_and_an_extension_runs_only_what_is_new(campaign_done):
    base, results, _, _ = campaign_done
    before = {name: (results / name).stat().st_mtime_ns for name in files(results)}
    out = io.StringIO()
    assert start.start(base / "configuration.json", results, out=out) == 0
    assert f"stored 0, present before {sum(RUNS)}" in out.getvalue()
    assert {name: (results / name).stat().st_mtime_ns for name in files(results)} == before
    more = changed(cell=2, points={"first": 3, "count": 2})
    out = io.StringIO()
    assert start.start(written(base, more, "more.json"), results, out=out) == 0
    assert f"stored 8, present before {sum(RUNS)}" in out.getvalue()
    assert len([name for name in files(results) if "configuration-" in name]) == 2


def test_a_changed_definition_or_an_unknown_name_stops_before_anything_runs(campaign_done, tmp_path, capsys):
    base, results, _, _ = campaign_done
    before = files(results)
    redefined = changed(instances=[{"label": "A4", "operator": "A4"},
                                   {"label": "M1(term=0)", "operator": "M1", "arguments": {"term": 1}}])
    unknown = changed(instances=[{"label": "Z9", "operator": "Z9"}])
    for configuration, word in ((redefined, "another definition"), (unknown, "Z9")):
        code = start.main([str(written(tmp_path, configuration)), "--results", str(results)])
        assert code == 2 and word in capsys.readouterr().err
    assert files(results) == before
    fresh = tmp_path / "fresh"
    assert start.main([str(written(tmp_path, unknown)), "--results", str(fresh)]) == 2 and not list(fresh.rglob("*.npz"))
    for workers in ("0", str((os.cpu_count() or 1) + 1)):
        assert start.main([str(written(tmp_path)), "--results", str(fresh), "--workers", workers]) == 2
    assert start.main([str(tmp_path / "absent.json"), "--results", str(fresh)]) == 2
    assert start.main([str(written(tmp_path)), "--results", str(REPOSITORY / "results")]) == 2


def test_an_unusable_file_is_reported_and_the_report_goes_when_the_campaign_is_complete(tmp_path):
    configuration = {**CONFIGURATION, "cells": CONFIGURATION["cells"][1:2]}
    results, out = tmp_path / "results", io.StringIO()
    assert start.start(written(tmp_path, configuration), results, out=out) == 0
    damaged = sorted(results.rglob("*.npz"))[0]
    damaged.write_bytes(b"")
    out = io.StringIO()
    assert start.start(tmp_path / "configuration.json", results, out=out) == 1
    problems = results / "trial" / "problems.txt"
    assert "not complete" in out.getvalue() and damaged.parent.name in problems.read_text(encoding="utf-8")
    assert "unusable" in problems.read_text(encoding="utf-8")
    damaged.unlink()
    assert start.start(tmp_path / "configuration.json", results, out=io.StringIO()) == 0 and not problems.exists()


def test_progress_is_printed_for_the_first_and_last_run_and_otherwise_at_intervals():
    out = io.StringIO()
    progress = start.Progress(interval=3600, out=out)
    for done in range(1, 6):
        progress(done, 5, None, "failed" if done == 2 else "stored")
    lines = out.getvalue().splitlines()
    assert len(lines) == 2 and lines[0].split()[:3] == ["1", "of", "5"] and "failed 1" in lines[1]
    assert lines[0].endswith("remaining not estimated yet") and lines[1].endswith("remaining none")
    out = io.StringIO()
    progress = start.Progress(interval=0, out=out, window=5)
    for done in range(1, 31):
        progress(done, 1000, None, "stored")
    assert "remaining about" in out.getvalue().splitlines()[-1] and "not estimated" not in out.getvalue().splitlines()[-1]
    assert start._duration(59) == "0m59s" and start._duration(3600 * 26 + 61) == "26h01m"


def test_the_command_line_starts_a_campaign_with_several_workers(tmp_path):
    """As typed: python -m src.start <configuration> --results <directory> --workers 2."""
    configuration = {**CONFIGURATION, "cells": CONFIGURATION["cells"][1:2]}
    command = [sys.executable, "-m", "src.start", str(written(tmp_path, configuration)), "--results",
               str(tmp_path / "results"), "--allow-uncommitted", "--workers", "2"]
    done = subprocess.run(command, cwd=REPOSITORY, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    assert "the campaign is complete" in done.stdout and len(list((tmp_path / "results").rglob("*.npz"))) == RUNS[1]
    listed = subprocess.run(command[:-2] + ["--list"], cwd=REPOSITORY, capture_output=True, text=True, timeout=600)
    assert listed.returncode == 0 and f"{RUNS[1]} runs, {RUNS[1]} files present" in listed.stdout and "0 without a file" in listed.stdout


# ---------------------------------------------------------------- the code version
@pytest.mark.parametrize("state", ["unknown", COMMIT + "+modified", COMMIT + "+unverified"])
def test_code_that_is_not_a_committed_version_does_not_start_a_campaign(tmp_path, monkeypatch, state):
    real = records.environment()
    monkeypatch.setattr(records, "environment", lambda: {**real, "commit": state})
    configuration = written(tmp_path, {**CONFIGURATION, "cells": CONFIGURATION["cells"][1:2]})
    results = tmp_path / "results"
    with pytest.raises(ValueError, match="not a committed version"):
        start.start(configuration, results, out=io.StringIO())
    assert not list(results.rglob("*.*"))
    assert start.start(configuration, results, list_only=True, out=io.StringIO()) == 0, "a listing is always possible"
    assert start.start(configuration, results, out=io.StringIO(), allow_uncommitted=True) == 0
    assert (results / "trial" / "code-versions.txt").read_text(encoding="utf-8").split() == [state]


def test_a_campaign_is_continued_with_the_code_version_it_was_run_with(tmp_path, monkeypatch):
    configuration = written(tmp_path, {**CONFIGURATION, "cells": CONFIGURATION["cells"][1:2]})
    results, versions = tmp_path / "results", tmp_path / "results" / "trial" / "code-versions.txt"
    assert start.start(configuration, results, out=io.StringIO()) == 0
    real, other = records.environment(), "f" * 40
    monkeypatch.setattr(records, "environment", lambda: {**real, "commit": other})
    with pytest.raises(ValueError, match="allow-new-version"):
        start.start(configuration, results, out=io.StringIO())
    assert versions.read_text(encoding="utf-8").split() == [COMMIT]
    assert start.start(configuration, results, out=io.StringIO(), allow_new_version=True) == 0
    assert versions.read_text(encoding="utf-8").split() == [COMMIT, other]
    monkeypatch.setattr(records, "environment", lambda: {**real, "commit": COMMIT})
    assert start.start(configuration, results, out=io.StringIO()) == 0, "a version the campaign knows needs no permission"
    assert versions.read_text(encoding="utf-8").split() == [COMMIT, other]


def test_fractional_checkpoints_and_a_zero_point_given_as_text_are_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="zero_point"):
        start.plan_tasks(changed(cell=3, zero_point="false"))
    for checkpoints in ([2.5], [2.0], ["2"], [True]):
        code = start.main([str(written(tmp_path, changed(checkpoints=checkpoints))), "--results", str(tmp_path / "r")])
        assert code == 2 and "checkpoint" in capsys.readouterr().err
    assert not list((tmp_path / "r").rglob("*.npz"))
