"""The frozen manifest: what the confirmatory analysis accepts."""
import json
import shutil
from pathlib import Path

import pytest

from src import freeze, inference, report

REPOSITORY = Path(__file__).resolve().parent.parent
CONFIGURATION = REPOSITORY / "configurations" / "production.json"
ROLES = json.loads((REPOSITORY / "configurations" / "production_roles.json").read_text())


@pytest.fixture
def copy(tmp_path):
    """A copy of the repository's configurations, to change without touching them."""
    (tmp_path / "configurations").mkdir()
    shutil.copy(CONFIGURATION, tmp_path / "configurations" / "production.json")
    return tmp_path


def test_the_manifest_freezes_configuration_roles_family_and_settings(copy):
    manifest = freeze.build(copy / "configurations" / "production.json", ROLES, repository=copy)
    assert manifest["campaign"] == "study" and manifest["configuration_sha256"] == freeze.sha256(CONFIGURATION)
    assert len(manifest["confirmatory_tests"]) == 15 and manifest["descriptive_tests"] == []
    assert (manifest["level"], manifest["resamples"], manifest["seed"]) == (0.05, 20000, 20261130)
    out = copy / "manifest.json"
    manifest["configuration"] = "configurations/production.json"
    out.write_text(json.dumps(manifest))
    assert freeze.load(out, repository=copy)["confirmatory_tests"] == manifest["confirmatory_tests"]


def test_a_test_left_out_is_named_and_must_be_known(copy):
    manifest = freeze.build(copy / "configurations" / "production.json", ROLES, leave_out=["H10 (H4a) S3"], repository=copy)
    assert len(manifest["confirmatory_tests"]) == 14 and manifest["descriptive_tests"] == ["H10 (H4a) S3"]
    with pytest.raises(ValueError, match="not tests of the family"):
        freeze.build(copy / "configurations" / "production.json", ROLES, leave_out=["H7 S2"], repository=copy)


def test_a_changed_configuration_or_level_is_refused(copy):
    manifest = freeze.build(copy / "configurations" / "production.json", ROLES, repository=copy)
    manifest["configuration"] = "configurations/production.json"
    out = copy / "manifest.json"
    out.write_text(json.dumps(dict(manifest, level=0.10)))
    with pytest.raises(ValueError, match="frozen level"):
        freeze.load(out, repository=copy)
    out.write_text(json.dumps(manifest))
    changed = json.loads(CONFIGURATION.read_text())
    changed["cells"][7]["points"]["count"] = 199
    (copy / "configurations" / "production.json").write_text(json.dumps(changed, indent=1))
    with pytest.raises(ValueError, match="not the configuration frozen"):
        freeze.load(out, repository=copy)


def test_roles_must_name_the_cells_they_stand_for():
    configuration = json.loads(CONFIGURATION.read_text())
    freeze.check_roles(ROLES, configuration)
    with pytest.raises(ValueError, match="role s2 names"):
        freeze.check_roles(dict(ROLES, s2=ROLES["s1"]), configuration)
    with pytest.raises(ValueError, match="roles without a cell"):
        freeze.check_roles({k: v for k, v in ROLES.items() if k != "s3"}, configuration)
    with pytest.raises(ValueError, match="needs one evaluation and one calibration cell"):
        freeze.check_roles(dict(ROLES, s1=dict(ROLES["s1"], budget=800)), configuration)
    fewer = json.loads(CONFIGURATION.read_text())
    cell = next(c for c in fewer["cells"] if c["plan"] == "complete_runs" and c["subject"] == "h2" and c["mode"] == "shots"
                and c.get("set") == "evaluation" and c["block"] == "1b")
    cell["instances"] = [i for i in cell["instances"] if i["operator"] != "M3"]
    with pytest.raises(ValueError, match="the cell of s2 holds other instances"):
        freeze.check_roles(ROLES, fewer)


def test_the_family_given_is_the_family_computed():
    rows = __import__("test_inference").everything()
    whole = inference.confirmatory(resamples=300, **rows)
    names = [n for n in whole["tests"] if n != "H7 S1"]
    found = inference.confirmatory(resamples=300, family=names, **rows)
    assert found["planned"] == found["family"] == 14 and found["complete"] and "H7 S1" not in found["tests"]
    assert [e["name"] for e in found["outside"]] == ["H7 S1"] and "estimate" in found["outside"][0]
    assert found["tests"]["H1 S1"]["p"] == whole["tests"]["H1 S1"]["p"], "a test keeps its seed when another is left out"
    assert found["hypotheses"]["H7"] == dict(tests=0, available=0, supported=None)
    with pytest.raises(ValueError, match="does not know"):
        inference.confirmatory(resamples=100, family=names + ["H99"], **rows)


def test_the_confirmatory_report_takes_the_manifest_only(tmp_path):
    common = ["--results", str(tmp_path), "--campaign", "study", "--out", str(tmp_path / "out")]
    assert report.main(common + ["--confirmatory"]) == 2
    assert report.main(common + ["--confirmatory", "--manifest", "m.json", "--configuration", str(CONFIGURATION)]) == 2


def test_the_production_configuration_is_the_approved_one():
    configuration = json.loads(CONFIGURATION.read_text())
    assert configuration["roots"] == dict(pilot=20261204, calibration=20261205, evaluation=20261206)
    from src.start import plan_tasks
    assert sum(len(cell) for cell in plan_tasks(configuration)) == 541_445
    assert len(configuration["cells"]) == 101
    assert {c.get("settings") for c in configuration["cells"]} == {"candidate-1", "full-range-candidate-1"}
    assert all(c["budget"] == 1600 for c in configuration["cells"] if "budget" in c)
    assert not any(c["plan"] == "complete_runs" and c["n_qubits"] == 8 and c["mode"] == "noisy" for c in configuration["cells"])


def _changed(change):
    configuration = json.loads(CONFIGURATION.read_text())
    cell = next(c for c in configuration["cells"] if c["plan"] == "complete_runs" and c["subject"] == "ising" and c["n_qubits"] == 4
                and c["mode"] == "shots" and c["block"] == "1b" and c["set"] == "evaluation")
    change(cell)
    return configuration


def test_instances_designs_and_points_are_checked_one_by_one():
    def other_term(cell):
        next(i for i in cell["instances"] if i["label"] == "M1(term=3)")["arguments"] = {"term": 6}
    with pytest.raises(ValueError, match="other instances"):
        freeze.check_roles(ROLES, _changed(other_term))
    def one_m1(cell):
        cell["instances"] = [i for i in cell["instances"] if i["label"] != "M1(term=3)"]
    with pytest.raises(ValueError, match="other instances"):
        freeze.check_roles(ROLES, _changed(one_m1))
    with pytest.raises(ValueError, match="both designs"):
        freeze.check_roles(ROLES, _changed(lambda cell: cell.update(designs=["optimizer-shared"])))
    with pytest.raises(ValueError, match="approved"):
        freeze.check_roles(ROLES, _changed(lambda cell: cell.update(points={"first": 0, "count": 150})))
    assert len(freeze.INSTANCES["s1"]) == 25 and len(freeze.INSTANCES["s3"]) == 14 and len(freeze.INSTANCES["s1_fixed"]) == 19


def test_frozen_resamples_and_seed_are_checked(copy):
    manifest = freeze.build(copy / "configurations" / "production.json", ROLES, repository=copy)
    out = copy / "manifest.json"
    for name, value in (("resamples", 2000), ("seed", 1)):
        out.write_text(json.dumps(dict(manifest, **{name: value})))
        with pytest.raises(ValueError, match=f"frozen {name}"):
            freeze.load(out, repository=copy)


def test_the_configuration_is_named_inside_the_repository_and_moves_with_it(copy, tmp_path_factory):
    manifest = freeze.build(copy / "configurations" / "production.json", ROLES, repository=copy)
    assert manifest["configuration"] == "configurations/production.json"
    moved = tmp_path_factory.mktemp("moved")
    shutil.copytree(copy / "configurations", moved / "configurations")
    (moved / "manifest.json").write_text(json.dumps(manifest))
    assert freeze.load(moved / "manifest.json", repository=moved)["campaign"] == "study"
    with pytest.raises(ValueError, match="outside the repository"):
        freeze.build(CONFIGURATION, ROLES, repository=moved)
    for name in ("../production.json", str((copy / "configurations" / "production.json").resolve())):
        (moved / "manifest.json").write_text(json.dumps(dict(manifest, configuration=name)))
        with pytest.raises(ValueError, match="outside the repository|relative to the repository"):
            freeze.load(moved / "manifest.json", repository=moved)


def test_a_confirmatory_analysis_records_its_commit_and_refuses_another(monkeypatch, tmp_path):
    from src import records
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setattr(records, "_commit", lambda: "abc")
    found = report.analysis_provenance("abc", None, manifest)
    assert found["same_as_frozen"] and found["departure"] is None and found["manifest_sha256"] == freeze.sha256(manifest)
    with pytest.raises(ValueError, match="not the frozen"):
        report.analysis_provenance("def", None, manifest)
    (tmp_path / "departure.txt").write_text("a correction of the reading of a stored file\n")
    found = report.analysis_provenance("def", tmp_path / "departure.txt", manifest)
    assert not found["same_as_frozen"] and found["departure"].startswith("a correction")
    with pytest.raises(ValueError, match="needs --frozen-commit"):
        report.analysis_provenance(None, None, manifest)
    monkeypatch.setattr(records, "_commit", lambda: "abc+modified")
    with pytest.raises(ValueError, match="nothing modified"):
        report.analysis_provenance("abc", None, manifest)


def test_the_hash_does_not_depend_on_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    text = CONFIGURATION.read_bytes().replace(b"\r\n", b"\n")
    lf.write_bytes(text)
    crlf.write_bytes(text.replace(b"\n", b"\r\n"))
    assert freeze.sha256(lf) == freeze.sha256(crlf) == freeze.sha256(CONFIGURATION)
    crlf.write_bytes(text.replace(b"\n", b"\r\n").replace(b"1600", b"1601", 1))
    assert freeze.sha256(crlf) != freeze.sha256(lf), "a changed character is still a changed file"
