"""The frozen manifest of the study: what the confirmatory analysis accepts.

    python -m src.freeze --configuration <production.json> --roles <roles.json> --out <manifest.json>
                         [--leave-out "<test>" ...]

The manifest holds the SHA-256 of the configuration file, the campaign it
names, the roles (which cell each test is computed from), the list of
confirmatory tests, the level, the number of resamples and the seed of the
analysis. A test left out of the family is computed and reported as a
descriptive comparison. The manifest is written once; an existing file is
not replaced.

`python -m src.report --manifest` reads it and refuses the confirmatory
analysis unless the configuration is the one hashed, every role names a cell
of the subject, size, mode, noise and block its tests are written for, that
cell holds exactly the operators of its catalogue, and the level given is
the frozen one."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import inference
from .start import plan_tasks, read_configuration

LEVEL, RESAMPLES, SEED = 0.05, inference.RESAMPLES, 20261130
KEYS = ("campaign", "configuration", "configuration_sha256", "roles", "confirmatory_tests", "descriptive_tests",
        "level", "resamples", "seed")

# What each role stands for: block, subject, qubits, mode, noise. Layers, budget, shots and settings come from
# the configuration and are checked to name one of its cells.
ROLE_CELLS = {"s1": ("1b", "ising", 4, "shots", ""), "s1_noisy": ("1b", "ising", 4, "noisy", "N1"),
              "s1_fixed": ("1a", "ising", 4, "shots", ""), "s2": ("1b", "h2", 4, "shots", ""),
              "s2_fixed": ("1a", "h2", 4, "shots", ""), "s3": ("1b", "xxz", 6, "shots", ""),
              "s3_noisy": ("1b", "xxz", 6, "noisy", "N1"), "s2_noisy": ("1b", "h2", 4, "noisy", "N1"),
              "s1_fixed_noisy": ("1a", "ising", 4, "noisy", "N1"), "s2_fixed_noisy": ("1a", "h2", 4, "noisy", "N1")}
# The instances of the evaluation cell of each role, as (label, operator, arguments): positions of circuit faults are
# drawn (no arguments); measurement faults name their term or group; the term indices are those of each subject.
M1_TERMS = {"ising": (0, 3), "h2": (5, 1), "xxz": (0, 8)}      # S1: Z0Z1 and X on qubit 0; S2: Z0Z1 and Z0; S3: X0X1, Z2Z3
M2_TERM = {"ising": 0, "h2": 5, "xxz": 2}                      # the term Z0Z1


def _drawn(*labels):
    return [(label, label, None) for label in labels]


def _measurement(subject, *more):
    return [(f"M1(term={term})", "M1", {"term": term}) for term in M1_TERMS[subject]] + list(more)


def _runs_catalogue(subject):
    if subject == "xxz":
        return (_drawn("A2", "I1", "A4", "A6", "C1", "A8") + _measurement(subject, ("M4", "M4", {}))
                + [(f"O{i}", f"O{i}", {}) for i in (1, 3, 4, 7, 8)])
    return (_drawn("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "C1", "C2", "I1")
            + _measurement(subject, ("M3", "M3", {}), ("M4", "M4", {}), ("M6", "M6", {}), ("M7(group=0)", "M7", {"group": 0}))
            + [(f"O{i}", f"O{i}", {}) for i in range(1, 9)])


def _fixed_catalogue(subject):
    return ([entry for entry in _runs_catalogue(subject) if entry[1][0] in "ACIM"]
            + [(f"M2(term={M2_TERM[subject]})", "M2", {"term": M2_TERM[subject]}), ("M5", "M5", {})])


INSTANCES = {role: (_fixed_catalogue if "_fixed" in role else _runs_catalogue)(ROLE_CELLS[role][1]) for role in ROLE_CELLS}
BOTH = ["independent", "optimizer-shared"]
CALIBRATION_POINTS = 200
EVALUATION_POINTS = {"ising": 200, "h2": 200, "xxz": 100}       # S3: 200 if the precision rule of the plan requires it
CELL_KEYS = ("block", "subject", "n_qubits", "layers", "mode", "noise", "budget", "shots", "settings")


def _instance(item) -> tuple:
    return item["label"], item["operator"], json.dumps(item.get("arguments"), sort_keys=True)


def sha256(path) -> str:
    """SHA-256 of a text file with its line endings taken as LF, so that a
    checkout that writes CRLF (Git on Windows) gives the same value."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _family(leave_out) -> tuple[list, list]:
    names = list(inference.confirmatory(strict=False, resamples=10)["tests"])
    unknown = sorted(set(leave_out) - set(names))
    if unknown:
        raise ValueError(f"not tests of the family: {unknown}")
    return [n for n in names if n not in leave_out], sorted(set(leave_out))


def check_roles(roles: dict, configuration: dict) -> None:
    """Every role names a cell of what it stands for, on the evaluation set
    of the configuration, with a calibration set beside it, and the
    evaluation cell holds exactly the operators of its catalogue."""
    unknown = sorted(set(roles) - set(ROLE_CELLS))
    if unknown:
        raise ValueError(f"unknown roles {unknown}")
    missing = sorted(set(ROLE_CELLS) - set(roles))
    if missing:
        raise ValueError(f"roles without a cell: {missing}")
    sets = {}
    for cell in configuration["cells"]:
        if cell["plan"] not in ("complete_runs", "fixed_evaluations"):
            continue
        key = tuple(cell.get(name, {"noise": "", "budget": 0, "settings": "primary"}.get(name)) for name in CELL_KEYS)
        sets.setdefault(key, {}).setdefault(cell.get("set", "evaluation"), []).append(cell)
    for role, given in roles.items():
        block, subject, n_qubits, mode, noise = ROLE_CELLS[role]
        if (given.get("block"), given.get("subject"), given.get("n_qubits"), given.get("mode"), given.get("noise", "")) != \
                (block, subject, n_qubits, mode, noise):
            raise ValueError(f"the role {role} names {given}, not a cell of block {block}, {subject} at {n_qubits} qubits, {mode} {noise}".rstrip())
        key = tuple(given.get(name, "" if name == "noise" else None) for name in CELL_KEYS)
        found = sets.get(key, {})
        if len(found.get("evaluation", [])) != 1 or len(found.get("calibration", [])) != 1:
            raise ValueError(f"the role {role} needs one evaluation and one calibration cell in the configuration: {key}")
        evaluation, calibration = found["evaluation"][0], found["calibration"][0]
        held = sorted(_instance(item) for item in evaluation.get("instances", evaluation.get("programs", [])))
        expected = sorted((label, operator, json.dumps(arguments, sort_keys=True)) for label, operator, arguments in INSTANCES[role])
        if held != expected:
            raise ValueError(f"the cell of {role} holds other instances than its catalogue: "
                             f"missing {sorted(set(expected) - set(held))}, not in it {sorted(set(held) - set(expected))}")
        points = {"first": 0, "count": EVALUATION_POINTS[subject]}
        if evaluation["points"] != points or calibration["points"] != {"first": 0, "count": CALIBRATION_POINTS}:
            raise ValueError(f"the role {role} has {evaluation['points']} and {calibration['points']}, not the approved "
                             f"{points} and {CALIBRATION_POINTS} calibration points")
        if evaluation["plan"] == "complete_runs":
            for cell in (evaluation, calibration):
                if cell.get("designs", BOTH) != BOTH or "valid_pairs" in cell:
                    raise ValueError(f"the cells of {role} run both designs with the valid pairs of the plan")


REPOSITORY = Path(__file__).resolve().parent.parent


def _inside(path: Path, repository: Path) -> Path:
    """The path relative to the repository; refused if it lies outside."""
    resolved, root = path.resolve(), repository.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{path} lies outside the repository {root}")
    return resolved.relative_to(root)


def build(configuration_path, roles: dict, leave_out=(), repository=None) -> dict:
    repository = Path(repository or REPOSITORY)
    relative = _inside(Path(configuration_path), repository)
    configuration, _ = read_configuration(configuration_path)
    plan_tasks(configuration)                          # the configuration must give tasks
    check_roles(roles, configuration)
    tests, left = _family(leave_out)
    return dict(campaign=configuration["campaign"], configuration=relative.as_posix(),
                configuration_sha256=sha256(configuration_path), roles=roles, confirmatory_tests=tests,
                descriptive_tests=left, level=LEVEL, resamples=RESAMPLES, seed=SEED)


def load(path, repository=None) -> dict:
    """The manifest, checked: its keys, the hash of the configuration it
    names (relative to `repository`), the roles against the configuration,
    and the tests against those the code knows."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if sorted(manifest) != sorted(KEYS):
        raise ValueError(f"a manifest has exactly the entries {', '.join(KEYS)}")
    repository = Path(repository or REPOSITORY)
    if Path(manifest["configuration"]).is_absolute():
        raise ValueError("the configuration of a manifest is named relative to the repository")
    where = repository / manifest["configuration"]
    _inside(where, repository)
    if sha256(where) != manifest["configuration_sha256"]:
        raise ValueError(f"{where} is not the configuration frozen in the manifest")
    configuration, _ = read_configuration(where)
    if configuration["campaign"] != manifest["campaign"]:
        raise ValueError("the configuration names another campaign than the manifest")
    check_roles(manifest["roles"], configuration)
    tests, left = _family(manifest["descriptive_tests"])
    if tests != manifest["confirmatory_tests"]:
        raise ValueError("the confirmatory tests of the manifest are not the family the code computes without those left out")
    for name, frozen in (("level", LEVEL), ("resamples", RESAMPLES), ("seed", SEED)):
        if manifest[name] != frozen:
            raise ValueError(f"the frozen {name} is {frozen}, not {manifest[name]}")
    return manifest


def configuration_of(manifest: dict, repository=None) -> Path:
    return Path(repository or REPOSITORY) / manifest["configuration"]


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.freeze", description="Write the frozen manifest of the study.")
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--roles", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--leave-out", action="append", default=[], help="a test of the family reported descriptively")
    given = parser.parse_args(arguments)
    try:
        out = Path(given.out)
        if out.exists():
            raise ValueError(f"{out} exists; a manifest is written once")
        manifest = build(given.configuration, json.loads(Path(given.roles).read_text(encoding="utf-8")), given.leave_out)
        out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError) as error:
        print(f"no manifest written: {error}", file=sys.stderr)
        return 2
    print(f"{out}: {len(manifest['confirmatory_tests'])} confirmatory tests, configuration {manifest['configuration_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
