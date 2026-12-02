"""Start or continue a campaign described in a configuration file.

    python -m src.start <configuration.json> --results <directory> --workers 8
    python -m src.start <configuration.json> --results <directory> --list

The configuration names the campaign, the seed root of each set and the
cells to run. Each cell names its plan, one of the functions of
`campaign` (complete_runs, run_relations, fixed_evaluations, characterizations), and gives its
arguments by name; "set" stands for the set, "points" is given as
{"first": 0, "count": 200}, and programs and relations are given as
{"label": ..., "operator": ..., "arguments": {...}} and
{"label": ..., "relation": ..., "arguments": {...}}.

The code has to be committed, and a campaign is continued with the code
version it was started with; --allow-uncommitted and --allow-new-version
lift the two conditions, for trials and after a deliberate change.

With --list nothing is executed: the cells are listed with the number of
their runs and of the files present for them. Starting the same configuration again
continues it; runs that are stored are not repeated."""
from __future__ import annotations

import argparse
import collections
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":                      # before the numerical libraries are loaded, here and in the workers:
    for _variable in THREAD_VARIABLES:          # one thread per process, the worker processes are the parallelism
        os.environ[_variable] = "1"

from . import campaign, records  # noqa: E402

PLANS = {"complete_runs": campaign.complete_runs, "run_relations": campaign.run_relations,
         "fixed_evaluations": campaign.fixed_evaluations, "characterizations": campaign.characterizations}
SYNCHRONIZED = ("onedrive", "dropbox", "google drive", "googledrive", "icloud")
TOP_LEVEL = ("campaign", "roots", "cells")


def _no_repeated_names(pairs):
    names = [name for name, _ in pairs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"the configuration gives {', '.join(repeated)} twice in one place")
    return dict(pairs)


def read_configuration(path) -> tuple[dict, str]:
    """The configuration and the text it was read from."""
    text = Path(path).read_text(encoding="utf-8")
    configuration = json.loads(text, object_pairs_hook=_no_repeated_names)
    if not isinstance(configuration, dict) or sorted(configuration) != sorted(TOP_LEVEL):
        raise ValueError(f"the configuration has exactly the entries {', '.join(TOP_LEVEL)}")
    return configuration, text


def _whole(value, name, least=0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name} must be a whole number, at least {least}; got {value!r}")
    return value


def _entries(items, name, second) -> list:
    """Programs or relations of a cell as (label, operator or relation, arguments)."""
    if not isinstance(items, list):
        raise ValueError(f"{name} is a list")
    entries = []
    for item in items:
        if not isinstance(item, dict) or not {"label", second} <= set(item) or set(item) - {"label", second, "arguments"}:
            raise ValueError(f"an entry of {name} has 'label', '{second}' and, where needed, 'arguments'; got {item!r}")
        arguments = item.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError(f"the arguments of {item['label']!r} are given by name")
        entries.append((item["label"], item[second], arguments if second == "operator" else (arguments or {})))
    return entries


def cell_tasks(name: str, roots: dict, cell: dict, where: str = "a cell") -> list:
    """Tasks of one cell of the configuration."""
    if not isinstance(cell, dict) or cell.get("plan") not in PLANS:
        raise ValueError(f"{where} names its plan, one of {', '.join(PLANS)}")
    try:
        return _cell_tasks(name, roots, cell)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{where} ({cell['plan']}): {error}") from error


def _cell_tasks(name: str, roots: dict, cell: dict) -> list:
    plan = PLANS[cell["plan"]]
    parameters = inspect.signature(plan).parameters
    given = {("set_name" if key == "set" else key): value for key, value in cell.items() if key != "plan"}
    unknown = sorted(set(given) - set(parameters) | {key for key in ("campaign", "roots", "set_name") if key in cell})
    if unknown:
        raise ValueError(f"entries the plan does not know: {', '.join(unknown)}")
    missing = sorted(key for key, parameter in parameters.items()
                     if parameter.default is inspect.Parameter.empty and key not in given and key not in ("campaign", "roots"))
    if missing:
        raise ValueError(f"lacks {', '.join(missing)}")
    points = given["points"]
    if not isinstance(points, dict) or sorted(points) != ["count", "first"]:
        raise ValueError("points are given as {\"first\": ..., \"count\": ...}")
    first, count = _whole(points["first"], "the first point"), _whole(points["count"], "the number of points", 1)
    given["points"] = range(first, first + count)
    for key in ("n_qubits", "layers", "shots", "budget", "parameter_points", "starts"):
        if key in given:
            _whole(given[key], key)
    for key, second in (("instances", "operator"), ("programs", "operator"), ("relations", "relation")):
        if key in given:
            given[key] = _entries(given[key], key, second)
    for key in ("designs", "valid_pairs", "checkpoints", "operators"):
        if key in given:
            if not isinstance(given[key], list):
                raise ValueError(f"{key} is a list")
            given[key] = tuple(given[key])
    return plan(campaign=name, roots=roots, **given)


def plan_tasks(configuration: dict) -> list[list]:
    """Tasks of every cell of the configuration, cell by cell."""
    name, roots, cells = (configuration[key] for key in TOP_LEVEL)
    if not isinstance(name, str) or not name:
        raise ValueError("the campaign has a name")
    if not isinstance(roots, dict) or sorted(roots) != sorted(records.SETS):
        raise ValueError(f"roots gives one seed root for each of {', '.join(records.SETS)}")
    roots = {key: _whole(value, f"the seed root of {key}") for key, value in roots.items()}
    if not isinstance(cells, list) or not cells:
        raise ValueError("cells is a list with at least one cell")
    return [cell_tasks(name, roots, cell, f"cell {number}") for number, cell in enumerate(cells, 1)]


def results_directory(path) -> Path:
    """The directory for the results, refused where files are synchronized
    or where it lies inside the repository."""
    results = Path(path).expanduser().resolve()
    lowered = [part.lower() for part in results.parts]
    if any(word in part for part in lowered for word in SYNCHRONIZED):
        raise ValueError(f"{results} lies in a synchronized folder; results are written to a folder that is not")
    repository = Path(__file__).resolve().parent.parent
    if results == repository or repository in results.parents:
        raise ValueError(f"{results} lies inside the repository; results are kept outside it")
    return results


def keep_configuration(text: str, results: Path, name: str) -> tuple[Path, bool]:
    """A copy of the configuration text beside the results, named by its
    content, so that every configuration a campaign was started with is
    kept. Returns the file and whether it is new."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    path = results / name / f"configuration-{digest}.json"
    if path.exists():
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path, True


def accept_version(results: Path, name: str, allow_uncommitted: bool, allow_new_version: bool) -> tuple[Path, str, bool]:
    """Check the state of the code against the conditions for a start and
    return the file of the campaign's code versions, the version of now and
    whether it is new to the campaign."""
    commit = records.environment()["commit"]
    if not allow_uncommitted and (commit == "unknown" or "+" in commit):
        raise ValueError(f"the code is not a committed version (state: {commit}); commit every change first, "
                         "or pass --allow-uncommitted for a trial")
    path = results / name / "code-versions.txt"
    known = path.read_text(encoding="utf-8").split() if path.exists() else []
    if known and commit not in known and not allow_new_version:
        raise ValueError(f"the campaign {name!r} was run with the code version {known[-1]}, the code is now {commit}; "
                         "pass --allow-new-version if the campaign is to continue with the changed code")
    return path, commit, commit not in known


def listing(configuration: dict, cells: list[list], results: Path) -> str:
    """The cells with the number of their runs and of the files that exist
    for them. Whether a file can be used is found by a start, which reads it."""
    lines, total, files = [], 0, 0
    for number, (cell, tasks) in enumerate(zip(configuration["cells"], cells), 1):
        present = sum(records.done(task.identity, results) for task in tasks)
        shown = dict(cell, n_qubits=f"{cell['n_qubits']}q", layers=f"{cell['layers']}l", shots=f"{cell.get('shots')} shots")
        described = " ".join(str(shown[key]) for key in ("plan", "block", "subject", "n_qubits", "layers", "mode", "shots", "noise", "set",
                                                         "settings", "budget") if key in cell)
        lines.append(f"cell {number:>3}: {len(tasks):>7} runs, {present:>7} files present   {described}")
        total, files = total + len(tasks), files + present
    lines.append(f"all cells: {total} runs, {files} files present (not read here; a start reads every one), "
                 f"{total - files} without a file")
    return "\n".join(lines)


def _note_version(path: Path, commit: str, new: bool) -> None:
    if new:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(commit + "\n")


class Progress:
    """Prints a line after the first run and then at most once per interval.
    The time remaining is estimated from the most recent runs, so that a
    slow first phase does not set the estimate for the whole campaign."""

    def __init__(self, interval: float = 30.0, out=None, window: int = 200):
        self.interval, self.out = interval, out or sys.stdout
        self.began = self.last = time.monotonic()
        self.failed = 0
        self.printed = False
        self.recent = collections.deque(maxlen=window)

    def __call__(self, done, total, identity, status):
        self.failed += status == "failed"
        now = time.monotonic()
        self.recent.append(now)
        if self.printed and done != total and now - self.last < self.interval:
            return
        self.printed, self.last = True, now
        if done == total:
            remaining = "none"
        elif len(self.recent) < min(10, self.recent.maxlen):
            remaining = "not estimated yet"
        else:
            remaining = "about " + _duration((now - self.recent[0]) / (len(self.recent) - 1) * (total - done))
        print(f"{done:>7} of {total}   failed {self.failed}   elapsed {_duration(now - self.began)}   "
              f"remaining {remaining}", file=self.out, flush=True)


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m{int(seconds % 60):02d}s"


def start(configuration_path, results, workers: int = 1, list_only: bool = False, out=None,
          allow_uncommitted: bool = False, allow_new_version: bool = False) -> int:
    """Start or continue the campaign; returns 0 when every run of the
    configuration is stored and usable, 1 otherwise."""
    out = out or sys.stdout
    configuration, text = read_configuration(configuration_path)
    cells = plan_tasks(configuration)
    tasks = [task for cell in cells for task in cell]
    results = results_directory(results)
    campaign.check(tasks, results)
    if _whole(workers, "the number of workers", 1) > (os.cpu_count() or 1):
        raise ValueError(f"{workers} workers on a machine with {os.cpu_count()} processors")
    print(listing(configuration, cells, results), file=out, flush=True)
    if list_only:
        return 0
    campaign.preflight(tasks)
    versions, commit, new_version = accept_version(results, configuration["campaign"], allow_uncommitted, allow_new_version)
    kept, new = keep_configuration(text, results, configuration["campaign"])
    try:
        outcome = campaign.execute(tasks, results, workers, Progress(out=out), before=lambda: _note_version(versions, commit, new_version))
    except (ValueError, RuntimeError):          # refused before any run: this configuration did not start the campaign
        if new:
            kept.unlink()
        raise
    report = [f"stored {outcome.stored}, present before {outcome.present}, failed {len(outcome.failed)}, "
              f"unusable {len(outcome.unusable)}; configuration kept as {kept.name}"]
    for title, entries in (("failed", outcome.failed), ("unusable", outcome.unusable)):
        report += [f"{title}: {identity.path('.').as_posix()}\n{message.rstrip()}" for identity, message in entries]
    problems = results / configuration["campaign"] / "problems.txt"
    if outcome.complete:
        if problems.exists():
            problems.unlink()
        print(report[0], file=out)
        print("the campaign is complete", file=out, flush=True)
        return 0
    problems.write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print(report[0], file=out)
    print(f"the campaign is not complete; the runs concerned are listed in {problems}", file=out, flush=True)
    return 1


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.start", description="Start or continue a campaign.")
    parser.add_argument("configuration", help="configuration file of the campaign (JSON)")
    parser.add_argument("--results", required=True, help="directory for the results, outside the repository")
    parser.add_argument("--workers", type=int, default=1, help="number of processes (default 1)")
    parser.add_argument("--list", action="store_true", dest="list_only", help="list the cells and stop")
    parser.add_argument("--allow-uncommitted", action="store_true", help="start although the code is not committed (trials)")
    parser.add_argument("--allow-new-version", action="store_true",
                        help="continue a campaign with a code version other than the one it was run with")
    given = parser.parse_args(arguments)
    try:
        return start(given.configuration, given.results, given.workers, given.list_only,
                     allow_uncommitted=given.allow_uncommitted, allow_new_version=given.allow_new_version)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"not started: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped; the same command continues the campaign", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
