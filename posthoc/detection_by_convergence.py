"""Read-only: detection by the two-run comparison, split by whether the trusted (source) run converged.

Post hoc and descriptive. For every cell of block 1b in which fault-free source runs of the evaluation
set end both inside and outside the correctness region, the pairs of the evaluation set are judged by
the repository's own function (src.analysis.regression_runs), exactly as in the frozen analysis: the
same scores, the same thresholds from the whole calibration set of the cell, the same rules. Nothing is
calibrated again. Each starting point is then put in one of two groups by its source run:
  inside   the true energy at the point the source run returned lies inside the correctness region
  outside  it does not
(the same ground truth as `outside` in src.analysis.baseline_runs). Flags are counted per group.

What to keep in mind when reading the result:
  - the thresholds are those of all calibration pairs, so within a group the valid-pair (false-alarm)
    rate need not be near the level; the valid pairs R0, R2 and R4 are therefore reported per group
    beside the faults, and a detection rate is to be read against the valid-pair rate of its own group;
  - the groups are formed after the runs, by an outcome of the source run, and the group "outside" is
    small; this is a description of the stored runs, not a test.

Nothing is written under the records or the repository. Three files are written next to this script:
  detection_by_convergence.csv         one row per cell, design, follow-up and rule
  detection_by_convergence_pooled.csv  faults pooled and valid pairs pooled, with bootstrap intervals
  detection_by_convergence_info.txt    what was read, which cells were used, comparison with rates.csv

Run from the repository folder:
    python "$HOME\\Desktop\\detection_by_convergence.py" --results C:\\vqe_study --tables C:\\vqe_tables
"""
import sys
sys.dont_write_bytecode = True          # no __pycache__ is written into the repository
import argparse, csv, json
from pathlib import Path

BLOCK = "1b"
RULES = ("final", "trajectory", "combined_time", "symmetry", "combined_observable")
NOT_POOLED = ("O8", "C1", "C2")         # as in the pooled tests of the paper: every instance except O8, C1 and C2
RESAMPLES = 20000
SEED = 20261211


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".", help="folder of the repository (default: the current folder)")
    parser.add_argument("--results", required=True, help="folder of the records, e.g. C:\\vqe_study")
    parser.add_argument("--campaign", default="study")
    parser.add_argument("--tables", help="folder with rates.csv of the frozen analysis, for the comparison")
    parser.add_argument("--smallest-group", type=int, default=10,
                        help="a cell is used when both groups have at least this many starting points (default 10)")
    given = parser.parse_args()
    out = Path(__file__).resolve().parent
    repo = Path(given.repo).resolve()
    if out == repo or repo in out.parents:
        print("not run: this script must lie outside the repository folder"); return 1
    sys.path.insert(0, str(repo))
    import numpy as np
    from src import analysis, records

    class PartStore(analysis.Store):
        """The stored files below one folder, kept only where `wanted(path)` holds."""
        def __init__(self, results, campaign, folder, wanted):
            self.results, self.campaign = Path(results), campaign
            self.paths, self.kinds = {}, {}
            if not folder.is_dir():
                raise ValueError(f"no folder {folder}")
            for path in sorted(folder.rglob("*.npz")):
                if not wanted(path):
                    continue
                with np.load(path, allow_pickle=False) as archive:
                    text = json.loads(str(archive["json"]))
                identity = analysis.Identity(**text["identity"])
                if identity.path(self.results) != path:
                    raise ValueError(f"{path} is not where its identity puts it")
                self.paths[identity], self.kinds[identity] = path, text["kind"]

    def is_source(path):
        return path.name == f"{records.SOURCE}__{records.SOURCE}.npz" and path.parent.parent.name == "evaluation"

    def share(flags):
        decided = [f for f in flags if f is not None]
        return sum(bool(f) for f in decided), len(decided)

    def text(flagged, decided):
        return f"{flagged / decided:.4f}" if decided else ""

    info, detail, pooled, mine = [], [], [], {}
    generator = np.random.default_rng(SEED)
    root = Path(given.results) / given.campaign / BLOCK

    # ---------------------------------------------------------------- 1. where each source run ended
    print(f"reading the source runs of block {BLOCK} ...", flush=True)
    sources = PartStore(given.results, given.campaign, root, is_source)
    info.append(f"source runs of block {BLOCK}, evaluation set: {len(sources.paths)}")
    used = []
    for cell in sources.cells():
        if cell.mode == "exact":
            continue
        width = analysis.correctness_tolerance(cell)
        outside = {}
        for identity in sources.identities(cell, "evaluation"):
            record = sources.get(identity)
            outside[identity.point] = bool(record.true_values[0] - record.ground_energy > width)
        n_out = sum(outside.values())
        n_in = len(outside) - n_out
        name = f"{cell.subject} {cell.n_qubits}q {cell.mode} {cell.noise} {cell.settings}".replace("  ", " ")
        if min(n_in, n_out) < given.smallest_group:
            info.append(f"not used: {name}: inside {n_in}, outside {n_out}")
            continue
        info.append(f"used: {name}: inside {n_in}, outside {n_out}")
        used.append((cell, outside, name))
    del sources
    if not used:
        print("no cell has both groups; see the info file")

    # ---------------------------------------------------------------- 2. the pairs of the cells used
    for cell, outside, name in used:
        print(f"  {name}: reading the runs and the calibration set ...", flush=True)
        folder = cell.identity("evaluation", 0, records.SOURCE, records.SOURCE).path(given.results).parents[2]
        store = PartStore(given.results, given.campaign, folder, lambda path: True)
        rows = analysis.regression_runs(store, cell)                    # the verdicts of the frozen analysis
        head = [cell.subject, cell.n_qubits, cell.mode, cell.noise, cell.settings]
        missing = {row["point"] for row in rows} - set(outside)
        if missing:
            raise ValueError(f"{name}: no source verdict for points {sorted(missing)[:5]}")
        groups = {}
        for row in rows:
            groups.setdefault((row["design"], row["run"]), []).append(row)
        for (design, run), members in sorted(groups.items()):
            for rule in RULES:
                inside = share([m["flags"][rule] for m in members if not outside[m["point"]]])
                outer = share([m["flags"][rule] for m in members if outside[m["point"]]])
                detail.append(head + [design, run, members[0]["operator"], members[0]["valid"], rule,
                                      inside[1], inside[0], text(*inside), outer[1], outer[0], text(*outer)])
                mine[(cell.subject, str(cell.n_qubits), cell.mode, cell.noise, cell.settings, design, run, rule)] = \
                    (inside[0] + outer[0], inside[1] + outer[1])

        # faults pooled and valid pairs pooled: one value per starting point, resampled within each group
        for design in sorted({row["design"] for row in rows}):
            for what, keep in (("faults pooled", lambda r: not r["valid"] and r["run"].split("(")[0] not in NOT_POOLED
                                and r["operator"] not in NOT_POOLED),
                               ("valid pairs pooled", lambda r: r["valid"])):
                chosen = [row for row in rows if row["design"] == design and keep(row)]
                runs = sorted({row["run"] for row in chosen})
                for rule in RULES + ("trajectory minus final",):
                    by_point = {}
                    for row in chosen:
                        if rule == "trajectory minus final":
                            a, b = row["flags"]["trajectory"], row["flags"]["final"]
                            value = None if a is None or b is None else float(bool(a)) - float(bool(b))
                        else:
                            value = None if row["flags"][rule] is None else float(bool(row["flags"][rule]))
                        if value is not None:
                            by_point.setdefault(row["point"], []).append(value)
                    stat = {False: np.array([np.mean(v) for p, v in sorted(by_point.items()) if not outside[p]]),
                            True: np.array([np.mean(v) for p, v in sorted(by_point.items()) if outside[p]])}
                    if not len(stat[False]) or not len(stat[True]):
                        continue
                    drawn = {g: generator.choice(stat[g], size=(RESAMPLES, len(stat[g])), replace=True).mean(axis=1)
                             for g in stat}
                    low = lambda v: float(np.percentile(v, 2.5))
                    high = lambda v: float(np.percentile(v, 97.5))
                    difference = drawn[True] - drawn[False]
                    pooled.append(head + [design, what, len(runs), rule,
                                          len(stat[False]), f"{stat[False].mean():.4f}", f"{low(drawn[False]):.4f}", f"{high(drawn[False]):.4f}",
                                          len(stat[True]), f"{stat[True].mean():.4f}", f"{low(drawn[True]):.4f}", f"{high(drawn[True]):.4f}",
                                          f"{stat[True].mean() - stat[False].mean():.4f}", f"{low(difference):.4f}", f"{high(difference):.4f}"])
        del store

    cell_columns = ["subject", "n_qubits", "mode", "noise", "settings"]
    with open(out / "detection_by_convergence.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(cell_columns + ["design", "run", "operator", "valid", "rule", "inside_decided", "inside_flagged",
                                        "inside_rate", "outside_decided", "outside_flagged", "outside_rate"])
        writer.writerows(detail)
    with open(out / "detection_by_convergence_pooled.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(cell_columns + ["design", "group", "follow_ups", "rule",
                                        "inside_points", "inside_rate", "inside_low", "inside_high",
                                        "outside_points", "outside_rate", "outside_low", "outside_high",
                                        "outside_minus_inside", "difference_low", "difference_high"])
        writer.writerows(pooled)
    info.append(f"pooled rates: mean over starting points of the share of pooled follow-ups flagged at the point; "
                f"95% intervals from {RESAMPLES} resamples of the starting points within each group, seed {SEED}; "
                f"faults pooled: every follow-up that is not a valid pair, except {', '.join(NOT_POOLED)}")

    # ---------------------------------------------------------------- 3. the totals must be those of the frozen analysis
    if given.tables:
        path = Path(given.tables) / "rates.csv"
        compared = differing = 0
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["block"] != BLOCK:
                    continue
                key = (row["subject"], row["n_qubits"], row["mode"], row["noise"], row["settings"], row["design"], row["run"], row["rule"])
                if key not in mine:
                    continue
                compared += 1
                if mine[key] != (int(row["flagged"]), int(row["decided"])):
                    differing += 1
                    info.append(f"DIFFERENT from rates.csv: {key}: here {mine[key]}, table ({row['flagged']}, {row['decided']})")
        absent = len(mine) - compared
        info.append(f"counts compared with {path}: {compared}, different: {differing}, not found in the table: {absent}")
        print(f"comparison with the frozen table: {compared} counts compared, {differing} different, {absent} not found")
        if differing or absent:
            print("WARNING: do not use the result before the differences are understood")
    else:
        info.append("no comparison with rates.csv was made (--tables not given)")
    (out / "detection_by_convergence_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"written next to this script: detection_by_convergence.csv ({len(detail)} rows), "
          f"detection_by_convergence_pooled.csv ({len(pooled)} rows), detection_by_convergence_info.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
