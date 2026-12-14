"""Read-only: do the estimates of H2, H3, H5 and H10 (H3) hold when the calibration is resampled too?

The frozen analysis resamples the evaluation points and keeps the thresholds fixed. This script
repeats the bootstrap with the calibration points resampled as well: in every resample the
thresholds are computed again from the resampled calibration pairs, the verdicts of every
evaluation pair are decided again, and the evaluation points are resampled. Calibration and
evaluation points are resampled separately; a calibration point keeps its pairs of both designs.

Scores, thresholds and verdicts of the frozen analysis come from the repository's own functions
(src.analysis.regression_runs, src.analysis.Calibration, src.signals.threshold). Before anything
is resampled, the script checks that
  (1) its own verdicts, from the stored scores and the original thresholds, equal those of the
      frozen analysis for every pair, and
  (2) its estimates equal those of confirmatory.csv (with --tables).

Nothing is written under the records or the repository. Two files are written next to this script:
  calibration_resampling.csv        one row per test
  calibration_resampling_info.txt   what was read and the two checks

Run from the repository folder:
    python "$HOME\\Desktop\\calibration_resampling.py" --results C:\\vqe_study --tables C:\\vqe_tables
"""
import sys
sys.dont_write_bytecode = True          # no __pycache__ is written into the repository
import argparse, csv, json, math
from pathlib import Path

LEVEL = 0.05
RESAMPLES = 20000
SEED = 20261211                          # of this descriptive analysis; not the seed of the frozen analysis
OS, IND = "optimizer-shared", "independent"
TESTS = {"s1": (("H2 S1", "H2"), ("H3 S1", "H3"), ("H5 S1", "H5")),
         "s2": (("H2 S2", "H2"), ("H3 S2", "H3"), ("H5 S2", "H5")),
         "s3": (("H10 (H3) S3", "H3"),)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".", help="folder of the repository (default: the current folder)")
    parser.add_argument("--results", required=True, help="folder of the records, e.g. C:\\vqe_study")
    parser.add_argument("--campaign", default="study")
    parser.add_argument("--tables", help="folder with confirmatory.csv of the frozen analysis, for the comparison")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    given = parser.parse_args()
    out = Path(__file__).resolve().parent
    repo = Path(given.repo).resolve()
    if out == repo or repo in out.parents:
        print("not run: this script must lie outside the repository folder"); return 1
    sys.path.insert(0, str(repo))
    import numpy as np
    from src import analysis, inference, signals

    class CellStore(analysis.Store):
        """The stored complete runs of one cell only (the frozen Store reads every block)."""
        def __init__(self, results, campaign, cell):
            self.results, self.campaign = Path(results), campaign
            self.paths, self.kinds = {}, {}
            probe = cell.identity("evaluation", 0, "source", "source").path(self.results)
            folder = probe.parents[2]                       # .../block/<cell folder>/<mode>
            if not folder.is_dir():
                raise ValueError(f"no folder {folder}")
            for path in sorted(folder.rglob("*.npz")):
                with np.load(path, allow_pickle=False) as archive:
                    text = json.loads(str(archive["json"]))
                identity = analysis.Identity(**text["identity"])
                if identity.path(self.results) != path:
                    raise ValueError(f"{path} is not where its identity puts it")
                if cell.holds(identity):
                    self.paths[identity], self.kinds[identity] = path, text["kind"]

    def order_index(n, alpha):                              # as src.signals.threshold: the k-th smallest
        k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
        if n == 0 or k > n:
            raise ValueError(f"{n} scores are too few for alpha = {alpha}")
        return k - 1

    roles = json.loads((repo / "configurations" / "production_roles.json").read_text(encoding="utf-8"))
    frozen = {}
    if given.tables:
        with open(Path(given.tables) / "confirmatory.csv", newline="") as handle:
            frozen = {row["test"]: row for row in csv.DictReader(handle)}
    info, table, problems = [], [], 0
    rng = np.random.default_rng(SEED)

    for role, tests in TESTS.items():
        cell = analysis.Cell(campaign=given.campaign, **roles[role])
        print(f"{role}: reading the file list ...", flush=True)
        store = CellStore(given.results, given.campaign, cell)
        info.append(f"{role}: {len(store.paths)} files")
        print(f"{role}: scores and verdicts of the frozen analysis ({len(store.paths)} files) ...", flush=True)
        rows = analysis.regression_runs(store, cell, LEVEL)
        flags = inference.Flags(rows, role)
        for p in flags.problems:                            # the labels of block 0 are not read here and are not needed
            if "labels of the exact characterization" in p:
                continue
            info.append("PROBLEM " + p); problems += 1
        pooled, loop = inference.faults_pooled(flags), flags.runs(inference.LOOP)
        runs = sorted(set(pooled) | set(loop))
        points = flags.points
        by = {(r["point"], r["design"], r["run"]): r for r in rows}
        lengths = sorted({None if r["scores"]["length"] == cell.budget else r["scores"]["length"] for r in rows if r["run"] in runs},
                         key=lambda v: -1 if v is None else v)
        which = {length: i for i, length in enumerate(lengths)}

        # evaluation scores: arrays (points, runs) per design
        final, traj, part = {}, {}, {}
        for design in (OS, IND):
            final[design] = np.full((len(points), len(runs)), np.nan); traj[design] = np.full_like(final[design], np.nan)
            part[design] = np.zeros((len(points), len(runs)), dtype=int)
            for i, point in enumerate(points):
                for j, run in enumerate(runs):
                    row = by.get((point, design, run))
                    if row is None:
                        raise ValueError(f"{role}: no pair for point {point}, {design}, {run}")
                    s = row["scores"]
                    final[design][i, j], traj[design][i, j] = s["final"], s["trajectory"]
                    part[design][i, j] = which[None if s["length"] == cell.budget else s["length"]]

        # calibration scores: arrays (calibration points) per design; the same points in the same order for both designs
        cal_points = store.points(cell, "calibration", OS)
        if cal_points != store.points(cell, "calibration", IND):
            raise ValueError(f"{role}: the two designs do not have the same calibration points")
        cal_final, cal_traj = {}, {}
        for design in (OS, IND):
            cal = analysis.calibration(store, cell, design)
            if len(cal.pairs) != len(cal_points):
                raise ValueError(f"{role}: {design}: {len(cal.pairs)} calibration pairs for {len(cal_points)} points")
            cal_final[design] = np.array(cal.scores("final"), dtype=float)
            cal_traj[design] = np.array([cal.scores("trajectory", length) for length in lengths], dtype=float)   # (lengths, points)
            for alpha in (LEVEL, LEVEL / 2):                 # the order statistic used here is the repository's threshold
                assert np.sort(cal_final[design])[order_index(len(cal_points), alpha)] == signals.threshold(cal_final[design], alpha)
        n_cal, n_eval = len(cal_points), len(points)
        k_full, k_half = order_index(n_cal, LEVEL), order_index(n_cal, LEVEL / 2)
        info.append(f"{role}: {n_eval} evaluation points, {n_cal} calibration points, {len(pooled)} pooled instances, "
                    f"{len(loop)} optimizer instances, trajectory lengths {['full' if l is None else l for l in lengths]}")

        cols_pooled = [runs.index(r) for r in pooled]; cols_loop = [runs.index(r) for r in loop]

        def decide(c):
            """Per-point statistics of H2, H3 and H5 with thresholds from the calibration points `c`."""
            verdict = {}
            for design in (OS, IND):
                f, t = np.sort(cal_final[design][c]), np.sort(cal_traj[design][:, c], axis=1)
                verdict[design, "final"] = final[design] > f[k_full]
                verdict[design, "trajectory"] = traj[design] > t[:, k_full][part[design]]
                verdict[design, "combined_time"] = (final[design] > f[k_half]) | (traj[design] > t[:, k_half][part[design]])
            d = {"H2": (verdict[OS, "final"][:, cols_pooled].astype(float) - verdict[IND, "final"][:, cols_pooled]).mean(axis=1),
                 "H3": (verdict[OS, "trajectory"][:, cols_pooled].astype(float) - verdict[OS, "final"][:, cols_pooled]).mean(axis=1)}
            if cols_loop:
                d["H5"] = (verdict[OS, "combined_time"][:, cols_loop].astype(float) - verdict[IND, "combined_time"][:, cols_loop]).mean(axis=1)
            return d, verdict

        # check (1): the verdicts recomputed here equal those of the frozen analysis, pair by pair
        base, verdict = decide(np.arange(n_cal))
        differing = 0
        for design in (OS, IND):
            for rule in ("final", "trajectory", "combined_time"):
                for i, point in enumerate(points):
                    for j, run in enumerate(runs):
                        if bool(verdict[design, rule][i, j]) != bool(by[(point, design, run)]["flags"][rule]):
                            differing += 1
        info.append(f"{role}: verdicts recomputed here and different from the frozen analysis: {differing}")
        problems += differing

        # the bootstrap: calibration and evaluation points resampled separately
        print(f"{role}: {given.resamples} resamples ...", flush=True)
        names = [h for _, h in tests]
        joint = {h: np.empty(given.resamples) for h in names}
        fixed = {h: np.empty(given.resamples) for h in names}
        for b in range(given.resamples):
            c, e = rng.integers(0, n_cal, n_cal), rng.integers(0, n_eval, n_eval)
            d, _ = decide(c)
            for h in names:
                joint[h][b] = d[h][e].mean()
                fixed[h][b] = base[h][e].mean()
        for test, h in tests:
            estimate = float(base[h].mean())
            row = frozen.get(test)
            if row is not None:                               # check (2): the estimate is that of the frozen table
                same = abs(estimate - float(row["estimate"])) < 1e-12 and len(points) == int(row["points"])
                info.append(f"{test}: estimate here {estimate:.6f}, frozen table {float(row['estimate']):.6f}: {'same' if same else 'DIFFERENT'}")
                problems += 0 if same else 1
            lo_f, hi_f = np.percentile(fixed[h], [2.5, 97.5]); lo_j, hi_j = np.percentile(joint[h], [2.5, 97.5])
            table.append([test, len(points), n_cal, f"{estimate:.6f}",
                          row["interval_low"] if row else "", row["interval_high"] if row else "",
                          f"{lo_f:.6f}", f"{hi_f:.6f}", f"{lo_j:.6f}", f"{hi_j:.6f}", f"{float(joint[h].mean()):.6f}",
                          f"{float(np.mean(joint[h] <= 0.0)):.6f}", given.resamples, SEED])

    with open(out / "calibration_resampling.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test", "evaluation_points", "calibration_points", "estimate", "frozen_interval_low", "frozen_interval_high",
                         "thresholds_fixed_low", "thresholds_fixed_high", "calibration_resampled_low", "calibration_resampled_high",
                         "calibration_resampled_mean", "share_of_resamples_at_or_below_zero", "resamples", "seed"])
        writer.writerows(table)
    if not given.tables:
        info.append("no comparison with confirmatory.csv was made (--tables not given)")
    info.append(f"problems: {problems}")
    (out / "calibration_resampling_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"problems found by the two checks: {problems}")
    if problems:
        print("WARNING: do not use calibration_resampling.csv before the problems are understood")
    print(f"written: {out / 'calibration_resampling.csv'} ({len(table)} rows) and calibration_resampling_info.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
