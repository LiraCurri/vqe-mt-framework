"""Read-only: the Hamiltonian relations applied together, as one procedure.

For every cell of block 4b with shots (with and without noise), every starting point and every
program, the verdicts of the single relations are computed by the repository's own function
(src.analysis.metamorphic_fixed), exactly as in the frozen analysis. From them, per program:

  any         share of points at which at least one applicable relation flags (no correction)
  bonferroni  share of points at which at least one relation has a smallest p-value below
              0.05 / (number of relations x 5 parameter points)
  best        the highest rate of a single relation (the value shown in the paper)

Nothing is written under the records or the repository. Two files are written next to this script:
  relations_procedure.csv        one row per cell and program
  relations_procedure_info.txt   what was read, and the comparison with metamorphic_fixed.csv

Run from the repository folder:
    python "$HOME\\Desktop\\relations_procedure.py" --results C:\\vqe_study --tables C:\\vqe_tables
"""
import sys
sys.dont_write_bytecode = True          # no __pycache__ is written into the repository
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

LEVEL = 0.05
POINTS = 5                               # drawn parameter points of one verdict
NOT_A_RELATION = ("R0",)                 # the plain rerun is not one of the relations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".", help="folder of the repository (default: the current folder)")
    parser.add_argument("--results", required=True, help="folder of the records, e.g. C:\\vqe_study")
    parser.add_argument("--campaign", default="study")
    parser.add_argument("--tables", help="folder with metamorphic_fixed.csv of the frozen analysis, for the comparison")
    given = parser.parse_args()
    out = Path(__file__).resolve().parent
    repo = Path(given.repo).resolve()
    if out == repo or repo in out.parents:
        print("not run: this script must lie outside the repository folder"); return 1
    sys.path.insert(0, str(repo))
    import numpy as np
    from src import analysis

    class BlockStore(analysis.Store):
        """The stored files of one block only (the frozen Store reads every block)."""
        def __init__(self, results, campaign, block):
            self.results, self.campaign = Path(results), campaign
            self.paths, self.kinds = {}, {}
            folder = self.results / campaign / block
            if not folder.is_dir():
                raise ValueError(f"no folder {folder}")
            for path in sorted(folder.rglob("*.npz")):
                with np.load(path, allow_pickle=False) as archive:
                    text = json.loads(str(archive["json"]))
                identity = analysis.Identity(**text["identity"])
                if identity.path(self.results) != path:
                    raise ValueError(f"{path} is not where its identity puts it")
                self.paths[identity], self.kinds[identity] = path, text["kind"]

    info = []
    print("reading the file list of block 4b (this takes a while) ...", flush=True)
    store = BlockStore(given.results, given.campaign, "4b")
    info.append(f"files of block 4b: {len(store.paths)}")
    cells = [c for c in store.cells() if c.block == "4b" and c.shots]
    table, single = [], {}
    for cell in cells:
        print(f"  {cell.subject} {cell.n_qubits}q {cell.mode} {cell.noise}", flush=True)
        rows = analysis.metamorphic_fixed(store, cell, LEVEL)
        by_program = defaultdict(lambda: defaultdict(dict))            # program -> point -> relation -> row
        for row in rows:
            if row["relation"] in NOT_A_RELATION or not row["applicable"]:
                continue
            by_program[row["program"]][row["point"]][row["relation"]] = row
        for row in rows:                                               # single-relation rates, for the comparison
            if row["applicable"]:
                key = (cell.subject, str(cell.n_qubits), cell.mode, cell.noise, row["program"], row["relation"])
                single.setdefault(key, []).append(bool(row["flagged"]))
        for program, points in sorted(by_program.items()):
            relations = sorted({r for verdicts in points.values() for r in verdicts})
            complete = {p: v for p, v in points.items() if sorted(v) == relations}
            if len(complete) != len(points):
                info.append(f"{cell.subject} {cell.n_qubits}q {cell.mode} {cell.noise} {program}: "
                            f"{len(points) - len(complete)} points without every relation, left out")
            if not complete:
                continue
            k, n = len(relations), len(complete)
            cut = LEVEL / (k * POINTS)
            any_flag = sum(any(v[r]["flagged"] for r in relations) for v in complete.values())
            corrected = sum(any(v[r]["smallest_p"] < cut for r in relations) for v in complete.values())
            best = max(sum(v[r]["flagged"] for v in complete.values()) for r in relations)
            table.append([cell.subject, cell.n_qubits, cell.mode, cell.noise, program, k, " ".join(relations), n,
                          any_flag, f"{any_flag / n:.4f}", corrected, f"{corrected / n:.4f}", best, f"{best / n:.4f}", f"{cut:.6f}"])

    with open(out / "relations_procedure.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "n_qubits", "mode", "noise", "program", "relations", "which", "points",
                         "any_flagged", "any_rate", "bonferroni_flagged", "bonferroni_rate", "best_single_flagged",
                         "best_single_rate", "p_cut_bonferroni"])
        writer.writerows(table)

    if given.tables:                                                   # the single rates must be those of the frozen analysis
        path = Path(given.tables) / "metamorphic_fixed.csv"
        compared = differing = 0
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["block"] != "4b" or row["mode"] == "exact" or row["rate"] == "":
                    continue
                key = (row["subject"], row["n_qubits"], row["mode"], row["noise"], row["program"], row["relation"])
                if key not in single:
                    continue
                compared += 1
                mine = sum(single[key]) / len(single[key])
                if abs(mine - float(row["rate"])) > 1e-9:
                    differing += 1
                    info.append(f"DIFFERENT from metamorphic_fixed.csv: {key}: here {mine:.4f}, table {row['rate']}")
        info.append(f"single-relation rates compared with {path}: {compared}, different: {differing}")
        print(f"comparison with the frozen table: {compared} rates compared, {differing} different")
        if differing:
            print("WARNING: do not use relations_procedure.csv before the differences are understood")
    else:
        info.append("no comparison with metamorphic_fixed.csv was made (--tables not given)")
    (out / "relations_procedure_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"written: {out / 'relations_procedure.csv'} ({len(table)} rows) and relations_procedure_info.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
