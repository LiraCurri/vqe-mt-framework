"""Read-only: the convergence oracle on fault-free source runs, split by whether the run converged.

For every cell of block 1b, the fault-free source runs of the evaluation set are judged by the
repository's own function (src.analysis.baseline_runs), exactly as in the frozen analysis. Each run
has two facts: whether the oracle flags it (reported final energy further from the ground energy
than the tolerance), and whether its true energy at the returned point lies outside the correctness
region. The script counts the four combinations per cell.

Nothing is written under the records or the repository. Two files are written next to this script:
  oracle_by_convergence.csv        one row per cell
  oracle_by_convergence_info.txt   what was read, and the comparison with baselines.csv

Run from the repository folder:
    python "$HOME\\Desktop\\oracle_by_convergence.py" --results C:\\vqe_study --tables C:\\vqe_tables
"""
import sys
sys.dont_write_bytecode = True          # no __pycache__ is written into the repository
import argparse, csv, json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".", help="folder of the repository (default: the current folder)")
    parser.add_argument("--results", required=True, help="folder of the records, e.g. C:\\vqe_study")
    parser.add_argument("--campaign", default="study")
    parser.add_argument("--tables", help="folder with baselines.csv of the frozen analysis, for the comparison")
    given = parser.parse_args()
    out = Path(__file__).resolve().parent
    repo = Path(given.repo).resolve()
    if out == repo or repo in out.parents:
        print("not run: this script must lie outside the repository folder"); return 1
    sys.path.insert(0, str(repo))
    import numpy as np
    from src import analysis

    class SourceStore(analysis.Store):
        """Only the source runs of the evaluation set of one block."""
        def __init__(self, results, campaign, block):
            self.results, self.campaign = Path(results), campaign
            self.paths, self.kinds = {}, {}
            folder = self.results / campaign / block
            if not folder.is_dir():
                raise ValueError(f"no folder {folder}")
            for path in sorted(folder.rglob("source__source.npz")):
                if path.parent.parent.name != "evaluation":
                    continue
                with np.load(path, allow_pickle=False) as archive:
                    text = json.loads(str(archive["json"]))
                identity = analysis.Identity(**text["identity"])
                if identity.path(self.results) != path:
                    raise ValueError(f"{path} is not where its identity puts it")
                self.paths[identity], self.kinds[identity] = path, text["kind"]

    info = []
    print("reading the source runs of block 1b ...", flush=True)
    store = SourceStore(given.results, given.campaign, "1b")
    info.append(f"source runs of block 1b, evaluation set: {len(store.paths)}")
    table, mine = [], {}
    for cell in store.cells():
        if cell.mode == "exact":
            continue
        print(f"  {cell.subject} {cell.n_qubits}q {cell.mode} {cell.noise}", flush=True)
        rows = [r for r in analysis.baseline_runs(store, cell, designs=()) if r["run"] == "source" and r["fault_free"]]
        n = len(rows)
        inside_flagged = sum(r["convergence"] and not r["outside"] for r in rows)
        inside_passed = sum((not r["convergence"]) and not r["outside"] for r in rows)
        outside_flagged = sum(r["convergence"] and r["outside"] for r in rows)
        outside_passed = sum((not r["convergence"]) and r["outside"] for r in rows)
        inside, outside = inside_flagged + inside_passed, outside_flagged + outside_passed
        table.append([cell.subject, cell.n_qubits, cell.mode, cell.noise, n, inside, inside_flagged,
                      f"{inside_flagged / inside:.4f}" if inside else "", outside, outside_flagged,
                      f"{outside_flagged / outside:.4f}" if outside else "",
                      f"{(inside_flagged + outside_flagged) / n:.4f}", f"{outside / n:.4f}"])
        mine[(cell.subject, str(cell.n_qubits), cell.mode, cell.noise)] = ((inside_flagged + outside_flagged) / n, outside / n, n)

    with open(out / "oracle_by_convergence.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "n_qubits", "mode", "noise", "source_runs", "inside_region", "inside_flagged",
                         "inside_flag_rate", "outside_region", "outside_flagged", "outside_flag_rate",
                         "flag_rate_all", "share_outside"])
        writer.writerows(table)

    if given.tables:                                                   # the totals must be those of the frozen analysis
        path = Path(given.tables) / "baselines.csv"
        compared = differing = 0
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["block"] != "1b" or row["run"] != "source":
                    continue
                key = (row["subject"], row["n_qubits"], row["mode"], row["noise"])
                if key not in mine:
                    continue
                compared += 1
                flag, share, n = mine[key]
                if abs(flag - float(row["convergence_oracle"])) > 1e-9 or abs(share - float(row["share_outside"])) > 1e-9 \
                        or n != int(row["points"]):
                    differing += 1
                    info.append(f"DIFFERENT from baselines.csv: {key}: here {flag:.4f}, {share:.4f}, {n}; "
                                f"table {row['convergence_oracle']}, {row['share_outside']}, {row['points']}")
        info.append(f"cells compared with {path}: {compared}, different: {differing}")
        print(f"comparison with the frozen table: {compared} cells compared, {differing} different")
        if differing:
            print("WARNING: do not use oracle_by_convergence.csv before the differences are understood")
    else:
        info.append("no comparison with baselines.csv was made (--tables not given)")
    (out / "oracle_by_convergence_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"written: {out / 'oracle_by_convergence.csv'} ({len(table)} rows) and oracle_by_convergence_info.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
