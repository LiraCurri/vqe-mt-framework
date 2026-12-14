"""Read-only extraction of the difference between a follow-up run and its source run, along the run.

For S1 at 4 qubits (with and without noise), for each starting point, the candidate evaluations of a
follow-up run are subtracted from those of the source run of the same point, iteration by iteration.
Written next to this script (nothing is written under the records):
  pair_differences.csv   per cell, design, run and block of 10 iterations, over the starting points:
                         signed difference (mean, 10%, 50%, 90%) and absolute difference (mean, 50%, 90%, 95%)
                         of the energy and of the symmetry value
  pair_differences_info.txt   what was read

Usage (from any folder; the script itself must not be inside the repository):
    python extract_pair_differences.py
"""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\vqe_study\study")
OUT = Path(__file__).resolve().parent
CELLS = [("shots", ROOT / "1b" / "ising-4q-2l-b1600-s2048-candidate-1" / "shots" / "evaluation"),
         ("noisy-N1", ROOT / "1b" / "ising-4q-2l-b1600-s2048-candidate-1" / "noisy-N1" / "evaluation")]
FOLLOW = ("R0", "R2", "R4", "A1", "A2", "A4", "A6", "A7", "A8", "C1", "M3", "M4",
          "O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8")
DESIGNS = ("optimizer-shared", "independent")
BLOCK = 10


def candidates(path):
    with np.load(path, allow_pickle=False) as archive:
        values, segment = archive["values"], archive["segment"]
    return values[segment == "candidate"][:, :2]


def main():
    if not ROOT.is_dir():
        sys.exit(f"not found: {ROOT}  (pass the folder of the campaign as the first argument)")
    rows, info = [], []
    for cell, folder in CELLS:
        if not folder.is_dir():
            info.append(f"{cell}: folder not found: {folder}")
            continue
        points = sorted(p for p in folder.iterdir() if p.is_dir())
        sources = {}
        for point in points:
            path = point / "source__source.npz"
            if path.exists():
                sources[point.name] = candidates(path)
        info.append(f"{cell}: {len(sources)} source runs of {len(points)} points")
        for design in DESIGNS:
            for run in FOLLOW:
                diffs, missing = [], 0
                for point in points:
                    path = point / f"{design}__{run}.npz"
                    if not path.exists() or point.name not in sources:
                        missing += 1
                        continue
                    follow, source = candidates(path), sources[point.name]
                    n = min(len(follow), len(source))
                    diffs.append(follow[:n] - source[:n])
                if not diffs:
                    info.append(f"{cell} {design} {run}: no files")
                    continue
                length = min(len(d) for d in diffs)
                length -= length % BLOCK
                if length == 0:
                    info.append(f"{cell} {design} {run}: fewer than {BLOCK} common iterations")
                    continue
                data = np.stack([d[:length] for d in diffs]).reshape(len(diffs), length // BLOCK, BLOCK, 2)
                signed, absolute = data.mean(axis=2), np.abs(data).mean(axis=2)          # (points, blocks, 2)
                for b in range(signed.shape[1]):
                    row = [cell, design, run, b * BLOCK + 1, (b + 1) * BLOCK, len(diffs)]
                    for column in (0, 1):
                        s, a = signed[:, b, column], absolute[:, b, column]
                        s, a = s[np.isfinite(s)], a[np.isfinite(a)]
                        row += ([float(s.mean()), *[float(q) for q in np.percentile(s, [10, 50, 90])],
                                 float(a.mean()), *[float(q) for q in np.percentile(a, [50, 90, 95])]]
                                if len(s) else [""] * 8)
                    rows.append(row)
                info.append(f"{cell} {design} {run}: {len(diffs)} pairs, {missing} missing, {length} common candidate iterations")
    names = ["signed_mean", "signed_p10", "signed_p50", "signed_p90", "abs_mean", "abs_p50", "abs_p90", "abs_p95"]
    with open(OUT / "pair_differences.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell", "design", "run", "iteration_from", "iteration_to", "pairs"]
                        + ["energy_" + n for n in names] + ["symmetry_" + n for n in names])
        writer.writerows(rows)
    (OUT / "pair_differences_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))
    print(f"written: {OUT / 'pair_differences.csv'} ({len(rows)} rows) and pair_differences_info.txt")


if __name__ == "__main__":
    main()
