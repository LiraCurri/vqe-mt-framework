"""Read-only extraction of energy and symmetry values along complete runs.

Reads stored runs of S1 at 4 qubits under C:\\vqe_study\\study (nothing is written there) and writes two
small files next to this script:
  symmetry_traces.csv   per cell, design, run and block of 10 iterations: mean and 10%, 50%, 90% points,
                        over the starting points, of the candidate energy and of the candidate symmetry value
  symmetry_traces_info.txt   what was read (files per run, names of the reported operators)

Usage (from any folder that is NOT the repository):
    python extract_symmetry_traces.py
    python extract_symmetry_traces.py D:\\other\\place\\study      (if the records are somewhere else)
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\vqe_study\study")
OUT = Path(__file__).resolve().parent
CELLS = [("shots", ROOT / "1b" / "ising-4q-2l-b1600-s2048-candidate-1" / "shots" / "evaluation"),
         ("noisy-N1", ROOT / "1b" / "ising-4q-2l-b1600-s2048-candidate-1" / "noisy-N1" / "evaluation")]
RUNS = [("source", "source")] + [(design, run) for design in ("optimizer-shared", "independent")
                                 for run in ("R0", "A1", "A2", "A4", "A6", "C1", "A8", "M4", "O1")]
BLOCK = 10          # iterations averaged into one row


def candidates(path):
    """Candidate evaluations of one stored run: (iterations, operators), and the operator names."""
    with np.load(path, allow_pickle=False) as archive:
        values, segment = archive["values"], archive["segment"]
        names = json.loads(str(archive["json"])).get("operators", [])
    return values[segment == "candidate"], names


def main():
    if not ROOT.is_dir():
        sys.exit(f"not found: {ROOT}  (pass the folder of the campaign as the first argument)")
    rows, info = [], []
    for cell, folder in CELLS:
        if not folder.is_dir():
            info.append(f"{cell}: folder not found: {folder}")
            continue
        points = sorted(p for p in folder.iterdir() if p.is_dir())
        for design, run in RUNS:
            traces, names, missing = [], None, 0
            for point in points:
                path = point / f"{design}__{run}.npz"
                if not path.exists():
                    missing += 1
                    continue
                values, names = candidates(path)
                traces.append(values[:, :2])
            if not traces:
                info.append(f"{cell} {design} {run}: no files")
                continue
            length = min(len(t) for t in traces)
            length -= length % BLOCK
            data = np.stack([t[:length] for t in traces])                         # (points, iterations, 2)
            blocks = data.reshape(len(traces), length // BLOCK, BLOCK, 2).mean(axis=2)   # (points, blocks, 2)
            for b in range(blocks.shape[1]):
                row = [cell, design, run, b * BLOCK + 1, (b + 1) * BLOCK, len(traces)]
                for column in (0, 1):
                    v = blocks[:, b, column]
                    v = v[np.isfinite(v)]
                    row += [float(v.mean()), *[float(q) for q in np.percentile(v, [10, 50, 90])]] if len(v) else ["", "", "", ""]
                rows.append(row)
            info.append(f"{cell} {design} {run}: {len(traces)} files, {missing} missing, {length} candidate iterations used, "
                        f"operators {names}")
    with open(OUT / "symmetry_traces.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell", "design", "run", "iteration_from", "iteration_to", "points",
                         "energy_mean", "energy_p10", "energy_p50", "energy_p90",
                         "symmetry_mean", "symmetry_p10", "symmetry_p50", "symmetry_p90"])
        writer.writerows(rows)
    (OUT / "symmetry_traces_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))
    print(f"written: {OUT / 'symmetry_traces.csv'} ({len(rows)} rows) and symmetry_traces_info.txt")


if __name__ == "__main__":
    main()
