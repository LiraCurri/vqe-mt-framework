"""Two descriptive assessments of the valid-pair (false-alarm) rates, computed from the tables of the frozen analysis.

1. Beta-binomial reference. A threshold taken as the 191st of 200 calibration scores has, for a new exchangeable
   score, a false-alarm probability that follows a beta distribution with parameters 10 and 191. The number of
   flagged valid pairs among m evaluation pairs then follows the beta-binomial distribution with these parameters.
   Every observed count of a single signal is compared with its 95% point. Counts of the symmetry trajectory are
   used where its scores are not all zero (under noise, and on the H2 molecule, whose ansatz does not preserve the
   symmetry). The combined rules, whose thresholds are taken at the 196th score, are not assessed in this way.
2. The difference between the two designs in the valid-pair rate of the final value, beside the estimates of H2.

Nothing but the tables is read. Written next to this script:
  valid_pair_rates.csv         one row per count of a single signal, with its upper-tail probability
  valid_pair_rates_info.txt    the summaries reported in the paper and the supplement

    python valid_pair_rates.py [folder of the tables]
"""
import csv, sys
from pathlib import Path
from scipy.stats import betabinom

HERE = Path(__file__).resolve().parent
TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "tables" / "vqe_tables"
A, B = 10, 191                                    # 200 calibration scores, level 0.05: the 191st smallest


def main():
    with open(TABLES / "rates.csv", newline="") as handle:
        valid = [r for r in csv.DictReader(handle) if r["valid"] == "True" and r["mode"] != "exact" and r["decided"] not in ("", "0")]
    info, table = [], []

    def assess(rows, name):
        beyond, smallest = [], 1.0
        for r in rows:
            k, m = int(r["flagged"]), int(r["decided"])
            p = float(betabinom.sf(k - 1, m, A, B))               # probability of k or more
            over = k > betabinom.ppf(0.95, m, A, B)
            smallest = min(smallest, p)
            table.append([name, r["block"], r["subject"], r["n_qubits"], r["mode"], r["noise"], r["design"], r["run"], r["rule"],
                          k, m, f"{p:.6f}", over])
            if over:
                beyond.append((k / m, k, m, r["subject"], r["n_qubits"], r["mode"], r["design"], r["run"], r["rule"], p))
        info.append(f"{name}: {len(rows)} counts, {len(beyond)} beyond the 95% point ({0.05 * len(rows):.2f} expected), "
                    f"smallest probability {smallest:.4f}")
        for rate, k, m, *where, p in sorted(beyond, reverse=True)[:2]:
            info.append(f"    largest: {k} of {m} ({' '.join(where)}), probability {p:.4f}")
        return len(rows), smallest

    continuous = [r for r in valid if r["rule"] in ("final", "trajectory")
                  or (r["rule"] == "symmetry" and (r["mode"] == "noisy" or r["subject"] == "h2"))]
    n1, p1 = assess(continuous, "final value, energy trajectory, symmetry trajectory")
    n2, p2 = assess([r for r in valid if r["rule"] == "setup"], "setup, 26 evaluations at the initial point")
    n3, p3 = assess([r for r in valid if r["rule"] == "setup76"], "setup, all 76 evaluations")
    info.append(f"Bonferroni: smallest probability times the number of counts: {p1 * n1:.3f} over {n1} counts; "
                f"{min(p1, p2, p3) * (n1 + n2 + n3):.3f} over all {n1 + n2 + n3} counts")

    rules = ("final", "trajectory", "symmetry", "combined_time", "combined_observable", "setup", "setup76", "trajectory_d2", "symmetry_d2")
    for run in ("R0", "R2", "R4"):
        rows = [r for r in valid if r["block"] == "1b" and r["run"] == run and r["rule"] in rules]
        k, m = sum(int(r["flagged"]) for r in rows), sum(int(r["decided"]) for r in rows)
        info.append(f"all calibrated signals and rules of the main experiments, {run}: {k} of {m} ({100 * k / m:.1f}%)")

    with open(TABLES / "regression_fixed.csv", newline="") as handle:
        fixed = [r for r in csv.DictReader(handle) if r["valid"] == "True" and r["energy_rate"] != ""]
    k = sum(round(float(r[c]) * int(r["points"])) for r in fixed for c in ("energy_rate", "distribution_rate"))
    m = 2 * sum(int(r["points"]) for r in fixed)
    info.append(f"comparisons at fixed parameters (energy and distribution distance), valid pairs: {k} of {m} ({100 * k / m:.2f}%)")

    for subject, name in (("ising", "S1 at 4 qubits"), ("h2", "S2")):
        rate = {}
        for design in ("optimizer-shared", "independent"):
            rows = [r for r in valid if r["block"] == "1b" and r["subject"] == subject and r["n_qubits"] == "4" and r["mode"] == "shots"
                    and r["design"] == design and r["rule"] == "final"]
            rate[design] = sum(int(r["flagged"]) for r in rows) / sum(int(r["decided"]) for r in rows)
        info.append(f"final value, valid pairs, {name}, shot-based: optimizer-shared {100 * rate['optimizer-shared']:.2f}%, "
                    f"independent {100 * rate['independent']:.2f}%, difference {100 * (rate['optimizer-shared'] - rate['independent']):+.2f} points")
    with open(TABLES / "confirmatory.csv", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["test"] in ("H2 S1", "H2 S2"):
                info.append(f"{r['test']}: estimate {100 * float(r['estimate']):+.2f} points")

    with open(HERE / "valid_pair_rates.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "block", "subject", "n_qubits", "mode", "noise", "design", "run", "rule", "flagged", "decided",
                         "probability_of_this_many_or_more", "beyond_95_percent_point"])
        writer.writerows(table)
    (HERE / "valid_pair_rates_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))


if __name__ == "__main__":
    main()
