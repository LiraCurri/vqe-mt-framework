"""The fault-by-check matrix: detection rate (%) of every check for every program, from the tables of the frozen analysis.

Reads regression_fixed.csv, metamorphic_fixed.csv, known_values.csv, rates.csv and conformance.csv and writes
fault_by_check_matrix_shots.csv next to this script (shot-based mode without noise), one row per subject, size and program. FF is the fault-free
program; its entries are false-alarm rates (for the comparisons of runs, those of the valid pair R0).

    python fault_by_check_matrix.py [folder of the tables]
"""
import csv, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "tables" / "vqe_tables"
MODE, NOISE = "shots", ""
RELATIONS = ["NEG", "R4", "R5(a=-1)", "R5(a=2)(b=-1)", "R6a(reversed)", "R6b(term=0)", "R9", "R6c"]
RULES = ["final", "trajectory", "symmetry", "combined_time", "combined_observable", "setup"]


def table(name):
    with open(TABLES / name, newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["mode"] == MODE and r["noise"] == NOISE]


def percent(rate, digits):
    try:
        value = 100 * float(rate)
    except (TypeError, ValueError):                       # empty, or a note such as "not applicable"
        return ""
    return f"{value:.0f}" if digits == 0 else f"{value:.1f}"


def main():
    fixed, relations, known = table("regression_fixed.csv"), table("metamorphic_fixed.csv"), table("known_values.csv")
    rates, conformance = table("rates.csv"), table("conformance.csv")
    cells = sorted({(r["subject"], r["n_qubits"]) for r in rates if r["block"] == "1b"})
    rows = []
    for subject, n in cells:
        here = lambda r: (r["subject"], r["n_qubits"]) == (subject, n)
        programs = []
        for r in [r for r in fixed if here(r)]:
            name = "FF" if r["valid"] == "True" else r["run"]          # the valid pair of the fault-free program (FF+R0)
            if name not in programs:
                programs.append(name)
        for r in [r for r in rates if here(r) and r["block"] == "1b"]:
            if r["valid"] != "True" and r["run"] not in programs:
                programs.append(r["run"])
        for r in [r for r in relations if here(r)]:
            if r["program"] not in programs:
                programs.append(r["program"])
        for program in programs:
            run = "R0" if program == "FF" else program
            row = dict(subject=subject, qubits=n, program=program)
            f = [r for r in fixed if here(r) and r["energy_rate"] != ""
                 and (r["valid"] == "True" if program == "FF" else r["run"] == program)]
            row["fixed_energy"] = percent(f[0]["energy_rate"], 0) if f else ""
            row["fixed_distribution"] = percent(f[0]["distribution_rate"], 0) if f and f[0]["distribution_rate"] != "" else ""
            for relation in RELATIONS:
                m = [r for r in relations if here(r) and r["program"] == program and r["relation"] == relation
                     and r["relation_applies"] == "True" and r["rate"] != ""]
                row[relation] = percent(m[0]["rate"], 0) if m else ""
            z = [r for r in known if here(r) and r["check"] == "zero-point energy" and r["run"] == program]
            row["zero_point"] = percent(z[0]["rate"], 0) if z else ""
            s = [r for r in known if here(r) and r["check"] == "symmetry value" and r["block"] == "1b" and r["run"] == run
                 and r["design"] == "independent"]
            row["symmetry_known"] = percent(s[0]["rate"], 0) if s else ""
            for design, tag in (("independent", "indep"), ("optimizer-shared", "shared")):
                for rule in RULES + (["setup76"] if tag == "shared" else []):
                    x = [r for r in rates if here(r) and r["block"] == "1b" and r["design"] == design and r["run"] == run and r["rule"] == rule]
                    row[f"{rule}_{tag}"] = percent(x[0]["rate"], 1) if x and x[0]["rate"] != "" else ""
            c = [r for r in conformance if here(r) and r["block"] == "1b" and r["run"] == ("source" if program == "FF" else program)]
            row["conformance"] = percent(c[0]["rate"], 0) if c else ""
            rows.append(row)
    columns = (["subject", "qubits", "program", "fixed_energy", "fixed_distribution"] + RELATIONS + ["zero_point", "symmetry_known"]
               + [f"{r}_indep" for r in RULES] + [f"{r}_shared" for r in RULES] + ["setup76_shared", "conformance"])
    out = HERE / "fault_by_check_matrix_shots.csv"
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    print(f"written: {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
