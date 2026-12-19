"""Compare raw worker runs, keeping trial 0 in the CSVs but out of statistics."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

CASES = {
    # shared tokens: (first sibling hit, promoted hit, exact repeat hit)
    1776: {1800: (0, 1536, 1792), 1786: (1536, 1536, 1536)},
    1792: {1807: (1792, 1792, 1792)},
    3824: {3848: (2048, 3584, 3840)},
    1788: {"doc": (0, 1536, 1792)},
}


def read(root, name):
    runs = {}
    for suffix in ("", "-doc"):
        with (root / f"{name}{suffix}.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                trial, length, shared, step, hit = (
                    int(row[k]) for k in ("trial", "length", "shared", "step", "cached")
                )
                case = "doc" if suffix else length
                first, promoted, exact = CASES[shared][case]
                later = promoted if name == "enabled" else first
                assert hit == [0, first, later, later, later, exact][step], row
                assert len(json.loads(row["tokens"])) == 8
                assert trial in range(9)
                if trial:
                    group = runs.setdefault(case, {})
                    assert (trial, step) not in group
                    group[trial, step] = row
    assert set(runs) == {1800, 1786, 1807, 3848, "doc"}
    assert all(len(group) == 48 for group in runs.values())
    return runs


def metrics(group):
    def values(field, steps):
        return [float(row[field]) for (_, step), row in group.items() if step in steps]

    ttft = [median(values("ttft_ms", steps)) for steps in ([0], [1], [2, 3, 4], [5])]
    sums = [
        sum(float(group[i, step]["ttft_ms"]) for step in range(5)) for i in range(1, 9)
    ]
    return [*ttft, median(sums), median(values("tpot_ms", range(6)))]


def main(root):
    runs = {name: read(root, name) for name in ("master", "enabled", "disabled")}
    print("case run cold discovery later repeat sum_first_five tpot exact_vs_master first_vs_master")
    for case, base in runs["master"].items():
        for name, data in runs.items():
            group = data[case]
            assert all(group[k]["length"] == base[k]["length"] for k in base)
            pairs = [(json.loads(base[k]["tokens"]), json.loads(group[k]["tokens"])) for k in base]
            print(case, name, *(f"{x:.2f}" for x in metrics(group)),
                  sum(a == b for a, b in pairs), sum(a[0] == b[0] for a, b in pairs))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
