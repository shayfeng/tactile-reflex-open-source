#!/usr/bin/env python3
"""Split a simulated metrics.csv into E1 (static), E2 (slip) and E3 (unload)
CSVs, the three inputs calibrate_thresholds.py expects."""

import csv
import os
import sys

GROUPS = {
    "E1_static.csv": {"static_hold"},
    "E2_slip.csv": {"liftoff", "pull_down", "pull_relax"},
    "E3_unload.csv": {"unload"},
}


def main(run_dir: str) -> int:
    with open(os.path.join(run_dir, "phases.csv"), newline="", encoding="utf-8") as f:
        phase_of = {int(r["frame_id"]): r["phase"] for r in csv.DictReader(f)}
    with open(os.path.join(run_dir, "metrics.csv"), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    for name, phases in GROUPS.items():
        sel = [r for r in rows if phase_of.get(int(r["frame_id"])) in phases]
        with open(os.path.join(run_dir, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(sel)
        print(f"[split] {name}: {len(sel)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
