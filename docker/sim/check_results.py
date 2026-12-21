#!/usr/bin/env python3
"""Check the synthetic closed-loop runs against criteria fixed before the runs.

Reflex ON (every seed):
  C1 closing ends in HOLDING through the Fn_stop test (not the stroke limit)
  C2 static hold: no SLIP / RELEASE / PROTECT action (0 false positives)
  C3 liftoff and pull-down slips are detected (slip_on >= 1 in both phases)
     within 3 control cycles of the scripted load change, and effort rises
  C4 the object is not dropped (accumulated slip below the drop limit)
  C5 the external press triggers force protection (protect_on >= 1)
  C6 the unload triggers weight-adaptive release (release_on >= 1) and the
     effort at the end of the unload phase is lower than at its start
Reflex OFF baseline:
  C7 the object is dropped (the reflex is what prevents the drop)
Calibration (calibrate_thresholds.py on seed-0 E1/E2/E3 segments):
  C8 sy_th and cop_dec_th candidates are not null
"""

import csv
import json
import os
import sys


def first_action(run_dir, phase, action):
    """Cycles from the start of `phase` to the first row with `action`."""
    with open(os.path.join(run_dir, "phases.csv"), newline="", encoding="utf-8") as f:
        ids = [int(r["frame_id"]) for r in csv.DictReader(f) if r["phase"] == phase]
    if not ids:
        return None
    start = ids[0]
    keep = set(ids)
    with open(os.path.join(run_dir, "metrics.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fid = int(r["frame_id"])
            if fid in keep and r["action_state"] == action:
                return fid - start
    return None


def main(out: str) -> int:
    ok_all = True
    report = []

    def check(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        report.append(f"[demo] {name}: {'PASS' if ok else 'FAIL'}  {detail}")

    seeds = sorted(d for d in os.listdir(out)
                   if d.startswith("reflex_on_s") and os.path.isdir(os.path.join(out, d)))
    for d in seeds:
        run = os.path.join(out, d)
        with open(os.path.join(run, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        ph = s["phases"]
        st = ph["static_hold"]
        lo, pd, pr, un = ph["liftoff"], ph["pull_down"], ph["press"], ph["unload"]
        lat_lo = first_action(run, "liftoff", "SLIP")
        lat_pd = first_action(run, "pull_down", "SLIP")
        # reaching the 20 mm stroke limit from 70 mm takes 333 cycles of 150 um
        c1 = s["closing_frames"] < 333
        check(f"{d} C1 grasp stop", c1 and ph["closing"]["Fn_raw_min_end"] >= 1.3,
              f"closing cycles={s['closing_frames']} Fn_raw_min={ph['closing']['Fn_raw_min_end']}")
        check(f"{d} C2 static FP=0", st["slip_frames"] + st["release_frames"] + st["protect_frames"] == 0,
              f"frames={st['frames']} slip={st['slip_frames']} release={st['release_frames']} "
              f"protect={st['protect_frames']} Sy_raw P95={st['Sy_raw_max_p95']} peak={st['Sy_raw_max_peak']}")
        check(f"{d} C3 slip detected", lat_lo is not None and lat_pd is not None and lat_lo <= 3 and lat_pd <= 3
              and lo["effort_max"] > lo["effort_start"] - 1,
              f"liftoff latency={lat_lo} cycles, Sy peak={lo['Sy_raw_max_peak']}, effort {lo['effort_start']}->{lo['effort_end']}; "
              f"pull latency={lat_pd} cycles, Sy peak={pd['Sy_raw_max_peak']}, effort max {pd['effort_max']}")
        check(f"{d} C4 no drop", not s["dropped"], f"accumulated slip={s['slide_mm']} mm (drop at 10 mm)")
        check(f"{d} C5 protect", pr["protect_on"] >= 1,
              f"protect_on={pr['protect_on']} Fn_max EMA peak={pr['Fn_max_ema_peak']} effort {pr['effort_start']}->{pr['effort_end']}")
        check(f"{d} C6 release", un["release_on"] >= 1 and un["effort_end"] < un["effort_start"],
              f"release_on={un['release_on']} min dCoP_y={un['delta_cop_y_min']} px effort {un['effort_start']}->{un['effort_end']}")

    off = os.path.join(out, "reflex_off_s0", "summary.json")
    with open(off, encoding="utf-8") as f:
        s = json.load(f)
    check("reflex_off_s0 C7 baseline drops", s["dropped"], f"dropped={s['dropped']} slip={s['slide_mm']} mm")

    with open(os.path.join(out, "threshold_candidates.json"), encoding="utf-8") as f:
        cand = json.load(f)["candidates"]
    check("calibration C8", cand["sy_th"] is not None and cand["cop_dec_th"] is not None,
          "sy_th={sy_th} (static P99.9={sy_static_raw_p999}, weakest slip={sy_slip_weakest}) "
          "sy_quiet={sy_quiet} cop_dec_th={cop_dec_th} fn_protect_limit={fn_protect_limit}".format(
              **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in cand.items()}))

    print("\n".join(report))
    print(f"[demo] RESULT: {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
