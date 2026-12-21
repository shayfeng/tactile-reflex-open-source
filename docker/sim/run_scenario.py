#!/usr/bin/env python3
"""Run the unmodified TactileReflex controller (tactile_exp_v1.py) in a
synthetic closed loop and check its reflex events phase by phase.

The scripted protocol follows the paper's Phase-1/Phase-2 trial protocol
(grasp on support -> static hold -> liftoff -> pull downward -> press ->
unload), applied to the synthetic world in tactile_sim.py.

Outputs (in --out_dir): metrics.csv and config.json written by the controller,
phases.csv (frame_id -> phase), and summary.json with the per-phase checks.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import types
from types import SimpleNamespace

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tactile_sim  # noqa: E402  (path set above)


def load_controller_module(repo: str):
    """Import tactile_exp_v1.py with simulated camera and gripper backends."""
    fake = types.ModuleType("piper_sdk")
    fake.C_PiperInterface_V2 = tactile_sim.SimPiper
    sys.modules["piper_sdk"] = fake
    cv2.VideoCapture = tactile_sim.SimCamera  # used only inside the controller
    spec = importlib.util.spec_from_file_location("tactile_exp_v1", os.path.join(repo, "tactile_exp_v1.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# phase name, number of frames, world updates applied at the first frame
PROTOCOL = [
    ("static_hold", 150, {"load_n": 0.0}),
    ("liftoff", 120, {"load_n": 3.0}),
    ("pull_down", 50, {"load_n": 4.2}),
    ("pull_relax", 70, {"load_n": 3.0}),
    ("press", 50, {"n_ext": 5.0}),
    ("press_relax", 60, {"n_ext": 0.0}),
    ("unload", 100, {"load_ramp": (3.0, 1.0, 15)}),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=os.environ.get("TACTILE_REPO", "/opt/tactile-reflex"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reflex_off", action="store_true",
                    help="baseline: disable all three reflex channels (grasp at fixed effort)")
    ap.add_argument("--sy_th", type=float, default=0.20)
    ap.add_argument("--sy_quiet", type=float, default=0.12)
    ap.add_argument("--cop_dec_th", type=float, default=-10.0)
    ap.add_argument("--fn_protect_limit", type=float, default=45.0)
    ap.add_argument("--fn_stop", type=float, default=1.3)
    args = ap.parse_args()

    mod = load_controller_module(args.repo)
    world = tactile_sim.SimWorld(seed=args.seed)
    tactile_sim.SimCamera.world = world

    big = 1e9
    params = mod.ReflexParams(
        hz=1000.0,  # no pacing: the simulation advances one step per cycle
        max_stroke_um=70000, min_stroke_um=20000, close_step_um=150,
        init_effort=1200, max_effort=5000, fn_stop_threshold=args.fn_stop,
        sy_threshold=big if args.reflex_off else args.sy_th,
        sy_quiet_threshold=args.sy_quiet,
        cop_decrease_th_px=-big if args.reflex_off else args.cop_dec_th,
        fn_protect_limit=big if args.reflex_off else args.fn_protect_limit,
    )
    ctrl = mod.DualTactileReflexController(
        cam_left=0 + 2 * args.seed, cam_right=1 + 2 * args.seed, can_iface="sim", use_piper=True,
        params=params, out_dir=args.out_dir, flip_right=True,
        exposure=166.0, width=640, height=480)
    # the sim cameras use index parity for the mounting flip; keep L/R order
    ctrl.cap_l._r.flip = False
    ctrl.cap_r._r.flip = True
    mod.dump_config(args.out_dir, SimpleNamespace(tag=f"sim_seed{args.seed}", notes="synthetic"),
                    params, ctrl.cam_l_rb, ctrl.cam_r_rb)
    if not ctrl.auto_init(wait_sec=0.0):
        print("[sim] auto_init failed")
        return 2

    phase_rows = []
    # closing (object resting on support)
    ctrl.start_grasping()
    n_close = 0
    while ctrl.state != ctrl.STATE_HOLDING and n_close < 400:
        world.step()
        phase_rows.append((ctrl.frame_id, "closing"))
        ctrl.update()
        n_close += 1
    print(f"[sim] closing frames={n_close} pos={world.cmd_pos_um/1000:.2f}mm N={world.normal_force():.2f}N")

    for name, frames, upd in PROTOCOL:
        ramp = upd.get("load_ramp")
        for k, v in upd.items():
            if k != "load_ramp":
                setattr(world, k, v)
        for i in range(frames):
            if ramp:
                a, b, nr = ramp
                world.load_n = a + (b - a) * min(1.0, (i + 1) / nr)
            world.step()
            phase_rows.append((ctrl.frame_id, name))
            ctrl.update()
    ctrl.cleanup()

    with open(os.path.join(args.out_dir, "phases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "phase"])
        w.writerows(phase_rows)

    # ---- per-phase summary --------------------------------------------
    with open(ctrl.out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    phase_of = dict(phase_rows)
    summary = {"seed": args.seed, "reflex_off": args.reflex_off,
               "closing_frames": n_close, "dropped": world.dropped,
               "slide_mm": round(world.slide_mm, 3), "phases": {}}
    for name in ["closing"] + [p[0] for p in PROTOCOL]:
        rs = [r for r in rows if phase_of.get(int(r["frame_id"])) == name]
        if not rs:
            continue
        acts = [r["action_state"] for r in rs]
        summary["phases"][name] = {
            "frames": len(rs),
            "slip_frames": acts.count("SLIP"),
            "release_frames": acts.count("RELEASE"),
            "protect_frames": acts.count("PROTECT"),
            "slip_on": sum(int(r["slip_on"]) for r in rs),
            "release_on": sum(int(r["release_on"]) for r in rs),
            "protect_on": sum(int(r["protect_on"]) for r in rs),
            "effort_start": int(rs[0]["effort"]), "effort_end": int(rs[-1]["effort"]),
            "effort_max": max(int(r["effort"]) for r in rs),
            "Sy_raw_max_peak": round(max(float(r["Sy_raw_max"]) for r in rs), 3),
            "Sy_raw_max_p95": round(sorted(float(r["Sy_raw_max"]) for r in rs)[int(0.95 * (len(rs) - 1))], 3),
            "Fn_max_ema_peak": round(max(float(r["Fn_max"]) for r in rs), 2),
            "Fn_raw_min_end": round(float(rs[-1]["Fn_raw_min"]), 2),
            "delta_cop_y_min": round(min(float(r["delta_cop_y"]) for r in rs), 2),
            "states": sorted(set(r["state"] for r in rs)),
        }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
