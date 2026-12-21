---
venue: IROS
year: 2026
repo: shayfeng__tactile-reflex-open-source
url: https://github.com/shayfeng/tactile-reflex-open-source
commit: a3699b5
paper: "TactileReflex: Noise-Statistics-Driven Vision-Tactile Reflex Control for Force-Sensitive Manipulation"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/sim/tactile_sim.py, docker/sim/run_scenario.py, docker/sim/split_phases.py, docker/sim/check_results.py
base_image: python:3.11-slim
gpu_required: "no"
data: synthetic (rendered tactile images from a simple gripper/cup model; the authors released no recordings)
demo: unmodified tactile_exp_v1 controller in a closed loop with simulated dual tactile cameras and Piper gripper (grasp, static hold, liftoff, pull, press, unload), reflex-off baseline, calibrate_thresholds.py on the logs
run_command: docker build -t osrr/shayfeng__tactile-reflex-open-source:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/shayfeng__tactile-reflex-open-source:demo
result: partial
result_detail: "hardware-only paper (MC-Tac cameras + Piper gripper, no released data); in a synthetic closed loop the unmodified controller passes 8/8 pre-set checks on 2 seeds: 0 false reflex actions in 150 static frames (Sy P95 0.074-0.076), liftoff slip caught on the first cycle (effort 1200->2100 / 1200->1800), protect and release fire, no drop vs drop with reflex off; calibrate_thresholds gives sy_th 0.142; no paper numbers comparable"
fixes: none needed for the upstream code; added a synthetic camera (cv2.VideoCapture stand-in) and a piper_sdk stand-in injected at import time; headless loop calling the controller's update() directly instead of the OpenCV GUI loop
image_size: 345 MB
build_minutes: 0.5
work_minutes: 85
date: "2026-12-21"
---

## Summary

TactileReflex is a reflex layer for a parallel gripper with two vision-based tactile
sensors. The repository holds the controllers (`tactile_exp_v1.py` used in the paper,
`tactile_exp_v2.py` faster variant, two later vendor-SDK backends) and a threshold
calibration script. Every experiment in the paper is on a real AgileX Piper gripper with
two MC-Tac cameras, and the authors released no recordings, so none of the paper's
numbers (Tables III–VI) can be reproduced. What can run without the hardware is the
complete perception and control code. I built a small synthetic world (gripper stroke
and effort, a compliant cup with Coulomb friction, slip and external loads, rendered
640×480 tactile images). The unmodified `DualTactileReflexController` runs in a closed
loop against it, with stand-ins for `cv2.VideoCapture` and `piper_sdk` injected at
import time. Every pre-set check passes on two seeds, and the reflex-off baseline
drops the object. The result is **partial**: the data is synthetic, the world model's
constants are mine, and there is nothing to compare with the paper numerically.

## Repository

- `tactile_exp_v1.py` (1122 lines): `TactileMetricsComputer` (Fn, Sy, CoP, baseline and
  P98 noise calibration, lines 191–400), `ReflexParams` (408), `DualTactileReflexController`
  (437; state machine and three channels in `update()`, lines 637–882), OpenCV GUI main loop.
- `tactile_exp_v2.py`: same control law, threaded capture, ROI crop, ~25 Hz.
- `calibrate_thresholds.py`: sy_quiet / sy_th / cop_dec_th / fn_protect_limit candidates from E1/E2/E3 CSVs.
- `tactile_reflex_dmtac.py`, `tactile_reflex_xsense.py`: later backends; need proprietary DM-Tac and Xense SDKs; not in the paper.
- No data, no tests, no Docker. Dependencies: numpy, opencv-python, optional `piper_sdk`.
  README (Chinese) says the repo has "subsequent improvements … calibrated thresholds may
  differ from the paper".

## Steps

1. **Triage (paper read).** Downloaded arXiv 2605.23568 and extracted the text. All three
   experimental phases (calibration on soft and hard cups, a 4-config ablation with N=5 per
   config, pouring with 9/10 success) are real-robot trials. The repo contains no CSV logs
   and does not link any (`.gitignore` excludes `*.csv`, `*.json`). Not training; nothing
   licensed in the paper path. Decision: run the paper's controller code in a synthetic
   closed loop and document that the paper's numbers cannot be checked.
2. **Code vs paper check.** `update()` matches Algorithm 1: anti-slip/release `if/elif`,
   protect evaluated afterwards with override, CoP reference tracking 0.02 in the background
   and 0.3 during release, raw Sy for slip, EMA Sy for quiet, EMA Fn_max for protect,
   min raw Fn for the grasp stop. One small difference: the code tests
   `Sy_raw > sy_threshold` (`tactile_exp_v1.py:661-662`), whereas paper Eq. (9) and the
   text ("with the ≥ criterion in Eq. (9)") use ≥. The paper's weakest slip is 0.2006, so
   on the paper's data both give the same result.
3. **Pass criterion, written before the full runs** (`docker/sim/check_results.py` docstring):
   reflex ON, each seed: C1 closing ends by the Fn_stop test; C2 0 SLIP/RELEASE/PROTECT
   actions during 150 static frames; C3 liftoff and pull-down slips detected within 3
   cycles, effort rises; C4 no drop; C5 an external press triggers PROTECT; C6 unloading
   triggers RELEASE and lowers effort. C7: the reflex-off baseline drops the object.
   C8: `calibrate_thresholds.py` returns non-null sy_th and cop_dec_th. Paper thresholds
   unchanged: θs 0.20, θq 0.12, θc −10 px, Flim 45, Fstop 1.3 (soft cup, Table II).
4. **Image.** `python:3.11-slim`, `numpy==1.26.4`, `opencv-python-headless==4.10.0.84`, non-root
   user `demo`. Builds in about 15 s. All three scripts' `--help` work (v1 55 lines, v2 49
   lines, calibrate 30 lines).
5. **Simulator tuning (before the criterion runs; the controller and its thresholds were never changed).**
   - First version: a low-contrast object texture gave Farneback a median |v_y| of about 0.01
     for a 2.25 px slide, so slip was invisible and the object dropped. Fix in the renderer:
     a stronger object texture (imprint modulated 0.2–1.0). Measured flow is now 0.21 px/frame
     for 0.6 px and 0.74 for 2.25 px. Farneback underestimates the motion, but the response is monotonic.
   - Camera noise σ = 2.5 gray levels, giving static raw Sy P95 of about 0.075 (paper Exp. 1: 0.08–0.11).
   - Cup wall stiffness 1.5 N/mm: 22 slip cycles at liftoff and effort saturating at 5000.
     With 10 N/mm the 80 µm tightening steps matter. The release did not fire with a weak CoP
     tilt (ΔCy −5 px), so I raised the load-dependent tilt to 0.2/N, which gives ΔCy −13 to −14 px.
     These are model choices to bring the signals into the paper's reported ranges (Sy slip
     peaks 0.2–0.8, soft-cup |ΔCy| 10–29 px). They were not fitted to any recording.
6. **First full run** (10.4 min): every scenario run completed. `check_results.py`
   crashed because it treated `reflex_on_s0.log` as a run directory. I fixed the directory
   filter and re-ran only the checks on the same outputs (RESULT PASS; that re-run was not
   kept in a log). Rebuilt and ran the whole demo again from scratch (second full run, see Result).
7. Resources: every container ran with `--cpus=3`, one at a time. There is no compiled code
   (nothing to pass `-j3` to). No GPU used (`NVIDIA_VISIBLE_DEVICES=void`).

## Result

Second full run, default container command (`docker/run_demo.sh`), 4 min 38 s wall time on 3 CPUs. This is the only complete run of the checks kept in a log:

```
[demo] output dir: /out
[demo] step 1: --help of the paper scripts
[demo]   tactile_exp_v1.py --help OK (55 lines)
[demo]   tactile_exp_v2.py --help OK (49 lines)
[demo]   calibrate_thresholds.py --help OK (30 lines)
[demo] step 2: reflex ON, seed 0
🛑 Grasp stopped at Fn_raw_min=6.433 | pos=49.9mm | effort=1200
[sim] closing frames=135 pos=49.90mm N=1.00N
✅ Enter HOLDING | Fn_base=3.279 | CoP_y=239.5 | pos=49.9mm
[demo] step 2: reflex ON, seed 1
🛑 Grasp stopped at Fn_raw_min=6.076 | pos=49.9mm | effort=1200
[sim] closing frames=135 pos=49.90mm N=1.00N
✅ Enter HOLDING | Fn_base=3.103 | CoP_y=239.6 | pos=49.9mm
[demo] step 3: reflex OFF baseline, seed 0
[sim] closing frames=135 pos=49.90mm N=1.00N
[demo] step 4: threshold calibration on seed-0 logs
[split] E1_static.csv: 150 rows
[split] E2_slip.csv: 240 rows
[split] E3_unload.csv: 100 rows
{
  "sy_quiet": 0.0955363,
  "sy_quiet_raw_p95": 0.0755363,
  "sy_static_raw_p999": 0.083937904,
  "sy_slip_weakest": 0.200028,
  "sy_th": 0.141982952,
  "cop_dec_th": -5.749255,
  "fn_protect_limit": 7.8388492344000005,
  "fn_protect_raw_p999": 6.5323743620000005,
  "fn_stop": 1.3
}
saved: /out/threshold_candidates.json
These are candidates for a new physical validation trial, not final safe limits.
[demo] step 5: checks
[demo] reflex_on_s0 C1 grasp stop: PASS  closing cycles=135 Fn_raw_min=6.43
[demo] reflex_on_s0 C2 static FP=0: PASS  frames=150 slip=0 release=0 protect=0 Sy_raw P95=0.076 peak=0.085
[demo] reflex_on_s0 C3 slip detected: PASS  liftoff latency=0 cycles, Sy peak=0.751, effort 1500->2100; pull latency=0 cycles, Sy peak=0.657, effort max 2400
[demo] reflex_on_s0 C4 no drop: PASS  accumulated slip=1.964 mm (drop at 10 mm)
[demo] reflex_on_s0 C5 protect: PASS  protect_on=1 Fn_max EMA peak=155.95 effort 1300->1200
[demo] reflex_on_s0 C6 release: PASS  release_on=1 min dCoP_y=-14.28 px effort 2100->1200
[demo] reflex_on_s1 C1 grasp stop: PASS  closing cycles=135 Fn_raw_min=6.08
[demo] reflex_on_s1 C2 static FP=0: PASS  frames=150 slip=0 release=0 protect=0 Sy_raw P95=0.074 peak=0.084
[demo] reflex_on_s1 C3 slip detected: PASS  liftoff latency=0 cycles, Sy peak=0.738, effort 1500->1800; pull latency=0 cycles, Sy peak=0.747, effort max 2400
[demo] reflex_on_s1 C4 no drop: PASS  accumulated slip=2.723 mm (drop at 10 mm)
[demo] reflex_on_s1 C5 protect: PASS  protect_on=1 Fn_max EMA peak=155.08 effort 1300->1200
[demo] reflex_on_s1 C6 release: PASS  release_on=1 min dCoP_y=-13.34 px effort 1800->1200
[demo] reflex_off_s0 C7 baseline drops: PASS  dropped=True slip=10.04 mm
[demo] calibration C8: PASS  sy_th=0.142 (static P99.9=0.084, weakest slip=0.2) sy_quiet=0.096 cop_dec_th=-5.749 fn_protect_limit=7.839
[demo] RESULT: PASS
```

Per-phase numbers from the seed-0 log (`summary.json`):

| Phase (seed 0) | reflex actions | effort | signal |
| --- | --- | --- | --- |
| static hold, 150 frames | none | 1200 | raw Sy P95 0.076, peak 0.085 |
| liftoff (load 3 N) | 3 SLIP | 1200 → 1500 → 1800 → 2100 | Sy peak 0.751; slide stops |
| pull down (4.2 N) | 14 SLIP, 36 PROTECT | max 2400 → 1800 | Fn_max EMA peak 55 > 45 |
| press (external 5 N) | 50 PROTECT | → 1200 (floor) | Fn_max EMA 156 |
| unload (3 → 1 N) | 5 RELEASE | 2100 → 1200 | ΔCoP_y min −14.3 px |
| reflex OFF baseline | none | 1200 | object slips 10 mm and drops in the pull_relax phase |

The liftoff response (three anti-slip responses taking effort from 1200 to 2100) matches
the shape of paper Fig. 2 (soft cup: "three successive anti-slip responses that raise
effort from 1 200 to 2 100"). This match comes from my tuned model, not from evidence.

Paper vs this replication (no direct comparison possible):

| Quantity | Paper (source) | Here (synthetic) |
| --- | --- | --- |
| Static Sy noise P95 | 0.08–0.11 soft, 0.08 hard (Table III/IV) | 0.074–0.076 (rendering noise chosen to match) |
| Slip Sy peaks | 0.204–0.77 (Exp. 2) | 0.74–0.75 liftoff, 1.1–1.2 press release |
| Slip TPR / FPR at θs = 0.20 | 100% / 0% (Table III) | 2/2 scripted slip onsets per seed caught on the first cycle; 0 FP in 150 static frames |
| Anti-slip latency | ~170–340 ms | first control cycle (the model has no camera or actuator delay) |
| Release ΔCy | −10 to −29 px soft (Table IV) | −13.3 / −14.3 px |
| Ablation, pouring (Tables V, VI) | 5/5 full config; 9/10 pours | not attempted (needs real deformation and fluid physics) |

`calibrate_thresholds.py` on the seed-0 E1/E2/E3 segments: sy_quiet 0.096, static raw Sy
P99.9 0.084, weakest slip edge 0.200, **sy_th 0.142**, cop_dec_th −5.75 px,
fn_protect_limit 7.84. The weakest slip edge is 0.200 by construction, because the slip
edges come from a run that used θs = 0.20 (the circularity is in the script's design: it
uses `slip_on` edges logged at the old threshold). fn_protect_limit 7.8 is far below the
45 used in the run, because the E1 static hold in my protocol is on the support at the
grasp-stop force. The paper's protocol may hold a heavier, lifted load; I have not confirmed this.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/shayfeng__tactile-reflex-open-source.git
cd shayfeng__tactile-reflex-open-source
docker build -t osrr/shayfeng__tactile-reflex-open-source:demo .
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_OUT=/out -v "$PWD/out:/out" \
  osrr/shayfeng__tactile-reflex-open-source:demo
# 5-10 min on 3 CPUs; last line: [demo] RESULT: PASS|FAIL
# single scenario: python docker/sim/run_scenario.py --repo . --out_dir <dir> [--seed N] [--reflex_off]
```

## Limitations / notes

- **No paper result is reproduced.** The paper needs two MC-Tac cameras and a Piper gripper on
  CAN; the authors released no logs. Everything quantitative here comes from a synthetic world
  whose constants (stiffness, friction, slip gain, imprint brightness, CoP tilt, noise) I chose
  to put the proxies in the paper's reported ranges.
- The controller code is run unmodified: it is imported from `tactile_exp_v1.py`, the hardware
  classes are replaced at import time, and `update()` is called once per simulation step. Not
  exercised: the OpenCV GUI loop and key handling in `main()`, camera auto-detection by USB
  port, real V4L2 exposure locking (the stand-in only stores the set values), `tactile_exp_v2.py`
  beyond `--help`, and the DM-Tac/Xense backends (proprietary SDKs).
- The model has no sensing or actuation latency, so detection on the first cycle says nothing
  about the paper's 170–340 ms.
- Model finding (not a claim about the real system): slow creep just below θs (raw Sy
  0.18–0.19 px/frame after the first two anti-slip steps at liftoff) is not detected until it
  accelerates again. This is the expected trade-off of a single raw threshold.
- Code vs paper: `>` instead of `≥` in the slip test (`tactile_exp_v1.py:661-662`, the same in
  `tactile_exp_v2.py:727-728`). README thresholds sy_th / sy_quiet are marked as needing
  re-calibration after a later change of the Sy statistic to median |v_y|.
- Runs are deterministic per seed (seeded camera noise). Two seeds were run; the demo was run
  twice in full, but only the second run's check output was kept.

## Reviewer note (2026-12-21)

Checked: the second full run's log prints C1–C8 all PASS for seeds 0 and 1 and the reflex-off baseline (e.g. C2 static frames 150, slip=0, Sy_raw P95 0.076/0.074; C7 baseline dropped at 10.04 mm; C8 sy_th=0.142). The first run's log ends in the `check_results.py` crash (`NotADirectoryError … reflex_on_s0.log/summary.json`); the re-run of the checks on run 1's outputs, which the agent reports as identical, was not kept in a log, so only one complete run of the checks is on record. The slip test is `Sy_raw > sy_threshold` at `tactile_exp_v1.py:661-662` (and `tactile_exp_v2.py:727-728`), against `≥` in the paper's Eq. (9), as stated.

The result stays `partial`: all the paper's experiments need a real Piper gripper and two MC-Tac cameras, and no recordings are released, so no paper number was compared. The synthetic world, its constants and its sensor model are the agent's own, tuned to fall in the paper's reported ranges; the passes show the unmodified controller's logic behaves as described, not the paper's results.
