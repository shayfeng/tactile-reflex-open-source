#!/usr/bin/env bash
# Headless TactileReflex demo (synthetic sensors and gripper).
#  1. --help smoke test of the paper scripts (tactile_exp_v1/v2, calibrate_thresholds)
#  2. closed-loop run of the unmodified tactile_exp_v1 controller, seeds 0 and 1
#  3. reflex-off baseline (all three channels disabled), seed 0
#  4. calibrate_thresholds.py on the static / liftoff / unload segments of seed 0
#  5. check the criteria in docker/sim/check_results.py -> [demo] RESULT: PASS|FAIL
set -euo pipefail
REPO="${TACTILE_REPO:-/opt/tactile-reflex}"
OUT="${DEMO_OUT:-$(mktemp -d)}"
mkdir -p "$OUT"
echo "[demo] output dir: $OUT"

echo "[demo] step 1: --help of the paper scripts"
for s in tactile_exp_v1.py tactile_exp_v2.py calibrate_thresholds.py; do
  python "$REPO/$s" --help > "$OUT/help_${s%.py}.txt"
  echo "[demo]   $s --help OK ($(wc -l < "$OUT/help_${s%.py}.txt") lines)"
done

for seed in 0 1; do
  echo "[demo] step 2: reflex ON, seed $seed"
  python "$REPO/docker/sim/run_scenario.py" --repo "$REPO" --seed "$seed" \
    --out_dir "$OUT/reflex_on_s$seed" > "$OUT/reflex_on_s$seed.log" 2>&1
  grep -aE "^\[sim\]|Grasp stopped|Enter HOLDING" "$OUT/reflex_on_s$seed.log" || true
done

echo "[demo] step 3: reflex OFF baseline, seed 0"
python "$REPO/docker/sim/run_scenario.py" --repo "$REPO" --seed 0 --reflex_off \
  --out_dir "$OUT/reflex_off_s0" > "$OUT/reflex_off_s0.log" 2>&1
grep -aE "^\[sim\]" "$OUT/reflex_off_s0.log" || true

echo "[demo] step 4: threshold calibration on seed-0 logs"
python "$REPO/docker/sim/split_phases.py" "$OUT/reflex_on_s0"
python "$REPO/calibrate_thresholds.py" \
  --static "$OUT/reflex_on_s0/E1_static.csv" \
  --slip "$OUT/reflex_on_s0/E2_slip.csv" \
  --unload "$OUT/reflex_on_s0/E3_unload.csv" \
  --fn_stop 1.3 --out "$OUT/threshold_candidates.json"

echo "[demo] step 5: checks"
python "$REPO/docker/sim/check_results.py" "$OUT"
