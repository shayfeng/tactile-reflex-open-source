# TactileReflex (IROS 2026) - headless replication image.
#
# The paper's controller needs two MC-Tac/GelSight-like USB cameras and an
# AgileX Piper gripper on CAN.  This image runs the unmodified controller
# (tactile_exp_v1.py) against a synthetic dual-sensor world
# (docker/sim/tactile_sim.py) and then runs the threshold calibration script
# (calibrate_thresholds.py) on the logs it produced.
#
# Build:  docker build -t osrr/shayfeng__tactile-reflex-open-source:demo .
# Run:    docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#             osrr/shayfeng__tactile-reflex-open-source:demo
# Output: per-phase reflex events, a reflex-off baseline, calibration
#         candidates and a final "[demo] RESULT: PASS|FAIL" line.
#         Set DEMO_OUT=/some/dir (e.g. a mounted volume) to keep the CSV logs.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg

RUN pip install numpy==1.26.4 opencv-python-headless==4.10.0.84

WORKDIR /opt/tactile-reflex
COPY *.py README.md ./
COPY docker/ ./docker/

RUN useradd -m -u 1000 demo
USER demo
ENV TACTILE_REPO=/opt/tactile-reflex
CMD ["bash", "/opt/tactile-reflex/docker/run_demo.sh"]
