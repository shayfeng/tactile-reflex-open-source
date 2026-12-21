#!/usr/bin/env python3
"""Synthetic dual-sensor world for running the TactileReflex controller headless.

This is NOT part of the paper.  It replaces the hardware the controller talks
to (two MC-Tac/GelSight-like USB cameras and the Piper gripper) with a small,
deterministic model so that the unmodified controller code
(``tactile_exp_v1.DualTactileReflexController``) can run in Docker:

* ``SimWorld``   - gripper stroke/effort, a cup held between two fingers,
                   normal force, Coulomb friction, slip and external loads.
* ``SimCamera``  - a stand-in for ``cv2.VideoCapture`` that renders a 640x480
                   tactile image of the current world state (gel shading,
                   markers, an object imprint whose brightness grows with the
                   normal force, an object texture that moves when the object
                   slips, and a pressure distribution whose centroid moves
                   down with the tangential load), plus camera noise.
* ``SimPiper``   - a stand-in for ``piper_sdk.C_PiperInterface_V2`` that
                   forwards ``GripperCtrl`` commands to the world.

All constants are illustrative; they were chosen so that the sensor proxies
fall in the ranges the paper reports (Sy noise ~0.1 px/frame, slip peaks
0.2-0.8 px/frame, Fn of order 1-50), not fitted to any real sensor.
"""

from __future__ import annotations

import numpy as np
import cv2

H, W = 480, 640


class SimWorld:
    """Cup squeezed by a parallel gripper; units: mm, N, frames."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        # gripper command (Piper units: stroke in um, effort 0..5000)
        self.cmd_pos_um = 70000
        self.cmd_effort = 1000
        # object
        self.width_mm = 50.0          # cup outer width
        self.k_wall = 10.0            # N per mm of squeeze (compliant wall)
        self.effort_to_n = 2.0e-3     # N per effort unit (force cap)
        self.mu = 0.5                 # friction coefficient per finger
        self.load_n = 0.0             # tangential (gravity + pull) load; 0 = supported
        self.n_ext = 0.0              # external normal press on the walls
        self.slide_mm = 0.0           # accumulated slip of the object
        self.slide_rate = 0.0         # mm / frame in the last step
        self.slip_gain = 0.02         # mm / (N * frame) of unbalanced load
        self.drop_mm = 10.0           # slide beyond this = object dropped
        self.dropped = False
        self.px_per_mm = 30.0
        self.frame = 0

    # --- mechanics -------------------------------------------------------
    def normal_force(self) -> float:
        if self.dropped:
            return 0.0
        squeeze = self.width_mm - self.cmd_pos_um / 1000.0
        if squeeze <= 0.0:
            return 0.0
        n = min(self.k_wall * squeeze, self.effort_to_n * self.cmd_effort)
        return n + self.n_ext

    def step(self) -> None:
        self.frame += 1
        n = self.normal_force()
        cap = 2.0 * self.mu * n
        excess = self.load_n - cap
        if not self.dropped and n > 0.0 and excess > 0.0:
            self.slide_rate = self.slip_gain * excess
            self.slide_mm += self.slide_rate
            if self.slide_mm > self.drop_mm:
                self.dropped = True
        elif not self.dropped and self.load_n > 0.0 and n <= 0.0 and self.width_mm > 0:
            # lifted without contact: falls immediately
            self.dropped = True
            self.slide_rate = 0.0
        else:
            self.slide_rate = 0.0

    # --- gripper interface -----------------------------------------------
    def gripper_cmd(self, pos_um: int, effort: int) -> None:
        self.cmd_pos_um = int(pos_um)
        self.cmd_effort = int(effort)


class _SensorRenderer:
    def __init__(self, rng: np.random.Generator, flip: bool):
        self.flip = flip
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xx, self.yy = xx, yy
        # gel background: smooth illumination gradient + dark marker grid
        bg = 70.0 + 25.0 * (xx / W) + 15.0 * (yy / H)
        markers = np.zeros((H, W), np.float32)
        for my in range(20, H, 32):
            for mx in range(20, W, 32):
                cv2.circle(markers, (mx, my), 4, 1.0, -1)
        markers = cv2.GaussianBlur(markers, (0, 0), 1.5)
        self.bg = bg - 30.0 * markers
        # object surface texture, taller than the image so it can slide
        tex = rng.random((H * 3, W)).astype(np.float32)
        tex = cv2.GaussianBlur(tex, (0, 0), 3.0)
        tex = np.clip(0.5 + 0.35 * (tex - tex.mean()) / (tex.std() + 1e-6), 0.0, 1.0)
        self.tex = tex
        self.cx, self.cy0 = W / 2.0, H / 2.0

    def render(self, world: SimWorld, rng: np.random.Generator) -> np.ndarray:
        img = self.bg.copy()
        n = world.normal_force()
        if n > 0.0:
            amp = min(30.0 + 22.0 * n, 170.0)
            sigma = 45.0 + 9.0 * n
            r2 = ((self.xx - self.cx) ** 2 + (self.yy - self.cy0) ** 2) / (2.0 * sigma ** 2)
            env = np.exp(-r2)
            # tangential load tilts the pressure distribution downwards
            supported = min(world.load_n, 2.0 * world.mu * n)
            tilt = np.clip(0.2 * supported, 0.0, 0.9)
            env = env * (1.0 + tilt * (self.yy - self.cy0) / sigma)
            env = np.clip(env, 0.0, None)
            shift_px = world.slide_mm * world.px_per_mm
            off = int(H + shift_px) % H
            frac = (H + shift_px) % 1.0
            # texture attached to the object: moves down (+y) as it slips
            t0 = self.tex[H - off: 2 * H - off] if off else self.tex[H:2 * H]
            t1 = self.tex[H - off - 1: 2 * H - off - 1]
            tex = (1.0 - frac) * t0 + frac * t1
            img = img + amp * env * (0.2 + 0.8 * tex)
        img = img + rng.normal(0.0, 2.5, size=img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if self.flip:
            img = cv2.flip(img, 0)  # right sensor is mounted upside down
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


class SimCamera:
    """Minimal ``cv2.VideoCapture`` replacement bound to a SimWorld."""

    world: SimWorld | None = None

    def __init__(self, index, *_args, **_kwargs):
        if SimCamera.world is None:
            raise RuntimeError("SimCamera.world not set")
        self.index = int(index)
        self._rng = np.random.default_rng(1000 + self.index + 17 * SimCamera.world.frame)
        self._r = _SensorRenderer(np.random.default_rng(self.index + 1), flip=(self.index == 1))
        self._props: dict[int, float] = {}

    def read(self):
        return True, self._r.render(SimCamera.world, self._rng)

    def set(self, prop, value):
        self._props[int(prop)] = float(value)
        return True

    def get(self, prop):
        return self._props.get(int(prop), -1.0)

    def isOpened(self):
        return True

    def release(self):
        return None


class SimPiper:
    """Minimal ``piper_sdk.C_PiperInterface_V2`` replacement."""

    def __init__(self, can_name: str = "can0", *_a, **_k):
        self.can_name = can_name

    def ConnectPort(self):
        return True

    def EnablePiper(self):
        return True

    def MotionCtrl_2(self, *_a, **_k):
        return None

    def GripperCtrl(self, pos_um, effort, _mode, _zero):
        if SimCamera.world is not None:
            SimCamera.world.gripper_cmd(pos_um, effort)
