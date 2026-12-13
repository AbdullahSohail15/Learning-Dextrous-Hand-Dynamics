"""Live Tac3D-DL1 resultant forces for the tactile policy: the four sensors' UDP streams -> (4, 3) [N] in the order
and frames the policy was trained with (index, middle, ring, thumb; each sensor's own frame: x along the finger
towards the tip, y sideways, z out of the gel, pressing reads Fz < 0; the simulator's ``tactile.py`` uses the same
frame and sign, checked on the press recordings of 2026-11-25).

Tac3D-Core (on Windows, ``deploy/tactile/start_tac3d_windows.sh start``) streams each sensor at ~30 Hz to this
machine's UDP port 9988. Which sensor is which finger comes from ``data/tac3d/configs/*/sensor.yaml`` (the Tac3D SN
and its camera serial) and ``deploy/tactile/sensors.json`` (camera serial -> finger).

  reader = Tac3dReader(); reader.wait_for_sensors(); reader.zero()   # fingertips untouched while zeroing
  forces, ages = reader.read()                                       # (4, 3) N, (4,) s since each sensor's last frame
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tac3d_monitor import PyTac3D, _finger_by_sn  # noqa: E402  (vendor SDK from data/tac3d)

#: the policy's sensor order (tactile.TAC_FINGERS = if, mf, rf, th)
FINGERS = ("index", "middle", "ring", "thumb")


class Tac3dReader:
  def __init__(self, port: int = 9988):
    self.finger_of = _finger_by_sn()  # SN -> finger name
    unknown = [f for f in FINGERS if f not in self.finger_of.values()]
    if unknown:
      raise RuntimeError(f"no Tac3D config for {unknown}: data/tac3d/configs/<SN>/sensor.yaml + deploy/tactile/sensors.json")
    self.sn_of = {f: sn for sn, f in self.finger_of.items()}
    self._lock = threading.Lock()
    self._F = np.zeros((4, 3), dtype=np.float64)
    self._t = np.full(4, -np.inf)
    self._count = np.zeros(4, dtype=np.int64)
    self._sensor = PyTac3D.Sensor(recvCallback=self._on_frame, port=port, maxQSize=5)
    self.port = port

  def _on_frame(self, frame, _param) -> None:
    finger = self.finger_of.get(frame.get("SN"))
    F = frame.get("3D_ResultantForce")
    if finger not in FINGERS or F is None:
      return
    k = FINGERS.index(finger)
    F = np.asarray(F, dtype=np.float64).reshape(3)
    with self._lock:
      self._F[k] = F
      self._t[k] = time.monotonic()
      self._count[k] += 1

  # ------------------------------------------------------------------ API
  def read(self) -> tuple[np.ndarray, np.ndarray]:
    """Latest resultant force per sensor (4, 3) [N] and the age of each sensor's last frame (4,) [s]."""
    with self._lock:
      return self._F.astype(np.float32).copy(), time.monotonic() - self._t

  def frame_counts(self) -> np.ndarray:
    with self._lock:
      return self._count.copy()

  def rates(self, window_s: float = 1.0) -> np.ndarray:
    """Frames per second per sensor, measured over ``window_s``."""
    c0 = self.frame_counts()
    time.sleep(window_s)
    return (self.frame_counts() - c0) / window_s

  def wait_for_sensors(self, timeout_s: float = 30.0) -> None:
    t0 = time.monotonic()
    while True:
      _, age = self.read()
      missing = [FINGERS[k] for k in range(4) if not np.isfinite(age[k]) or age[k] > 1.0]
      if not missing:
        return
      if time.monotonic() - t0 > timeout_s:
        raise RuntimeError(
          f"no Tac3D frames from {missing} on UDP {self.port} within {timeout_s:.0f} s. Is Tac3D-Core running "
          "(bash deploy/tactile/start_tac3d_windows.sh start; logs in %USERPROFILE%\\Tac3D\\logs)? Only two sensors "
          "stream per USB bus: cables A and B must be in two different laptop ports, not the dock.")
      time.sleep(0.1)

  def zero(self, settle_s: float = 1.5, tol_n: float = 0.05) -> None:
    """Zero every sensor (Tac3D-Core's calibrate). The fingertips must be untouched."""
    for f in FINGERS:
      self._sensor.calibrate(self.sn_of[f])
    time.sleep(settle_s)
    F, _ = self.read()
    bad = [f"{FINGERS[k]} {np.linalg.norm(F[k]):.2f} N" for k in range(4) if np.linalg.norm(F[k]) > tol_n]
    if bad:
      raise RuntimeError(f"sensors not at zero after zeroing: {bad}. Is something touching them?")

  def describe(self) -> str:
    return ", ".join(f"{f}={self.sn_of[f]}" for f in FINGERS)
