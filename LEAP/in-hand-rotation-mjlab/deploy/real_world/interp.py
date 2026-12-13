"""Servo setpoint interpolation between policy steps (Python 3.8, numpy only).

The training env (JointPositionDeltaAction with max_command_lead) sends, at each of the control
step's ``substeps`` physics substeps,

    setpoint_k = q_k + clip(s_k - q_k, -lead, +lead)
    s_k = lerp(prev_target, target, (k + 1) / substeps)   if interpolate_decimation (e.g. the *-Rotate tasks)
    s_k = target                                          otherwise (the *-Gear tasks: one target per step)

with q_k the joint angle at that substep. ``SetpointInterpolator`` produces the same sequence for
the 200 Hz publisher on the robot, with q_k the latest /leap_hand_state reading. The lead re-clamp
is what keeps the commanded force within what the policy was trained with when an object blocks
a finger; the driver may clamp too, which is then harmless.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class SetpointInterpolator:
  def __init__(self, substeps: int, max_lead=None, interpolate: bool = True):
    if substeps < 1:
      raise ValueError("substeps must be >= 1")
    self.substeps = int(substeps)
    self.interpolate = bool(interpolate)
    self.max_lead = None if max_lead is None else np.asarray(max_lead, dtype=np.float32)
    self._prev = None  # type: Optional[np.ndarray]
    self._target = None  # type: Optional[np.ndarray]
    self._k = 0

  @property
  def target(self) -> Optional[np.ndarray]:
    return None if self._target is None else self._target.copy()

  def start(self, q) -> None:
    """Hold at ``q`` (no motion) until the first ``set_target``."""
    q = np.asarray(q, dtype=np.float32).copy()
    self._prev, self._target, self._k = q, q.copy(), self.substeps

  def set_target(self, target) -> None:
    """A new control-step target: interpolate from the previous target to it."""
    target = np.asarray(target, dtype=np.float32).copy()
    self._prev = target.copy() if self._target is None else self._target
    self._target = target
    self._k = 0

  def next(self, q_measured=None) -> Optional[np.ndarray]:
    """The setpoint to publish now (None before ``start``/``set_target``). After the last substep it
    keeps returning the target, still re-clamped around the live q, so a late policy step holds
    the same force bound instead of releasing it."""
    if self._target is None:
      return None
    alpha = min(1.0, (self._k + 1) / float(self.substeps)) if self.interpolate else 1.0
    setpoint = (1.0 - alpha) * self._prev + alpha * self._target
    if self.max_lead is not None and q_measured is not None:
      q = np.asarray(q_measured, dtype=np.float32)
      setpoint = q + np.clip(setpoint - q, -self.max_lead, self.max_lead)
    self._k = min(self._k + 1, self.substeps)
    return setpoint.astype(np.float32)
