"""ROS1 interface to the LEAP hand driver (leap_hand_controller), Python 3.8 / Noetic.

Reads the driver's joint state (sensor_msgs/JointState, hardware order; /state by default) and
publishes joint setpoints (/cmd_leap by default) at 200 Hz -- each 20 Hz policy target interpolated across the
step or held, as the task was trained (interpolate_decimation), and every setpoint re-clamped to within the command-lead cap of the latest measured angles (interp.py) -- the
setpoint stream the policy was trained with. Arrays here are in HARDWARE order.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np
import rospy
from sensor_msgs.msg import JointState

from interp import SetpointInterpolator

# leap_hand_controller (main), `roslaunch leap_hand leap.launch` (Mode 5, ns "/"): it subscribes the relative
# topic cmd_leap and publishes state. With ns:=/foo they become /foo/cmd_leap and /foo/state. The v1 deployment
# used /leaphand_node/cmd_leap and /leap_hand_state (an older driver); pass those with --cmd-topic/--state-topic.
STATE_TOPIC = "/state"
CMD_TOPIC = "/cmd_leap"
PUBLISH_HZ = 200.0


class LeapHand:
  def __init__(self, policy_hz: float = 20.0, publish_hz: float = PUBLISH_HZ, max_lead_hw=None,
               state_topic: str = STATE_TOPIC, cmd_topic: str = CMD_TOPIC, interpolate: bool = True):
    substeps = int(round(publish_hz / policy_hz))
    if abs(substeps * policy_hz - publish_hz) > 1e-6:
      raise ValueError("publish_hz (%.1f) must be a multiple of policy_hz (%.1f)" % (publish_hz, policy_hz))
    self.state_topic, self.cmd_topic = state_topic, cmd_topic
    self._lock = threading.Lock()
    self._state = None  # type: Optional[JointState]
    self._state_stamp = 0.0
    self._interp = SetpointInterpolator(substeps, max_lead=max_lead_hw, interpolate=interpolate)
    self._enabled = False
    self.last_setpoint = None  # type: Optional[np.ndarray]
    self._pub = rospy.Publisher(cmd_topic, JointState, queue_size=10)
    rospy.Subscriber(state_topic, JointState, self._on_state, queue_size=1)
    self._timer = rospy.Timer(rospy.Duration(1.0 / publish_hz), self._on_timer)

  # ---------------------------------------------------------------- state
  def _on_state(self, msg: JointState) -> None:
    with self._lock:
      self._state = msg
      self._state_stamp = rospy.get_time()

  def has_state(self) -> bool:
    with self._lock:
      return self._state is not None

  def state_age_s(self) -> float:
    with self._lock:
      return float("inf") if self._state is None else rospy.get_time() - self._state_stamp

  def joint_positions(self) -> np.ndarray:
    with self._lock:
      if self._state is None:
        raise RuntimeError("No joint state received yet on %s." % self.state_topic)
      return np.asarray(self._state.position, dtype=np.float32).copy()

  # ---------------------------------------------------------------- commands
  def hold(self, q_hw) -> None:
    """Start publishing: hold at ``q_hw``."""
    with self._lock:
      self._interp.start(q_hw)
      self._enabled = True

  def set_target(self, q_hw) -> None:
    """A new control-step target, spread over the next publish ticks."""
    with self._lock:
      self._interp.set_target(q_hw)
      self._enabled = True

  def stop(self) -> None:
    """Stop publishing; the driver keeps its last setpoint."""
    with self._lock:
      self._enabled = False

  def _on_timer(self, _event) -> None:
    with self._lock:
      if not self._enabled or self._state is None:
        return
      q = np.asarray(self._state.position, dtype=np.float32)
      setpoint = self._interp.next(q)
    if setpoint is None:
      return
    self.last_setpoint = setpoint
    msg = JointState()
    msg.header.stamp = rospy.Time.now()
    msg.name = ["joint_%d" % i for i in range(len(setpoint))]
    msg.position = [float(x) for x in setpoint]
    self._pub.publish(msg)
