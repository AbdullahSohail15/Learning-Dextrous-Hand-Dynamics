#!/usr/bin/env python3
"""Run a policy served by deploy/policy_server.py on the LEAP hand (ROS1 Noetic, Python 3.8).

  python3 deploy/real_world/deploy.py --server tcp://<server-ip>:5555

1. waits for the driver's joint state, connects to the server and checks its joint order and limits;
2. moves the hand to the policy's start pose over --init-duration-s;
3. waits for Enter (place the cube), then runs the policy at the server's control rate (20 Hz),
   publishing interpolated, lead-clamped setpoints at 200 Hz.
Ctrl+C stops publishing; the driver holds the last setpoint.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import rospy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joint_map import POLICY_JOINT_NAMES, JointMap  # noqa: E402
from leap_hand import CMD_TOPIC, STATE_TOPIC, LeapHand  # noqa: E402
from policy_client import PolicyClient  # noqa: E402


def _parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--server", required=True, help="policy server endpoint, e.g. tcp://192.168.1.10:5555")
  p.add_argument("--hand", default=None,
                 help="joint map (joint_map.py): right | left | left-custom (default: from the server's task id)")
  p.add_argument("--state-topic", default=STATE_TOPIC, help="driver joint-state topic (check with `rostopic list`)")
  p.add_argument("--cmd-topic", default=CMD_TOPIC, help="driver joint-command topic")
  p.add_argument("--init-duration-s", type=float, default=3.0, help="time to move to the start pose")
  p.add_argument("--no-wait", action="store_true", help="start the policy without waiting for Enter")
  p.add_argument("--max-steps", type=int, default=0, help="stop after N policy steps (0: until Ctrl+C)")
  p.add_argument("--no-lead-clamp", action="store_true",
                 help="do not re-clamp the 200 Hz setpoints around the measured angles (if the driver does it)")
  p.add_argument("--limit-margin", type=float, default=0.15,
                 help="abort if a measured joint is this far [rad] outside the policy's soft limits "
                      "(a calibration or joint-map error)")
  p.add_argument("--timeout-ms", type=int, default=500, help="policy server reply timeout per step")
  p.add_argument("--state-timeout-s", type=float, default=10.0)
  return p.parse_args(rospy.myargv(argv)[1:] if argv is None else argv)


def _check_pose(name: str, q_pol: np.ndarray, limits: np.ndarray, margin: float) -> None:
  lo, hi = limits[:, 0] - margin, limits[:, 1] + margin
  bad = [i for i in range(len(q_pol)) if not lo[i] <= q_pol[i] <= hi[i]]
  if bad:
    rows = ", ".join("%s=%.2f (soft limits %.2f..%.2f)" % (POLICY_JOINT_NAMES[i], q_pol[i], limits[i, 0], limits[i, 1])
                     for i in bad)
    raise RuntimeError("%s: joints outside the policy's range: %s. Check the joint map / calibration "
                       "(joint_check.py) before running the policy." % (name, rows))


def main(argv=None) -> None:
  args = _parse_args(argv)
  rospy.init_node("leap_policy_deploy", anonymous=True)

  client = PolicyClient(args.server, timeout_ms=args.timeout_ms)
  rospy.loginfo("Connecting to policy server %s ...", args.server)
  client.ping(timeout_ms=10000)
  md = client.init()
  task = str(md.get("task_id", ""))
  task_side = "left" if "-Left-" in task else "right"
  hand = args.hand or ("left-custom" if "-Left-Custom-" in task else task_side)
  if hand.split("-")[0] != task_side:
    raise RuntimeError("--hand %s does not match the server's task %s (a %s-hand policy)." % (hand, task, task_side))
  jm = JointMap(hand)
  names = [str(n).split("/")[-1] for n in md["joint_names"]]
  if names != POLICY_JOINT_NAMES:
    raise RuntimeError("Server joint order %s differs from joint_map.POLICY_JOINT_NAMES." % names)
  policy_hz = 1.0 / float(md["step_dt"])
  limits = np.asarray(md["soft_joint_pos_limits"], dtype=np.float32).reshape(-1, 2)
  default_pol = np.asarray(md["default_joint_pos"], dtype=np.float32).reshape(-1)
  lead = md.get("max_command_lead")
  lead_hw = None if (lead is None or args.no_lead_clamp) else jm.abs_policy_to_hw(lead)
  interpolate = bool(md.get("interpolate_decimation", True))
  rospy.loginfo("Task %s (%s joint map): %.0f Hz policy, setpoints %s, lead clamp %s", task, hand, policy_hz,
                "interpolated" if interpolate else "held per step",
                "off" if lead_hw is None else "%.3f rad" % float(np.max(lead_hw)))

  hand = LeapHand(policy_hz=policy_hz, max_lead_hw=lead_hw, state_topic=args.state_topic, cmd_topic=args.cmd_topic,
                  interpolate=interpolate)
  t0 = time.monotonic()
  while not hand.has_state():
    if rospy.is_shutdown():
      return
    if time.monotonic() - t0 > args.state_timeout_s:
      raise RuntimeError("No joint state on %s within %.0f s. Is leap_hand_controller running, and is that its "
                         "topic (`rostopic list`; --state-topic)?" % (args.state_topic, args.state_timeout_s))
    rospy.sleep(0.02)
  q0_hw = hand.joint_positions()
  if q0_hw.shape[0] != 16:
    raise RuntimeError("Expected 16 joints on %s, got %d." % (args.state_topic, q0_hw.shape[0]))
  _check_pose("Initial pose", jm.hw_to_policy(q0_hw), limits, args.limit_margin + 1.0)  # loose: any sane pose

  # ---- move to the start pose (linear in joint space, at the policy rate) ----
  default_hw = jm.policy_to_hw(default_pol)
  rospy.loginfo("Moving to the start pose over %.1f s ...", args.init_duration_s)
  hand.hold(q0_hw)
  rate = rospy.Rate(policy_hz)
  n = max(1, int(args.init_duration_s * policy_hz))
  for i in range(n):
    if rospy.is_shutdown():
      return
    a = (i + 1) / float(n)
    hand.set_target((1.0 - a) * q0_hw + a * default_hw)
    rate.sleep()
  rospy.sleep(0.5)
  q_start_hw = hand.joint_positions()
  err = np.abs(jm.hw_to_policy(q_start_hw) - default_pol)
  rospy.loginfo("Start pose reached (max joint error %.3f rad at %s).", float(err.max()), POLICY_JOINT_NAMES[int(err.argmax())])
  _check_pose("Start pose", jm.hw_to_policy(q_start_hw), limits, args.limit_margin)

  if not args.no_wait:
    try:
      if md.get("needs_touch"):
        rospy.loginfo("Tactile policy: the server reads the Tac3D fingertips. Place the 6 cm cube flat on the palm, "
                      "centred in line with the middle finger, its front face against the finger knuckles "
                      "(outputs/policy_eval/tac3d_cube_placement.png), without touching the fingertip pads.")
      input("Place the cube in the hand, then press Enter to start the policy (Ctrl+C to quit) ...")
    except EOFError:
      pass

  # ---- policy loop ----
  q_hw = hand.joint_positions()
  hand.set_target(jm.policy_to_hw(client.reset(jm.hw_to_policy(q_hw))))
  rospy.loginfo("Policy running at %.0f Hz. Ctrl+C to stop.", policy_hz)
  step, t_log, late, ms_sum = 0, time.monotonic(), 0, 0.0
  period = 1.0 / policy_hz
  try:
    rate = rospy.Rate(policy_hz)
    while not rospy.is_shutdown():
      t_a = time.perf_counter()
      if hand.state_age_s() > 5 * period:
        raise RuntimeError("Joint state is %.0f ms old; stopping." % (1e3 * hand.state_age_s()))
      q_pol = jm.hw_to_policy(hand.joint_positions())
      target_pol = client.step(q_pol)
      hand.set_target(jm.policy_to_hw(target_pol))
      ms = (time.perf_counter() - t_a) * 1e3
      ms_sum += ms
      late += int(ms > 0.5e3 * period)
      step += 1
      if time.monotonic() - t_log > 5.0:
        rospy.loginfo("step %d: round trip %.1f ms (mean %.1f), %d steps over half the period", step, ms, ms_sum / step, late)
        t_log = time.monotonic()
      if args.max_steps and step >= args.max_steps:
        break
      rate.sleep()
  except KeyboardInterrupt:
    pass
  finally:
    hand.stop()
    client.close()
    rospy.loginfo("Stopped after %d policy steps; the hand holds its last setpoint.", step)


if __name__ == "__main__":
  main()
