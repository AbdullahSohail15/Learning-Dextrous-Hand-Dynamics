#!/usr/bin/env python3
"""Verify the hardware joint map (joint_map.py) one joint at a time, with the hand EMPTY.

  python3 deploy/real_world/joint_check.py [--hand right] [--amp 0.2]

For each policy joint in turn it adds +amp rad (the policy's positive direction: flexion for
mcp/pip/dip) to that joint only, holds, reads the driver's joint state, and returns. In policy order the
measured motion must be on that joint and positive. Watch the hand too: the printed joint should
be the one that moves. No policy server needed.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import rospy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joint_map import HW_JOINT_NAMES, POLICY_JOINT_NAMES, JointMap  # noqa: E402
from leap_hand import CMD_TOPIC, STATE_TOPIC, LeapHand  # noqa: E402


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--hand", required=True, choices=["right", "left", "left-custom"])
  p.add_argument("--state-topic", default=STATE_TOPIC)
  p.add_argument("--cmd-topic", default=CMD_TOPIC)
  p.add_argument("--amp", type=float, default=0.2, help="rad")
  p.add_argument("--hold-s", type=float, default=1.0)
  p.add_argument("--joints", nargs="*", default=None, help="policy joint names to test (default: all)")
  args = p.parse_args(rospy.myargv()[1:])

  rospy.init_node("leap_joint_check", anonymous=True)
  jm = JointMap(args.hand)
  hand = LeapHand(policy_hz=20.0, max_lead_hw=None, state_topic=args.state_topic, cmd_topic=args.cmd_topic)
  while not hand.has_state() and not rospy.is_shutdown():
    rospy.sleep(0.05)
  q0_hw = hand.joint_positions()
  q0 = jm.hw_to_policy(q0_hw)
  hand.hold(q0_hw)
  print("hardware order assumed: %s" % HW_JOINT_NAMES)
  print("start pose (policy order): %s\n" % [round(float(x), 2) for x in q0])

  failures = []
  for i, name in enumerate(POLICY_JOINT_NAMES):
    if args.joints and name not in args.joints or rospy.is_shutdown():
      continue
    goal = q0.copy()
    goal[i] += args.amp
    hand.set_target(jm.policy_to_hw(goal))
    rospy.sleep(args.hold_s)
    dq = jm.hw_to_policy(hand.joint_positions()) - q0
    hand.set_target(jm.policy_to_hw(q0))
    rospy.sleep(args.hold_s)
    j = int(np.argmax(np.abs(dq)))
    ok = j == i and dq[i] > 0.3 * args.amp
    if not ok:
      failures.append(name)
    print("%-7s %s  moved %+.3f rad; largest motion on %s (%+.3f)" % (
      name, "OK   " if ok else "CHECK", dq[i], POLICY_JOINT_NAMES[j], dq[j]))

  hand.stop()
  print("\n%s" % ("All joints map correctly." if not failures else
                  "CHECK %s: wrong joint moved, wrong sign, or the joint did not move (blocked / not powered). "
                  "Fix joint_map.py before running a policy." % failures))


if __name__ == "__main__":
  main()
