"""Joint order and sign between the LEAP hardware driver and the policy (Python 3.8, numpy only).

The policy (and the MuJoCo model) orders each finger [mcp, rot, pip, dip]; the hardware driver
(leap_hand_controller, its state and cmd_leap topics) uses Dynamixel id order -- "Index (0-3),
Middle (4-7), Ring (8-11), Thumb (12-15) ... MCP Side, MCP Forward, PIP, DIP for each finger"
(LEAP Hand docs) -- i.e. [rot, mcp, pip, dip] per finger; thumb [cmc, axl, mcp, ipl] assumed in both.
The driver reports radians with zero at the LEAP zero pose (it subtracts pi from the raw reading),
the same zero as the MuJoCo model.

    policy[i] = sign[i] * hw[perm[i]]          hw[perm[i]] = sign[i] * policy[i]

Hands:
  right        the stock LEAP right hand (robots/leap_hand/xmls/right_hand.xml): every joint axis
               is -z like the hardware's, so only the finger pairs swap.
  left         the stock LEAP left hand (left_hand.xml) and
  left-custom  the left hand with M2826 (PaXini) fingertips (left_hand_custom.xml, the authors' deployed
               hand): both also negate th_cmc, whose axis is mirrored (+z) in both left models. The
               v1 deployment ran this map on the real left hand.

The hardware order is the v1 deployment's (real_world/deploy.py on the v1 branch). Check it on
your hand with joint_check.py before running a policy: a wrong pair or sign here is the most
likely sim-to-real bug and the policy cannot compensate for it.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

NUM_JOINTS = 16

POLICY_JOINT_NAMES: List[str] = [
  "if_mcp", "if_rot", "if_pip", "if_dip",
  "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
  "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
  "th_cmc", "th_axl", "th_mcp", "th_ipl",
]

# Index into the hardware vector for each policy joint: swap (mcp, rot) of each finger.
_PERM = [1, 0, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11, 12, 13, 14, 15]

HANDS: Dict[str, Dict[str, List[int]]] = {
  "right": {"perm": _PERM, "sign": [1] * NUM_JOINTS},
  "left": {"perm": _PERM, "sign": [1] * 12 + [-1, 1, 1, 1]},
  "left-custom": {"perm": _PERM, "sign": [1] * 12 + [-1, 1, 1, 1]},
}

HW_JOINT_NAMES: List[str] = [""] * NUM_JOINTS
for _i, _j in enumerate(_PERM):
  HW_JOINT_NAMES[_j] = POLICY_JOINT_NAMES[_i]


class JointMap:
  def __init__(self, hand: str = "right"):
    if hand not in HANDS:
      raise ValueError("Unknown hand '%s'; choose from %s." % (hand, sorted(HANDS)))
    self.hand = hand
    self.perm = np.asarray(HANDS[hand]["perm"], dtype=np.int64)
    self.sign = np.asarray(HANDS[hand]["sign"], dtype=np.float32)
    if sorted(self.perm.tolist()) != list(range(NUM_JOINTS)):
      raise ValueError("perm must be a permutation of 0..15")

  def hw_to_policy(self, q_hw) -> np.ndarray:
    q_hw = np.asarray(q_hw, dtype=np.float32).reshape(-1)
    if q_hw.shape[0] != NUM_JOINTS:
      raise ValueError("Expected %d joints, got %d." % (NUM_JOINTS, q_hw.shape[0]))
    return (self.sign * q_hw[self.perm]).astype(np.float32)

  def policy_to_hw(self, q_pol) -> np.ndarray:
    q_pol = np.asarray(q_pol, dtype=np.float32).reshape(-1)
    if q_pol.shape[0] != NUM_JOINTS:
      raise ValueError("Expected %d joints, got %d." % (NUM_JOINTS, q_pol.shape[0]))
    q_hw = np.empty(NUM_JOINTS, dtype=np.float32)
    q_hw[self.perm] = self.sign * q_pol
    return q_hw

  def abs_policy_to_hw(self, x_pol) -> np.ndarray:
    """For per-joint magnitudes (lead caps, tolerances): reorder only, no sign."""
    x_pol = np.asarray(x_pol, dtype=np.float32).reshape(-1)
    x_hw = np.empty(NUM_JOINTS, dtype=np.float32)
    x_hw[self.perm] = x_pol
    return x_hw
