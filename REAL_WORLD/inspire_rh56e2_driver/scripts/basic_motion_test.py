#!/usr/bin/env python3
"""First-motion test for the RH56E2 through the running ROS node (so RViz shows it live).

Moves ONE joint at a time by a small amount from where it currently is, back again, and
checks that (a) the joint moved toward the target, (b) no other joint moved (mapping check),
(c) no faults / no large forces. Then holds and disarms. Ctrl-C at any time -> hold + disarm.

Requires: hand_node running (ros2 launch inspire_rh56e2_ros hand.launch.py ... allow_unverified:=true)
Usage:    python3 basic_motion_test.py --config <driver json> [--finger-step 250 --thumb-step 150]
"""
import argparse
import sys
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool

from inspire_rh56e2_driver import DriverConfig, JointMap, JOINT_NAMES
from inspire_rh56e2_driver import protocol as P

ORDER = ["index_joint", "middle_joint", "ring_joint", "pinky_joint", "thumb_joint2", "thumb_joint1"]


class Tester(Node):
    def __init__(self, jmap, rate_hz):
        super().__init__("rh56e2_basic_motion_test")
        self.jmap = jmap
        self.q = None
        self.effort = None
        self.diag = None
        self.create_subscription(JointState, "/joint_states", self._js, 10)
        self.create_subscription(DiagnosticArray, "/diagnostics", self._dg, 10)
        self.pub = self.create_publisher(JointState, "/rh56e2/joint_command", 10)
        self.arm_cli = self.create_client(SetBool, "/rh56e2/arm")
        self.period = 1.0 / rate_hz

    def _js(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINT_NAMES):
            self.q = [d[j] for j in JOINT_NAMES]
            e = dict(zip(m.name, m.effort)) if m.effort else {}
            self.effort = [e.get(j, 0.0) for j in JOINT_NAMES]

    def _dg(self, m):
        for s in m.status:
            if s.name == "rh56e2":
                self.diag = s

    def spin_for(self, t):
        end = time.monotonic() + t
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def raw(self):
        """current actual angle, HW order raw 0..1000"""
        return self.jmap.rad_to_hw_raw(self.q)

    def arm(self, on):
        if not self.arm_cli.wait_for_service(timeout_sec=5):
            raise RuntimeError("/rh56e2/arm not available — is hand_node running?")
        fut = self.arm_cli.call_async(SetBool.Request(data=on))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5)
        res = fut.result()
        if res is None or not res.success:
            raise RuntimeError(f"arm({on}) failed: {res.message if res else 'timeout'}")
        self.get_logger().info(res.message)

    def armed(self):
        return self.diag is None or any(kv.key == "armed" and kv.value == "True" for kv in self.diag.values)

    def send_raw(self, cmd_hw):
        m = JointState()
        m.name = list(JOINT_NAMES)
        m.position = self.jmap.hw_raw_to_rad(cmd_hw)
        self.pub.publish(m)

    def move(self, cmd_hw, hw_i, target, tol=15, timeout=6.0):
        cmd = list(cmd_hw)
        cmd[hw_i] = target
        end = time.monotonic() + timeout
        peak_force = 0.0
        while time.monotonic() < end:
            self.send_raw(cmd)
            self.spin_for(self.period)
            if not self.armed():
                raise RuntimeError("node disarmed (fault or feedback loss) — stopping")
            peak_force = max(peak_force, max(abs(f) for f in self.effort) / 9.81e-3)
            if abs(self.raw()[hw_i] - target) <= tol:
                break
        return self.raw(), peak_force


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--finger-step", type=int, default=250)
    ap.add_argument("--thumb-step", type=int, default=150)
    ap.add_argument("--rate-hz", type=float, default=15.0)
    ap.add_argument("--joints", default=",".join(ORDER))
    args = ap.parse_args()

    jmap = JointMap(DriverConfig.load(args.config))
    rclpy.init()
    node = Tester(jmap, args.rate_hz)
    results = []
    armed = False
    try:
        t_end = time.monotonic() + 5
        while node.q is None and time.monotonic() < t_end:
            node.spin_for(0.1)
        if node.q is None:
            sys.exit("no /joint_states — is hand_node running?")
        home = node.raw()
        print(f"start pose (HW order {P.HW_DOF}): {home}")
        node.arm(True)
        armed = True
        node.spin_for(0.5)
        cmd = list(home)
        for joint in args.joints.split(","):
            hw_i = jmap.hw_index[JOINT_NAMES.index(joint)]
            step = args.thumb_step if joint.startswith("thumb") else args.finger_step
            start = node.raw()
            target = max(0, start[hw_i] - step)  # lower raw = more closed (manual)
            print(f"\n{joint} ({P.HW_DOF[hw_i]}): {start[hw_i]} -> {target}")
            out, f1 = node.move(cmd, hw_i, target)
            others = max(abs(out[k] - start[k]) for k in range(6) if k != hw_i)
            print(f"   reached {out[hw_i]}   (other joints moved max {others})   peak |force| {f1:.0f} g")
            back, f2 = node.move(cmd, hw_i, start[hw_i])
            print(f"   back to {back[hw_i]} (target {start[hw_i]})")
            moved = start[hw_i] - out[hw_i]
            results.append((joint, P.HW_DOF[hw_i], start[hw_i], target, out[hw_i], back[hw_i], others, max(f1, f2)))
            if moved < 20:
                print("   !! joint barely moved — stopping the sequence (motor power? blocked? wrong mapping?)")
                break
        print("\nSUMMARY  joint          hw_dof          start target reached back  others_moved peak_force_g")
        for r in results:
            ok = "OK " if (r[2] - r[4]) > 0.6 * (r[2] - r[3]) and r[6] < 25 else "CHECK"
            print(f"  {ok:5} {r[0]:<14} {r[1]:<15} {r[2]:>5} {r[3]:>6} {r[4]:>7} {r[5]:>5} {r[6]:>12} {r[7]:>12.0f}")
    except KeyboardInterrupt:
        print("\nCtrl-C")
    except Exception as exc:
        print(f"\nSTOPPED: {exc}")
    finally:
        if armed:
            try:
                node.arm(False)  # node holds current position, then disarms
            except Exception as exc:
                print(f"disarm call failed: {exc} — use the E-stop if the hand is moving")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
