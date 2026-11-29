"""ROS 2 node for the Inspire RH56E2 over RS485.

Topics
  pub  /joint_states                 sensor_msgs/JointState  package names (thumb_joint1 ... pinky_joint), rad;
                                                             effort = fingertip force in N
  pub  /rh56e2/urdf_joint_states     sensor_msgs/JointState  same, renamed to the INSPIRE URDF actuated joints (RViz)
  pub  /rh56e2/armed                std_msgs/Bool           armed state, every tick
  pub  /diagnostics                  diagnostic_msgs/DiagnosticArray  armed, errors, temperatures, link stats
  sub  /rh56e2/joint_command         sensor_msgs/JointState  target positions (rad) by joint name

Services
  /rh56e2/arm           std_srvs/SetBool   true = arm (manual step), false = disarm (holds position)
  /rh56e2/hold          std_srvs/Trigger   stop motion at current position
  /rh56e2/open          std_srvs/Trigger   move to the open pose (rate-limited)
  /rh56e2/clear_errors  std_srvs/Trigger   clear latched actuator errors

Safety: starts disarmed; commands are ignored unless armed; each command is clipped and
rate-limited by SafeHand; commands older than cmd_timeout_s are not re-sent (the hand stays at
its last target); an actuator fault or feedback timeout disarms. Arming requires
hardware_verified calibration + driver config unless allow_unverified:=true (commissioning only).
"""
from __future__ import annotations

import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool, Trigger

from inspire_rh56e2_driver import RH56E2, DriverConfig, HandFault, JointMap, JOINT_NAMES, SafeHand
from inspire_rh56e2_driver import protocol as P

URDF_NAMES = ("thumb_proximal_yaw_joint", "thumb_proximal_pitch_joint", "index_proximal_joint",
              "middle_proximal_joint", "ring_proximal_joint", "pinky_proximal_joint")


class HandNode(Node):
    def __init__(self):
        super().__init__("rh56e2")
        self.declare_parameter("config", "")
        self.declare_parameter("port", "")
        self.declare_parameter("hand_id", 0)
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("cmd_timeout_s", 0.2)
        self.declare_parameter("allow_unverified", False)
        self.declare_parameter("fake", False)

        cfg_path = self.get_parameter("config").value
        if not cfg_path:
            raise SystemExit("parameter 'config' (path to rh56e2_driver.json) is required")
        self.cfg = DriverConfig.load(cfg_path)
        if self.get_parameter("port").value:
            self.cfg.port = self.get_parameter("port").value
        if self.get_parameter("hand_id").value:
            self.cfg.hand_id = int(self.get_parameter("hand_id").value)
        self.fake = None
        if self.get_parameter("fake").value:
            from inspire_rh56e2_driver.fake_hand import FakeHand
            self.fake = FakeHand(self.cfg.hand_id).start()
            self.cfg.port = self.fake.port
            self.get_logger().warn("using SIMULATED hand")

        self.jmap = JointMap(self.cfg)
        self.hand = RH56E2(self.cfg.port, self.cfg.baud, self.cfg.hand_id, self.cfg.timeout_s)
        self.safe = SafeHand(self.hand, self.cfg, self.jmap, log=lambda m: self.get_logger().info(m))
        self.cmd_timeout = float(self.get_parameter("cmd_timeout_s").value)
        self.allow_unverified = bool(self.get_parameter("allow_unverified").value)

        self._cmd = None          # (q_rad list, monotonic stamp)
        self._goal = None         # persistent goal (open service), q_rad list
        self._state = None
        self._fail_since = None

        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_urdf = self.create_publisher(JointState, "/rh56e2/urdf_joint_states", 10)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.pub_armed = self.create_publisher(Bool, "/rh56e2/armed", 10)
        self.create_subscription(JointState, "/rh56e2/joint_command", self._on_cmd, 10)
        self.create_service(SetBool, "/rh56e2/arm", self._srv_arm)
        self.create_service(Trigger, "/rh56e2/hold", self._srv_hold)
        self.create_service(Trigger, "/rh56e2/open", self._srv_open)
        self.create_service(Trigger, "/rh56e2/clear_errors", self._srv_clear)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self._tick)
        self.create_timer(1.0, self._publish_diag)
        self.get_logger().info(f"RH56E2 on {self.cfg.port} id={self.cfg.hand_id} — DISARMED "
                               f"(calibration verified={self.jmap.calibration_verified}, "
                               f"driver verified={self.cfg.hardware_verified})")

    # ------------------------------------------------------------------ callbacks
    def _on_cmd(self, msg: JointState):
        if not msg.name or len(msg.name) != len(msg.position):
            self.get_logger().warn("joint_command needs matching name[] and position[]", throttle_duration_sec=2.0)
            return
        by_name = dict(zip(msg.name, msg.position))
        missing = [j for j in JOINT_NAMES if j not in by_name]
        if missing:
            self.get_logger().warn(f"joint_command missing {missing}", throttle_duration_sec=2.0)
            return
        self._cmd = ([float(by_name[j]) for j in JOINT_NAMES], time.monotonic())
        self._goal = None

    def _tick(self):
        self.pub_armed.publish(Bool(data=self.safe.armed))
        try:
            st = self.safe.read_state()
            self._state = st
            self._fail_since = None
        except HandFault as exc:
            self.get_logger().error(f"FAULT -> disarmed: {exc}")
            self._cmd = self._goal = None
            return
        except P.ProtocolError as exc:
            now = time.monotonic()
            self._fail_since = self._fail_since or now
            if now - self._fail_since > self.cfg.feedback_timeout_s and self.safe.armed:
                self.get_logger().error(f"feedback lost for >{self.cfg.feedback_timeout_s}s -> disarm: {exc}")
                self.safe.disarm("feedback timeout")
                self._cmd = self._goal = None
            self.get_logger().warn(f"read failed: {exc}", throttle_duration_sec=1.0)
            return

        q = self.jmap.hw_raw_to_rad(st.angle)
        effort = [st.force[i] * 9.81e-3 for i in self.jmap.hw_index]
        stamp = self.get_clock().now().to_msg()
        for pub, names in ((self.pub_js, JOINT_NAMES), (self.pub_urdf, URDF_NAMES)):
            m = JointState()
            m.header.stamp = stamp
            m.name = list(names)
            m.position = q
            m.effort = effort
            pub.publish(m)

        if not self.safe.armed:
            return
        try:
            if self._goal is not None:
                self.safe.command_joints_rad(self._goal)
            elif self._cmd is not None and time.monotonic() - self._cmd[1] <= self.cmd_timeout:
                self.safe.command_joints_rad(self._cmd[0])
        except P.ProtocolError as exc:
            self.get_logger().warn(f"command write failed: {exc}", throttle_duration_sec=1.0)

    def _publish_diag(self):
        st = self._state
        d = DiagnosticStatus(name="rh56e2", hardware_id=f"{self.cfg.port}#{self.cfg.hand_id}")
        if st is None:
            d.level, d.message = DiagnosticStatus.ERROR, "no feedback"
        elif st.has_fault:
            d.level, d.message = DiagnosticStatus.ERROR, f"faults {st.faults}"
        else:
            d.level, d.message = DiagnosticStatus.OK, "armed" if self.safe.armed else "disarmed"
        d.values = [KeyValue(key="armed", value=str(self.safe.armed)),
                    KeyValue(key="link", value=str(self.hand.stats))]
        if st:
            d.values += [KeyValue(key=f"temp_{n}", value=str(t)) for n, t in zip(P.HW_DOF, st.temperature)]
            d.values += [KeyValue(key=f"error_{n}", value=str(e)) for n, e in zip(P.HW_DOF, st.error)]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [d]
        self.pub_diag.publish(arr)

    # ------------------------------------------------------------------ services
    def _srv_arm(self, req, res):
        try:
            if req.data and self.safe.armed:
                res.success, res.message = True, "already armed (ignored)"
                return res
            if req.data:
                verified = self.jmap.calibration_verified and self.cfg.hardware_verified
                if not verified and not self.allow_unverified:
                    res.success, res.message = False, ("refused: calibration/driver config not hardware_verified "
                                                       "(set allow_unverified:=true only for commissioning)")
                    return res
                self._cmd = self._goal = None
                self.safe.arm(confirm=True)
                res.success, res.message = True, "armed (holding current position)"
            else:
                self._cmd = self._goal = None
                self.safe.disarm("service request")
                res.success, res.message = True, "disarmed"
        except Exception as exc:
            res.success, res.message = False, f"{type(exc).__name__}: {exc}"
        self.get_logger().info(f"/rh56e2/arm({req.data}): {res.message}")
        return res

    def _srv_hold(self, req, res):
        self._cmd = self._goal = None
        try:
            self.safe.hold()
            res.success, res.message = True, "holding"
        except Exception as exc:
            res.success, res.message = False, str(exc)
        return res

    def _srv_open(self, req, res):
        if not self.safe.armed:
            res.success, res.message = False, "not armed"
            return res
        self._cmd = None
        self._goal = list(self.jmap.lower)
        res.success, res.message = True, "opening (rate-limited)"
        return res

    def _srv_clear(self, req, res):
        try:
            self.safe.clear_errors()
            res.success, res.message = True, "CLEAR_ERROR written"
        except Exception as exc:
            res.success, res.message = False, str(exc)
        return res

    def shutdown(self):
        try:
            self.safe.disarm("node shutdown")
        finally:
            self.hand.close()
            if self.fake:
                self.fake.stop()


def main():
    rclpy.init()
    node = HandNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
