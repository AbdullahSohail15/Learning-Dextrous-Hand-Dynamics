"""ROS 2 node: tactile-triggered grasp mode for the RH56E2 (owns the serial port; replaces hand_node).

  pub /joint_states, /rh56e2/urdf_joint_states   as hand_node (RViz)
  pub /rh56e2/armed            std_msgs/Bool
  pub /rh56e2/grasp/status     std_msgs/String (JSON: state, palm/finger contact, locks, angles, forces)
  srv /rh56e2/arm              std_srvs/SetBool   true = arm -> opens to ready pose, tares tactile, waits for palm
  srv /rh56e2/grasp/release    std_srvs/Trigger   open; re-arms after the palm is clear
  srv /rh56e2/grasp/tare       std_srvs/Trigger   re-zero tactile (only in READY, nothing touching)
"""
from __future__ import annotations

import json

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger

from inspire_rh56e2_driver import RH56E2, HandFault, JOINT_NAMES
from inspire_rh56e2_driver import protocol as P
from inspire_rh56e2_driver.grasp import GraspConfig, TactileGrasp

from .hand_node import URDF_NAMES


class GraspNode(Node):
    def __init__(self):
        super().__init__("rh56e2_grasp")
        self.declare_parameter("grasp_config", "")
        self.declare_parameter("port", "")
        self.declare_parameter("allow_unverified", False)
        self.declare_parameter("fake", False)
        gpath = self.get_parameter("grasp_config").value
        if not gpath:
            raise SystemExit("parameter 'grasp_config' is required")
        gcfg = GraspConfig.load(gpath)
        self.fake = None
        port = self.get_parameter("port").value
        if self.get_parameter("fake").value:
            from inspire_rh56e2_driver.fake_hand import FakeHand
            self.fake = FakeHand(1).start()
            port = self.fake.port
            self.get_logger().warn("using SIMULATED hand (set an object with the /rh56e2/sim/object topic)")
            self.create_subscription(String, "/rh56e2/sim/object", self._sim_object, 10)
        from inspire_rh56e2_driver import DriverConfig
        dcfg = DriverConfig.load(gcfg.resolve(gcfg.driver_config))
        self.hand = RH56E2(port or dcfg.port, dcfg.baud, dcfg.hand_id, dcfg.timeout_s)
        self.grasp = TactileGrasp(self.hand, gcfg, log=lambda m: self.get_logger().info(m))
        self.jmap = self.grasp.safe.jmap
        self.verified = self.jmap.calibration_verified and dcfg.hardware_verified
        self.allow_unverified = bool(self.get_parameter("allow_unverified").value)

        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_urdf = self.create_publisher(JointState, "/rh56e2/urdf_joint_states", 10)
        self.pub_armed = self.create_publisher(Bool, "/rh56e2/armed", 10)
        self.pub_status = self.create_publisher(String, "/rh56e2/grasp/status", 10)
        self.create_service(SetBool, "/rh56e2/arm", self._srv_arm)
        self.create_service(Trigger, "/rh56e2/grasp/release", self._srv_release)
        self.create_service(Trigger, "/rh56e2/grasp/tare", self._srv_tare)
        self._fails = 0
        self.create_timer(0.02, self._tick)  # step() itself takes 30-400 ms of serial I/O
        self.get_logger().info(f"grasp mode on {self.hand.ser.port} — DISARMED (verified={self.verified})")

    def _sim_object(self, msg):
        self.fake.object = json.loads(msg.data) if msg.data.strip() not in ("", "null") else None

    def _tick(self):
        try:
            status = self.grasp.step()
            self._fails = 0
        except HandFault as exc:
            self.get_logger().error(f"FAULT -> disarmed: {exc}")
            status = self.grasp.status()
        except P.ProtocolError as exc:
            self._fails += 1
            self.get_logger().warn(f"read failed: {exc}", throttle_duration_sec=1.0)
            if self._fails >= 5 and self.grasp.safe.armed:
                self.get_logger().error("feedback lost -> disarm")
                self.grasp.disarm("feedback lost")
            return
        self.pub_armed.publish(Bool(data=self.grasp.safe.armed))
        self.pub_status.publish(String(data=json.dumps(status)))
        st = self.grasp.last_state
        if st is None:
            return
        q = self.jmap.hw_raw_to_rad(st.angle)
        effort = [st.force[i] * 9.81e-3 for i in self.jmap.hw_index]
        stamp = self.get_clock().now().to_msg()
        for pub, names in ((self.pub_js, JOINT_NAMES), (self.pub_urdf, URDF_NAMES)):
            m = JointState()
            m.header.stamp = stamp
            m.name, m.position, m.effort = list(names), q, effort
            pub.publish(m)

    def _srv_arm(self, req, res):
        try:
            if req.data and self.grasp.safe.armed:
                res.success, res.message = True, "already armed (ignored)"
                return res
            if req.data:
                if not self.verified and not self.allow_unverified:
                    res.success, res.message = False, "refused: not hardware_verified (allow_unverified:=true for commissioning)"
                    return res
                self.grasp.arm()
                res.success, res.message = True, "armed: opening to ready pose, then taring tactile"
            else:
                self.grasp.disarm("service request")
                res.success, res.message = True, "disarmed (holding)"
        except Exception as exc:
            res.success, res.message = False, f"{type(exc).__name__}: {exc}"
        self.get_logger().info(f"/rh56e2/arm({req.data}): {res.message}")
        return res

    def _srv_release(self, req, res):
        self.grasp.release()
        res.success, res.message = True, f"state {self.grasp.state}"
        return res

    def _srv_tare(self, req, res):
        if self.grasp.state not in ("READY", "DISARMED"):
            res.success, res.message = False, f"tare only in READY/DISARMED (now {self.grasp.state})"
            return res
        try:
            self.grasp.tare()
            res.success, res.message = True, "tactile re-zeroed"
        except Exception as exc:
            res.success, res.message = False, str(exc)
        return res

    def shutdown(self):
        try:
            self.grasp.disarm("node shutdown")
        finally:
            self.hand.close()
            if self.fake:
                self.fake.stop()


def main():
    rclpy.init()
    node = GraspNode()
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
