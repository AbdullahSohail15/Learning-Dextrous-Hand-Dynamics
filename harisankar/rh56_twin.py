"""Read-only RH56E2 right-hand mirror and simulation pose preview."""
import argparse
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import serial

MODEL = Path(__file__).resolve().parent / ".rh56-model/assets/rh56e2_right.xml"
JOINTS = ("pinky_joint", "ring_joint", "middle_joint", "index_joint",
          "thumb_joint2", "thumb_joint1")
PREVIEWS = {
    ord("1"): (1000, 1000, 1000, 1000, 1000, 1000),  # Open
    ord("2"): (100, 100, 100, 1000, 600, 450),       # Point
    ord("3"): (100, 100, 100, 100, 350, 350),        # Fist
}


def pose_mapper(model, data):
    """Map RH56 feedback in hardware order to the visual hand's joint positions."""
    couplings = [
        (model.joint(joint.get("joint1")).qposadr.item(),
         model.joint(joint.get("joint2")).qposadr.item(),
         [float(value) for value in joint.get("polycoef").split()])
        for joint in ET.parse(MODEL).findall("./equality/joint")
    ]
    active_joints = [model.joint(name) for name in JOINTS]

    def apply_pose(angles):
        for joint, angle in zip(active_joints, angles):
            low, high = joint.range
            data.qpos[joint.qposadr.item()] = low + (1 - angle / 1000) * (high - low)
        for child, parent, coefficients in couplings:
            data.qpos[child] = sum(c * data.qpos[parent] ** i for i, c in enumerate(coefficients))
        mujoco.mj_forward(model, data)

    return apply_pose


def transfer(port, hand_id, command, address, payload, reply_size):
    prefix = bytes((command,)) + struct.pack("<H", address)
    body = bytes((hand_id, len(prefix) + len(payload))) + prefix + payload
    port.write(b"\xeb\x90" + body + bytes((sum(body) & 255,)))
    reply = port.read(8 + reply_size)
    header = bytes((0x90, 0xEB, hand_id, reply_size + 3)) + prefix
    if (len(reply) != 8 + reply_size or not reply.startswith(header)
            or sum(reply[2:-1]) % 256 != reply[-1]):
        raise RuntimeError(f"Invalid response for register {address}: {reply.hex(' ') or 'timeout'}")
    return reply[7:-1]


def write_registers(port, hand_id, address, values):
    if transfer(port, hand_id, 0x12, address, values, 1) != b"\x01":
        raise RuntimeError(f"Write rejected for register {address}")


def read_angles(port, hand_id):
    angles = struct.unpack("<6h", transfer(port, hand_id, 0x11, 1546, b"\x0c", 12))
    if any(not 0 <= angle <= 1000 for angle in angles):
        raise RuntimeError(f"Invalid angle readings: {angles}")
    return angles


def read_tactile(port, hand_id, address, size):
    data = bytearray()
    for offset in range(0, size, 240):
        count = min(240, size - offset)
        data.extend(transfer(port, hand_id, 0x11, address + offset, bytes((count,)), count))
    return struct.unpack(f"<{size // 2}H", data)


def main(tactile_display_class=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", help="RS-485 serial device for live mirroring")
    mode.add_argument("--preview", action="store_true", help="Run without hardware")
    parser.add_argument("--check", action="store_true", help="Read and map one pose without opening a window")
    parser.add_argument("--id", type=int, choices=range(1, 255), default=1, metavar="1-254")
    parser.add_argument("--gestures", action="store_true", help="Enable live gesture keys 1–3")
    parser.add_argument("--open-on-start", action="store_true", help="Run the open gesture after the viewer starts")
    parser.add_argument("--tactile", action="store_true", help="Show live tactile readings in read-only mode")
    parser.add_argument("--tactile-scale", type=int, default=100, metavar="RAW",
                        help="Raw change at the top of the tactile color and curve scales")
    args = parser.parse_args()
    if args.tactile_scale < 1:
        parser.error("--tactile-scale must be positive")
    if args.tactile and (not args.port or args.gestures):
        parser.error("--tactile requires --port and cannot be combined with --gestures")
    if (args.gestures and not args.port) or (args.open_on_start and not args.gestures):
        parser.error("--gestures requires --port, and --open-on-start requires --gestures")

    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    apply_pose = pose_mapper(model, data)

    selected_pose = PREVIEWS[ord("1")]

    pending_pose = None

    def select_pose(key):
        nonlocal selected_pose, pending_pose
        if key in PREVIEWS:
            if args.preview:
                selected_pose = PREVIEWS[key]
            elif args.gestures:
                pending_pose = PREVIEWS[key]

    port = None
    dashboard = None
    original_speeds = None
    target = None
    try:
        if args.port:
            port = serial.Serial(args.port, 115200, timeout=0.15, write_timeout=0.15, exclusive=True)
            port.reset_input_buffer()
        angles = read_angles(port, args.id) if port else selected_pose
        apply_pose(angles)
        print("Angles (little, ring, middle, index, thumb bend, thumb rotation)", angles, flush=True)
        tactile = None
        if args.tactile:
            from rh56_tactile import GROUPS, TactileDisplay, TactileWindow

            display_class = tactile_display_class or TactileDisplay
            tactile = display_class(
                model, lambda address, size: read_tactile(port, args.id, address, size),
                args.tactile_scale,
            )
            print("Recording tactile baseline. Leave the pads untouched at startup.", flush=True)
            for group in GROUPS:
                tactile.update(group, baseline=True)
            tactile.colors()
        if args.check:
            print("Mapped MuJoCo joints:",
                  [round(data.qpos[model.joint(name).qposadr.item()], 4) for name in JOINTS])
            return
        if args.preview or args.gestures:
            print("Press 1 for open, 2 for point, 3 for fist.", flush=True)
        with mujoco.viewer.launch_passive(model, data, key_callback=select_pose,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = model.stat.center
                viewer.cam.distance = model.stat.extent * 1.5
            if tactile:
                dashboard = TactileWindow()
            if args.open_on_start:
                pending_pose = PREVIEWS[ord("1")]
            while viewer.is_running():
                started = time.monotonic()
                if port:
                    if pending_pose is not None and target is None:
                        target, pending_pose = pending_pose, None
                        original_speeds = transfer(port, args.id, 0x11, 1522, b"\x0c", 12)
                        slow = struct.pack("<6h", *([50] * 6))
                        write_registers(port, args.id, 1522, slow)
                        if transfer(port, args.id, 0x11, 1522, b"\x0c", 12) != slow:
                            raise RuntimeError("Could not verify gesture speed")
                        write_registers(port, args.id, 1486, struct.pack("<6h", *target))
                        deadline = time.monotonic() + 15
                        print("Gesture started:", target, flush=True)
                    angles = read_angles(port, args.id)
                    if target is not None and all(abs(a - b) <= 25 for a, b in zip(angles, target)):
                        write_registers(port, args.id, 1522, original_speeds)
                        original_speeds = None
                        target = None
                        print("Gesture reached:", angles, flush=True)
                    elif target is not None and time.monotonic() > deadline:
                        raise RuntimeError(f"Gesture did not reach the requested pose: {angles}")
                else:
                    angles = selected_pose
                if tactile:
                    tactile.sample()
                with viewer.lock():
                    apply_pose(angles)
                    if tactile:
                        tactile.colors()
                if dashboard:
                    dashboard.update(tactile)
                viewer.sync()
                time.sleep(max(0, 0.04 - (time.monotonic() - started)))
    except (serial.SerialException, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if dashboard:
            dashboard.close()
        if port:
            try:
                if original_speeds is not None:
                    try:
                        angles = read_angles(port, args.id)
                        write_registers(port, args.id, 1486, struct.pack("<6h", *angles))
                        write_registers(port, args.id, 1522, original_speeds)
                    except (RuntimeError, serial.SerialException) as error:
                        print(f"Could not stop the gesture and restore speeds: {error}", flush=True)
            finally:
                port.close()


if __name__ == "__main__":
    main()
