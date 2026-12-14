"""Run one RH56 gesture using GitHub's learned delay model and CEM-MPC."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[1]
INSPIRE = SOURCE / "INSPIRE"
sys.path[:0] = [str(INSPIRE), str(SOURCE / "REAL_WORLD/inspire_rh56e2_driver")]

from inspire_dynamics import control_ext, servo_model_ext
from inspire_dynamics.control import D2R
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics.real_hand import CONTROL_DT, DEFAULT_MAP, RealHand, ServoMap
from inspire_dynamics.torch_kin import InspireKin

FIT = INSPIRE / "artifacts/exp05/r1_explore/20261128_155252/ext_fit/fits_ext.pt"


def follow(hand, gestures, waypoints, model, lo, hi):
    controller = control_ext.CEM(model, lo / D2R, hi / D2R, seed=0)
    pose = torch.tensor(hand.p / D2R, dtype=torch.float32)
    history = [pose.clone() for _ in range(servo_model_ext.KD)]
    previous = pose[None]
    velocity = torch.zeros_like(pose)
    for waypoint in waypoints:
        goal = torch.tensor(waypoint / D2R, dtype=torch.float32)[None]
        deadline = time.monotonic() + 8
        step = 0
        while time.monotonic() < deadline:
            if step % 3 == 0:
                state = torch.cat([pose, velocity, *history])[None]
                commands = controller.plan(state, previous, goal)
            command = commands[:, step % 3].clamp(lo / D2R, hi / D2R)
            target = (command[0] * D2R).numpy()
            current = pose.numpy() * D2R
            if gestures.line_pen(current, target) > max(0.0005, gestures.pen(current) + 0.0001):
                raise RuntimeError("CEM command failed the clearance check")
            actual, force = hand.advance(target)
            if not hand.last_step_ok:
                raise RuntimeError("Serial reply missed during gesture")
            if np.abs(force).max() > 250:
                hand.retreat()
                raise RuntimeError("Contact threshold exceeded")
            updated = torch.tensor(actual / D2R, dtype=torch.float32)
            velocity = (updated - pose) / CONTROL_DT
            pose = updated
            sent = hand.map.p_of_raw_hw(hand.map.raw_hw_of_p(target))
            previous = torch.tensor(sent / D2R, dtype=torch.float32)[None]
            history = [*history[1:], previous[0]]
            step += 1
            if np.max(np.abs(actual - waypoint)) / D2R < 2:
                break
        else:
            raise RuntimeError("Waypoint timed out")
    return float(np.sqrt(np.mean((actual - waypoints[-1]) ** 2)) / D2R)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gesture", nargs="?", default="point")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="Exercise the controller with GitHub's fake serial hand (default)")
    mode.add_argument("--port", help="Physical RH56 RS-485 port")
    parser.add_argument("--servo-map", type=Path, help="Calibration JSON verified on this hand")
    parser.add_argument("--at-bench", action="store_true", help="Operator is beside the physical hand with access to power cutoff")
    parser.add_argument("--fit", type=Path, default=FIT)
    args = parser.parse_args()
    if args.port and (not args.at_bench or not args.servo_map or not args.servo_map.is_file()):
        parser.error("physical mode requires --at-bench and an existing --servo-map calibrated for this hand")
    torch.set_num_threads(1)
    kin = InspireKin("cpu")
    path = args.servo_map or DEFAULT_MAP
    low, high = ServoMap(kin.hi.numpy(), path).p_limits()
    lo = torch.maximum(kin.lo, torch.tensor(low, dtype=torch.float32))
    hi = torch.minimum(kin.hi, torch.tensor(high, dtype=torch.float32))
    gestures = RealGestures(kin, lo.numpy(), hi.numpy())
    if args.gesture not in gestures.goal:
        parser.error(f"choose a gesture: {', '.join(gestures.names)}")
    fit = torch.load(args.fit, map_location="cpu", weights_only=False)["+delay"]
    model = control_ext.ModelStepExt(fit["theta"], fit["delay"], lo, hi, fit["switches"])
    print(f"Learned command delay: {fit['delay'].item() * 1000:.0f} ms", flush=True)
    with ExitStack() as stack:
        port = args.port
        if not port:
            from inspire_rh56e2_driver.fake_hand import FakeHand

            fake = FakeHand(1).start()
            stack.callback(fake.stop)
            port = fake.port
        hand = stack.enter_context(RealHand(port, sigma=200 if args.port else 300,
                                            force_set=200, servo_map=path, hi=kin.hi.numpy()))
        if args.port:
            temperatures = hand.hand.read("TEMP")
            if any(not 0 <= value <= 100 for value in temperatures):
                raise RuntimeError(f"Out-of-range actuator temperature registers: {temperatures}")
        target = gestures.goal[args.gesture]
        waypoints = gestures.path(hand.read_p(), target)
        if not waypoints:
            raise RuntimeError("No collision-checked route to this gesture")
        hand.arm()
        error = follow(hand, gestures, waypoints, model, lo, hi)
        print(f"{args.gesture}: final joint RMSE {error:.2f}°")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
