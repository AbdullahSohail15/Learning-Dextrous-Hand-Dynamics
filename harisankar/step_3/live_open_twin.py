"""Run the Step 3 Open gesture on the RH56E2 and mirror its feedback in MuJoCo."""
import argparse
from pathlib import Path
from threading import Event
import time

import mujoco
from mujoco import viewer
import numpy as np
import torch

from compare_gesture import (  # Also sets up imports for the experiment checkout.
    D2R, RUN, InspireKin, ModelStep, RealGestures, RealHand, ServoMap,
    angles_tensor, run_controller,
)
from inspire_dynamics.real_hand import HW_OF_SERVO
from rh56_twin import MODEL, pose_mapper


def build_scene():
    """Reuse the earlier high-detail hand mesh and add a floor grid for depth."""
    scene = mujoco.MjSpec.from_file(str(MODEL))
    scene.add_texture(name="live_background", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=256, height=256,
                      rgb1=[0.09, 0.13, 0.20], rgb2=[0.24, 0.30, 0.37])
    texture = scene.add_texture(
        name="live_floor_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=128, height=128,
        rgb1=[0.16, 0.20, 0.26], rgb2=[0.20, 0.24, 0.31],
        mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.29, 0.33, 0.39],
    )
    material = scene.add_material(name="live_floor", texuniform=True, texrepeat=[8, 8],
                                  specular=0.05, shininess=0.1)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    floor = scene.geom("floor")
    floor.material = material.name
    floor.rgba = [1, 1, 1, 1]
    model = scene.compile()
    model.vis.headlight.ambient[:] = (0.28, 0.28, 0.28)
    model.vis.headlight.diffuse[:] = (0.62, 0.62, 0.62)
    model.vis.headlight.specular[:] = (0.12, 0.12, 0.12)
    return model


def frame_hand(camera):
    # Ignore the large floor when framing the robot.
    camera.lookat[:] = (-0.01, 0.0, 0.085)
    camera.distance = 0.42
    camera.azimuth = 295
    camera.elevation = -17


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--at-bench", action="store_true",
                        help="Operator is at the hand with access to power cutoff")
    parser.add_argument("--start-from-trace", type=Path,
                        help="On the first Open, prepare the curled starting pose from this Step 3 trace")
    args = parser.parse_args()
    if not args.at_bench:
        parser.error("physical motion requires --at-bench")

    torch.set_num_threads(1)
    fit = torch.load(RUN / "fits.pt", map_location="cpu", weights_only=True)
    calibration = RUN / "calibration_used.json"
    kin = InspireKin("cpu")
    mapping = ServoMap(kin.hi.numpy(), calibration)
    low, high = mapping.p_limits()
    lo = kin.lo.maximum(angles_tensor(low))
    hi = kin.hi.minimum(angles_tensor(high))
    geometry = RealGestures(kin, lo.numpy(), hi.numpy())
    predictor = ModelStep(fit["fits"]["CL"][-1]["theta"], lo, hi)
    goal = geometry.goal["open"]
    preparation = None
    if args.start_from_trace:
        with np.load(args.start_from_trace, allow_pickle=False) as trace:
            initial_deg = np.asarray(trace["initial_deg"], dtype=float)
        if initial_deg.shape != (6,) or not np.isfinite(initial_deg).all():
            parser.error("the starting trace must have six finite initial joint angles")
        preparation = np.radians(initial_deg)
        if np.any(preparation < lo.numpy()) or np.any(preparation > hi.numpy()):
            parser.error("the starting trace is outside the calibrated limits")

    model = build_scene()
    data = mujoco.MjData(model)
    apply_pose = pose_mapper(model, data)
    hardware_order = np.argsort(HW_OF_SERVO)

    def mirror_feedback(measured):
        # Reverse the calibration without clipping feedback to the command envelope.
        raw = mapping.r_open - (measured / mapping.hi) * (mapping.r_open - mapping.r_closed)
        apply_pose(raw[hardware_order])

    requested = Event()

    def key_callback(key):
        if key == ord("O"):
            requested.set()

    with RealHand(args.port, sigma=fit["sigma"], force_set=200, servo_map=calibration,
                  hi=kin.hi.numpy()) as hand:
        mirror_feedback(hand.read_p())
        with viewer.launch_passive(model, data, key_callback=key_callback,
                                   show_left_ui=False, show_right_ui=False) as window:
            with window.lock():
                frame_hand(window.cam)
            message = "Press O to run Open"
            print("Click the MuJoCo window and press O. Close the viewer to stop.", flush=True)

            def display(measured, status):
                with window.lock():
                    mirror_feedback(measured)
                window.set_texts((None, None, "Physical RH56E2 feedback", status))
                window.sync()

            def execute(start, target, label):
                waypoints = geometry.path(start, target)
                if not waypoints:
                    raise RuntimeError(f"{label}: no clearance-checked route")

                def advance(command):
                    if not window.is_running():
                        raise RuntimeError("viewer closed")
                    measured, force = hand.advance(command)
                    if not hand.last_step_ok:
                        raise RuntimeError("serial reply missed")
                    display(measured, label)
                    return measured, force, hand.timing[-1][0]

                _, status, _ = run_controller(
                    start, waypoints, predictor, geometry, lo, hi, mapping, advance, real=True
                )
                if status == "stopped: force threshold":
                    hand.retreat()
                if status != "complete":
                    raise RuntimeError(f"{label}: {status}")
                measured = hand.hold()
                error = float(np.sqrt(np.mean((measured - target) ** 2)) / D2R)
                return measured, error

            while window.is_running():
                measured = hand.read_p()
                display(measured, message)
                if not requested.is_set():
                    time.sleep(0.05)
                    continue

                target = preparation if preparation is not None else goal
                if not geometry.path(measured, target):
                    raise RuntimeError("No clearance-checked route from the current hand pose")
                start = hand.arm() if not hand.armed else measured
                hand.t_next = None
                try:
                    if preparation is not None:
                        start, _ = execute(start, preparation, "Preparing the curled pose")
                        preparation = None
                        hand.t_next = None
                    _, error = execute(start, goal, "Opening with CEM-MPC")
                except RuntimeError:
                    if not window.is_running():
                        break
                    raise
                message = f"Open complete: {error:.2f} deg RMSE"
                print(message, flush=True)
                requested.clear()


if __name__ == "__main__":
    main()
