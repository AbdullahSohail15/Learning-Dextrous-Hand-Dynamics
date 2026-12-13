"""Hold a 50 mm ball in the upright MuJoCo RH56E2 and read virtual tactile loads."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rh56_mujoco_benchmark import ACTUATED, META, build_model

# Model order is thumb yaw, thumb bend, index, middle, ring, little.
INITIAL = np.array([1.173930484142017, .38229453764759413, .05157748061659075,
                    .04641315220561706, .8175115207462019, 1.2431360724267804])
TARGET = INITIAL + [0, .12, 0, 0, .12, .12]
BALL_START = [.04350482453487654, -.0011654340291629196, .128043078071467]
BALL_RADIUS_M = .025
BALL_MASS_KG = .008
HOLD_S = 5.0
MIN_CONTACT_N = .025
CENTER_BAND_M = .012
MAX_DROP_M = .002
SUPPORT = ("Thumb", "Ring", "Little")
LABELS = ("Thumb", "Index", "Middle", "Ring", "Little", "Palm")


def make_scene(radius_m=BALL_RADIUS_M, mass_kg=BALL_MASS_KG):
    hand = build_model(position_actuators=True)
    with TemporaryDirectory() as tmp:
        scene_path = Path(tmp) / "hand.xml"
        mujoco.mj_saveLastXML(str(scene_path), hand)
        scene = ET.parse(scene_path).getroot()
    scene.find("option").set("gravity", "0 0 -9.81")
    for geom in scene.findall(".//geom"):
        if "_collision_" in geom.get("name", ""):
            geom.set("contype", "1")
            geom.set("conaffinity", "2")
            geom.set("group", "3")
    world = scene.find("worldbody")
    asset = scene.find("asset")
    ET.SubElement(asset, "texture", name="ball_bench_grid", type="2d", builtin="checker",
                  width="128", height="128", rgb1=".16 .20 .26", rgb2=".23 .28 .35")
    ET.SubElement(asset, "material", name="ball_bench", texture="ball_bench_grid",
                  texuniform="true", texrepeat="8 8", reflectance="0")
    # The visual floor is deliberately outside the ball's contact model.
    ET.SubElement(world, "geom", name="ball_bench_floor", type="plane", pos="0 0 -.008",
                  size=".4 .4 .01", material="ball_bench", contype="0", conaffinity="0")
    ET.SubElement(world, "light", pos=".4 -.4 .55", dir="-.4 .4 -.45", directional="true")
    ball = ET.SubElement(world, "body", name="ball", pos="0.04 0 .13")
    ET.SubElement(ball, "freejoint", name="ball_joint")
    ET.SubElement(ball, "geom", name="ball", type="sphere", size=str(radius_m), mass=str(mass_kg),
                  contype="2", conaffinity="1", condim="6", friction="1.2 .015 .003",
                  priority="1", solref=".045 1", solmix="20", rgba=".96 .96 .95 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    model.actuator_gainprm[:, 0] = 4
    model.actuator_biasprm[:, 1] = -4
    model.actuator_biasprm[:, 2] = -.12
    model.actuator_forcerange[:] = [-.13, .13]
    model.dof_armature[[model.joint(name).dofadr.item() for name in ACTUATED]] = .0001
    return model


class TactileCup:
    def __init__(self, *, radius_m=BALL_RADIUS_M, mass_kg=BALL_MASS_KG):
        self.model = make_scene(radius_m, mass_kg)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.joints = [self.model.joint(name).qposadr.item() for name in ACTUATED]
        self.ball_geom = self.model.geom("ball").id
        self.ball_q = self.model.joint("ball_joint").qposadr.item()
        self.labels = {}
        for index in range(self.model.ngeom):
            kind = self.model.geom(index).name.split("_", 1)[0]
            if kind in ("thumb", "index", "middle", "ring", "pinky", "hand"):
                self.labels[index] = {"pinky": "Little", "hand": "Palm"}.get(kind, kind.title())

    @property
    def center(self):
        return self.data.qpos[self.ball_q:self.ball_q + 3]

    def reset(self, *, initial=INITIAL, target=TARGET, center=BALL_START):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.joints] = initial
        for child, coupling in META["coupling"].items():
            source = self.data.joint(coupling["source"]).qpos[0]
            self.data.joint(child).qpos[0] = source * coupling["multiplier"] + coupling["offset"]
        self.data.qpos[self.ball_q:self.ball_q + 7] = [*center, 1, 0, 0, 0]
        self.data.ctrl[:] = target
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=round(2 / self.dt))

    def tactile(self):
        loads = dict.fromkeys(LABELS, 0.0)
        points = []
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if self.ball_geom not in contact.geom:
                continue
            hand_geom = contact.geom[0] if contact.geom[1] == self.ball_geom else contact.geom[1]
            label = self.labels.get(hand_geom)
            if label is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            normal = float(wrench[0])
            if normal > 0:
                loads[label] += normal
                points.append((contact.pos.copy(), normal))
        return loads, points


def check(cup):
    cup.reset()
    start = cup.center.copy()
    trace = []
    worst_drop = worst_lateral = 0.0
    grasp_kept = True
    for index in range(round(HOLD_S / cup.dt)):
        mujoco.mj_step(cup.model, cup.data)
        loads, _ = cup.tactile()
        grasp_kept &= all(loads[digit] >= MIN_CONTACT_N for digit in SUPPORT)
        worst_lateral = max(worst_lateral, abs(float(cup.center[1])))
        worst_drop = max(worst_drop, float(start[2] - cup.center[2]))
        if index % 50 == 49:
            trace.append(dict(time_s=(index + 1) * cup.dt,
                              center_mm=(1000 * cup.center).tolist(), normal_load_n=loads))
    kept = grasp_kept and worst_lateral <= CENTER_BAND_M and worst_drop <= MAX_DROP_M
    return dict(passed=bool(kept), hold_seconds=HOLD_S, ball_diameter_mm=2 * BALL_RADIUS_M * 1000,
                ball_mass_g=BALL_MASS_KG * 1000, max_lateral_offset_mm=worst_lateral * 1000,
                max_downward_drift_mm=worst_drop * 1000,
                minimum_contact_n=MIN_CONTACT_N, required_contacts=SUPPORT, samples=trace)


def show(cup, *, reset_pose=None, advance=None, frame_seconds=.02, mode="50 mm free ball"):
    from mujoco import viewer

    reset = Event()
    reset_pose = reset_pose or cup.reset

    def key_callback(key):
        if key == ord("R"):
            reset.set()

    with viewer.launch_passive(cup.model, cup.data, key_callback=key_callback,
                               show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            reset_pose()
            window.cam.lookat[:] = (.035, 0, .12)
            window.cam.distance = .37
            window.cam.azimuth = 180
            window.cam.elevation = -9
            window.opt.geomgroup[3] = 0
        while window.is_running():
            now = time.monotonic()
            with window.lock():
                if reset.is_set():
                    reset_pose()
                    reset.clear()
                elif advance is None:
                    mujoco.mj_step(cup.model, cup.data, nstep=round(frame_seconds / cup.dt))
                else:
                    advance()
                loads, points = cup.tactile()
                scene = window.user_scn
                scene.ngeom = 0
                for position, normal in points[:scene.maxgeom]:
                    weight = min(1.0, normal / .40)
                    color = np.array([weight, .85 * (1 - weight), .35, 1], dtype=np.float32)
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([.0017, 0, 0]), position, np.eye(3).ravel(), color)
                    scene.ngeom += 1
            scale = mujoco.mjtFontScale.mjFONTSCALE_100
            window.set_texts([
                (scale, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Upright RH56E2", f"{mode} | R to reset"),
                (scale, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "\n".join(LABELS),
                 "\n".join(f"{loads[label]:.3f} N" for label in LABELS)),
                (scale, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "Virtual tactile",
                 f"Normal contact load | ball lateral offset {1000 * cup.center[1]:+.1f} mm"),
            ])
            window.sync()
            time.sleep(max(0, frame_seconds - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the centered hold without a viewer")
    parser.add_argument("--output", type=Path, help="Save the five-second simulated load trace as JSON")
    args = parser.parse_args()
    cup = TactileCup()
    if args.check or args.output:
        result = check(cup)
        print(f"Five-second hold {'passed' if result['passed'] else 'failed'} | "
              f"lateral offset {result['max_lateral_offset_mm']:.2f} mm | "
              f"downward drift {result['max_downward_drift_mm']:.3f} mm")
        for digit, load in result["samples"][-1]["normal_load_n"].items():
            print(f"{digit}: {load:.3f} N")
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        if not result["passed"]:
            raise SystemExit(1)
    if not args.check:
        show(cup)


if __name__ == "__main__":
    main()
