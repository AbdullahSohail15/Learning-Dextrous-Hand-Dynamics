"""MuJoCo model of the Inspire RH56 hand (palm up) with a cube on the palm, built from the project URDF.

The URDF (assets/inspire_hand/inspire_hand_right.urdf) is converted here, not by MuJoCo's URDF importer, so that:
  - the 6 linkage joints follow their servo joint by the URDF <mimic> law (MuJoCo joint equality, q_link = k * q_servo), as in Isaac;
  - visual meshes are display-only and the collision geometry (meshes + palm boxes) touches only the cube (no hand self-contact:
    gesture safety is handled by the planners, the cube task needs hand-cube and cube-palm contact only);
  - the hand is mounted palm up exactly as in experiment 04 (base rotated -90 deg about y, at 0.5 m), so the palm surface is at
    z = 0.523 m and the cube is placed 3.5 cm towards the finger bases (x = -0.105 m).
Each servo joint carries a MuJoCo position actuator (stiffness 10 N m/rad, critically damped, torque cap = spec tip force x lever,
0.7 / 0.9 N m). Its target is NOT the raw command: inspire_cube.py feeds it the learned servo model's prediction (delay + speed limit),
so the simulated hand moves like the identified real hand and pushes with a bounded force when the cube blocks it.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/inspire_hand"
META = json.load(open(ASSET / "inspire_hand_right_meta.json"))
ACTUATED = META["actuated"]
COUPLING = META["coupling"]
BASE_QUAT = (0.70710678, 0.0, -0.70710678, 0.0)     # palm up (experiment 04)
BASE_POS = (0.0, 0.0, 0.5)
PALM_Z = 0.523
PALM_C = (-0.105, 0.0035)     # between the middle (y 13 mm) and ring (y -6 mm) fingers: both yaw directions reachable


def _quat_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def _f(v):
    return " ".join(f"{x:.8g}" for x in v)


def _origin(el):
    o = el.find("origin")
    xyz = [float(x) for x in o.get("xyz", "0 0 0").split()] if o is not None else [0, 0, 0]
    rpy = [float(x) for x in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
    return xyz, _quat_rpy(*rpy)


def build_xml(cube_size=0.04, cube_mass=0.03, friction=1.0, torsion=0.002, timestep=0.002, with_cube=True, cube_xy=PALM_C):
    urdf = ET.parse(ASSET / "inspire_hand_right.urdf").getroot()
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = urdf.findall("joint")
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
    meshes = {}

    def mesh_name(fn, kind):
        n = f"{kind}_{Path(fn).stem}"
        meshes[n] = str((ASSET / fn).resolve())
        return n

    def geoms(link):
        out = []
        for v in link.findall("visual"):
            g = v.find("geometry/mesh")
            if g is None: continue
            xyz, q = _origin(v)
            mat = ' material="palm"' if link.get("name") in ("hand_base_link", "thumb_proximal_base") else ""
            out.append(f'<geom type="mesh" mesh="{mesh_name(g.get("filename"), "vis")}" pos="{_f(xyz)}" quat="{_f(q)}" class="visual"{mat}/>')
        for c in link.findall("collision"):
            xyz, q = _origin(c); g = c.find("geometry")[0]
            if g.tag == "mesh":
                out.append(f'<geom type="mesh" mesh="{mesh_name(g.get("filename"), "col")}" pos="{_f(xyz)}" quat="{_f(q)}" class="collision"/>')
            elif g.tag == "box":
                s = [float(x) / 2 for x in g.get("size").split()]
                out.append(f'<geom type="box" size="{_f(s)}" pos="{_f(xyz)}" quat="{_f(q)}" class="collision"/>')
            elif g.tag == "cylinder":
                out.append(f'<geom type="cylinder" size="{g.get("radius")} {float(g.get("length")) / 2:.6g}" pos="{_f(xyz)}" quat="{_f(q)}" class="collision"/>')
        return out

    def inertial(link):
        i = link.find("inertial")
        if i is None: return ""
        xyz, q = _origin(i); m = float(i.find("mass").get("value")); I = i.find("inertia")
        full = [float(I.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        return f'<inertial pos="{_f(xyz)}" mass="{m:.6g}" fullinertia="{_f(full)}"/>'

    def body(link_name, joint=None, indent="      "):
        link = links[link_name]; s = []
        if joint is not None:
            xyz, q = _origin(joint)
            s.append(f'{indent}<body name="{link_name}" pos="{_f(xyz)}" quat="{_f(q)}">')
            if joint.get("type") == "revolute":
                ax = joint.find("axis").get("xyz"); lim = joint.find("limit")
                s.append(f'{indent}  <joint name="{joint.get("name")}" axis="{ax}" range="{lim.get("lower")} {lim.get("upper")}" class="servo"/>')
        else:
            s.append(f'{indent}<body name="{link_name}">')
        s.append(f"{indent}  {inertial(link)}")
        s += [f"{indent}  {g}" for g in geoms(link)]
        for cj in children.get(link_name, []):
            s += body(cj.find("child").get("link"), cj, indent + "  ")
        s.append(f"{indent}</body>")
        return s

    base_joint = children["base"][0]                  # fixed base -> hand_base_link
    xyz, q = _origin(base_joint)
    hand = [f'    <body name="base" pos="{_f(BASE_POS)}" quat="{_f(BASE_QUAT)}">',
            f'      <body name="hand_base_link" pos="{_f(xyz)}" quat="{_f(q)}">']
    inner = body("hand_base_link", None, "      ")
    hand += inner[1:]                                   # reuse the body's contents under our own tag
    hand.append("    </body>")
    eqs = [f'    <joint joint1="{n}" joint2="{c["source"]}" polycoef="{c["offset"]} {c["multiplier"]} 0 0 0" solref="0.004 1"/>' for n, c in COUPLING.items()]
    lim = META["spec_limits"]
    acts = [f'    <position name="a_{n}" joint="{n}" kp="10" dampratio="1" forcelimited="true" forcerange="{-lim[n]["effort"]:.3g} {lim[n]["effort"]:.3g}" '
            f'ctrlrange="{_range(urdf, n)}"/>' for n in ACTUATED]
    cube = ""
    if with_cube:
        h = cube_size / 2
        cube = f'''    <body name="cube" pos="{cube_xy[0]} {cube_xy[1]} {PALM_Z + h + 0.01}">
      <freejoint name="cube"/>
      <geom name="cube" type="box" size="{h} {h} {h}" mass="{cube_mass}" friction="{friction} {torsion} 0.0001"
            condim="4" contype="2" conaffinity="1" material="cube"/>
      <geom type="box" size="{h * 0.5} {h * 0.09} 0.0008" pos="{h * 0.35} 0 {h + 0.0006}" rgba="0.08 0.09 0.12 1" contype="0" conaffinity="0"/>
      <geom type="box" size="{h * 0.16} {h * 0.25} 0.0008" pos="{h * 0.78} 0 {h + 0.0006}" rgba="0.08 0.09 0.12 1" contype="0" conaffinity="0"/>
    </body>
    <body name="goal" mocap="true" pos="{cube_xy[0]} {cube_xy[1]} {PALM_Z + h + 0.002}">
      <geom type="box" size="{h * 1.04} {h * 1.04} {h * 1.04}" rgba="0.13 0.8 0.45 0.22" contype="0" conaffinity="0" group="2"/>
      <geom type="box" size="{h * 0.6} 0.0018 0.0012" pos="{h * 0.5} 0 {h * 1.06}" rgba="0.06 0.75 0.4 0.95" contype="0" conaffinity="0" group="2"/>
      <geom type="box" size="{h * 0.18} {h * 0.3} 0.0012" pos="{h * 1.05} 0 {h * 1.06}" rgba="0.06 0.75 0.4 0.95" contype="0" conaffinity="0" group="2"/>
    </body>'''
    asset_meshes = "\n".join(f'    <mesh name="{n}" file="{p}"/>' for n, p in meshes.items())
    return f'''<mujoco model="inspire_rh56_cube">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <size memory="64M"/>
  <visual><global offwidth="1920" offheight="1080" azimuth="140" elevation="-28"/><quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.14 0.14 0.16" diffuse="0.18 0.18 0.2" specular="0.1 0.1 0.1"/>
  </visual>
  <default>
    <joint armature="0.0001" damping="0.002"/>
    <default class="servo"><joint/></default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" material="hand"/></default>
    <default class="collision"><geom contype="1" conaffinity="2" group="3" rgba="0.3 0.5 0.9 0.4" friction="{friction} {torsion} 0.0001" condim="4"/></default>
  </default>
  <asset>
{asset_meshes}
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.62 0.72" rgb2="0.10 0.12 0.17" width="800" height="800"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.40 0.43 0.48" rgb2="0.36 0.39 0.44" width="512" height="512" mark="edge" markrgb="0.30 0.33 0.38"/>
    <material name="floor" texture="grid" texrepeat="16 16" reflectance="0.12"/>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.55 0.40 0.27" rgb2="0.45 0.32 0.21" mark="random" random="0.25" markrgb="0.62 0.47 0.32" width="512" height="512"/>
    <material name="table" texture="wood" texrepeat="3 3" specular="0.2" shininess="0.3" reflectance="0.05"/>
    <material name="hand" rgba="0.86 0.87 0.90 1" specular="0.7" shininess="0.6" reflectance="0.04"/>
    <material name="palm" rgba="0.20 0.22 0.26 1" specular="0.5" shininess="0.5"/>
    <material name="metal" rgba="0.55 0.58 0.62 1" specular="0.9" shininess="0.8" reflectance="0.1"/>
    <material name="cube" rgba="0.96 0.47 0.13 1" specular="0.35" shininess="0.4"/>
  </asset>
  <worldbody>
    <light name="key" directional="true" pos="0.35 -0.45 1.25" dir="-0.35 0.45 -0.85" diffuse="0.55 0.53 0.50" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill" directional="true" pos="-0.6 0.5 1.0" dir="0.6 -0.5 -0.6" diffuse="0.16 0.18 0.22" castshadow="false"/>
    <light name="rim" directional="true" pos="-0.4 -0.6 0.7" dir="0.4 0.6 -0.2" diffuse="0.10 0.10 0.12" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.01" material="floor" contype="0" conaffinity="0"/>
    <geom name="table" type="box" size="0.30 0.22 0.015" pos="-0.06 0 0.385" material="table" contype="0" conaffinity="0"/>
    <geom type="box" size="0.012 0.012 0.185" pos="-0.33 -0.19 0.185" material="metal" contype="0" conaffinity="0"/>
    <geom type="box" size="0.012 0.012 0.185" pos="-0.33 0.19 0.185" material="metal" contype="0" conaffinity="0"/>
    <geom type="box" size="0.012 0.012 0.185" pos="0.21 -0.19 0.185" material="metal" contype="0" conaffinity="0"/>
    <geom type="box" size="0.012 0.012 0.185" pos="0.21 0.19 0.185" material="metal" contype="0" conaffinity="0"/>
    <geom type="cylinder" size="0.029 0.028" pos="0.028 0 0.5" quat="0.7071068 0 0.7071068 0" material="metal" contype="0" conaffinity="0"/>
    <geom type="cylinder" size="0.032 0.004" pos="0.003 0 0.5" quat="0.7071068 0 0.7071068 0" material="palm" contype="0" conaffinity="0"/>
    <geom type="cylinder" size="0.015 0.036" pos="0.045 0 0.436" material="metal" contype="0" conaffinity="0"/>
    <geom type="box" size="0.035 0.035 0.005" pos="0.045 0 0.405" material="metal" contype="0" conaffinity="0"/>
{chr(10).join(hand)}
{cube}
  </worldbody>
  <equality>
{chr(10).join(eqs)}
  </equality>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>'''


def _range(urdf, name):
    for j in urdf.findall("joint"):
        if j.get("name") == name:
            l = j.find("limit"); return f'{l.get("lower")} {l.get("upper")}'
    raise KeyError(name)


def load(**kw):
    import mujoco
    return mujoco.MjModel.from_xml_string(build_xml(**kw))


if __name__ == "__main__":
    import mujoco
    m = load()
    print(f"nq {m.nq} nv {m.nv} nu {m.nu} ngeom {m.ngeom} neq {m.neq} bodies {m.nbody}")
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    print("palm-top boxes z:", [round(float(d.geom_xpos[i][2]), 4) for i in range(m.ngeom) if m.geom_bodyid[i] == m.body("hand_base_link").id and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX][:6])
