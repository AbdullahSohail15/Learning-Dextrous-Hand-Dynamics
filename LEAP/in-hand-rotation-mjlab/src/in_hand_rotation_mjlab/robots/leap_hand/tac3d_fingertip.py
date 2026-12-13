"""Tac3D-DL1 vision-based tactile fingertips (Acorn Robotics) on the LEAP hand: geometry, mass and contact model.

The real right hand carries one Tac3D-DL1 sensor per finger in place of the stock LEAP fingertip. Each sensor is a
48 x 34 x 33 mm module (33 g + a 6 g adapter plate) whose 20 x 20 mm curved elastomer pad (curvature radius ~30 mm)
is the only surface that measures force (contacts on the housing are not sensed). Tac3D-Core reports the pad's
resultant force in the sensor's own frame, which is the CAD frame of the vendor's STEP model (``tac3d_dl1_hulls.npz``,
built by ``scripts/tactile/build_tac3d_hulls.py``; checked against the live sensors' marker positions):

  +x  along the finger, towards the tip       +z  out of the pad (pressing the pad reads NEGATIVE Fz)
  +y  completes the right-handed frame        origin: the CAD origin (pad apex at about (1, 0, 11) mm)

Here each sensor is a body ``<f>_tac`` (f in if, mf, rf, th) welded to the finger's distal link ``<f>_ds`` whose
frame IS the sensor frame, with four convex collision meshes: ``<f>_tac_pad`` (the gel), ``<f>_tac_front``,
``<f>_tac_rear`` (housing) and ``<f>_tac_adapter``. The stock tip mesh stays in the model as an invisible,
non-colliding geom (MuJoCo specs cannot delete geoms).

Mounting (an assumption until checked against the real hand; ``Tac3dMount``): the adapter plate sits on the distal
link's tip face where the stock tip starts, centred on the link, with the sensor's long axis along the finger and the
pad on the palmar side, i.e. facing the same way as the stock tip's pad (the distal link's -x). In the distal link's
frame the finger points along -y, so sensor (x, y, z) = link (-y, z, -x).

Contact model: the gel uses the compliant-layer settings of the PaXini pad model (``pad_model.LeapPadModel``:
solimp (0.30, 0.99, 3 mm, 0.5, 2), torsion 0.05 / roll 0.005, condim 6, priority 2 so its friction wins); the housing
is printed / machined plastic (condim 3, priority 1). Sliding friction is randomized by the task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

TAC_FINGERS = ("if", "mf", "rf", "th")  # index, middle, ring, thumb (the policy's tactile order)
HULLS_FILE = Path(__file__).with_name("tac3d_dl1_hulls.npz")
TAC_PIECES = ("pad", "front", "rear", "adapter")

# per-finger collision bits, as LEAP_COLLISION (leap_right_constants.py): same-finger geoms never collide
_CONTYPE = {"if": 2, "mf": 4, "rf": 8, "th": 16}
_CONAFFINITY = {"if": 29, "mf": 27, "rf": 23, "th": 15}

# sensor frame -> distal-link frame: sensor x = link -y, sensor y = link +z, sensor z = link -x
_R_LINK_FROM_SENSOR = np.array([[0.0, 0.0, -1.0],
                                [-1.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0]])


def _quat(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(-1))
  return q


@dataclass(frozen=True)
class Tac3dMount:
  """Where the adapter plate's back face sits on the distal link (link frame, m).

  ``tip_face_y``: the link's tip face (where the stock tip mesh starts, along the link's -y finger axis);
  ``centre_z``: the link's lateral centre (the stock tip's); ``palmar_offset``: shifts the sensor towards the palm
  (+) or the back of the finger (-) from the plate-centred default.
  """
  tip_face_y: float
  centre_z: float
  palmar_offset: float = 0.0


# the stock tip meshes' extents in the distal-link frames (right_hand.xml): fingers start at y = -19.6 mm,
# centred on z = 15 mm; the thumb at y = -31.5 mm, centred on z = -14.5 mm
DEFAULT_MOUNTS = {
  "if": Tac3dMount(-0.0196, 0.015),
  "mf": Tac3dMount(-0.0196, 0.015),
  "rf": Tac3dMount(-0.0196, 0.015),
  "th": Tac3dMount(-0.0315, -0.0145),
}

# the adapter plate's back face (sensor x) and its vertical centre (sensor z), from the CAD [m]
_PLATE_BACK_X = -0.0315
_PLATE_CENTRE_Z = -0.0098


@dataclass(frozen=True)
class Tac3dFingertipModel:
  mass: float = 0.039  # sensor 33 g + adapter 6 g (datasheet)
  com: tuple[float, float, float] = (-0.0100, 0.0, -0.0069)  # sensor frame, mass-weighted CAD centroids
  inertia: tuple[float, float, float] = (7.1e-6, 1.10e-5, 1.10e-5)  # box 48 x 33 x 33 mm about the COM
  mounts: dict = field(default_factory=lambda: dict(DEFAULT_MOUNTS))
  pad_friction: tuple[float, float, float] = (1.0, 0.05, 0.005)
  pad_solref: tuple[float, float] = (0.01, 1.0)
  pad_solimp: tuple[float, float, float, float, float] = (0.30, 0.99, 0.003, 0.5, 2.0)
  pad_condim: int = 6
  shell_friction: tuple[float, float, float] = (0.4, 5e-3, 1e-4)
  shell_solref: tuple[float, float] = (0.01, 1.0)
  shell_condim: int = 3
  hide_stock_tips: bool = True


TAC3D_DL1 = Tac3dFingertipModel()


def tac_body_pose(finger: str, m: Tac3dFingertipModel = TAC3D_DL1) -> tuple[np.ndarray, np.ndarray]:
  """(pos, quat) of the sensor frame in the finger's distal-link frame."""
  mt = m.mounts[finger]
  R = _R_LINK_FROM_SENSOR
  # the plate's back-face centre (sensor frame) lands on the tip face's centre, shifted palmar (link -x)
  plate = np.array([_PLATE_BACK_X, 0.0, _PLATE_CENTRE_Z])
  target = np.array([-mt.palmar_offset, mt.tip_face_y, mt.centre_z])
  return target - R @ plate, _quat(R)


def pad_geom_name(finger: str) -> str:
  return f"{finger}_tac_pad"


def tac_geom_patterns() -> tuple[str, ...]:
  """Per-finger pad geom patterns (index, middle, ring, thumb), for contact-sensor primaries."""
  return tuple(rf"{f}_tac_pad" for f in TAC_FINGERS)


@dataclass(frozen=True)
class Tac3dFingertipEditor:
  """mjlab spec editor (duck-typed like ``CollisionCfg``: ``edit_spec(spec)``); append it to the robot's
  ``EntityCfg.collisions`` AFTER the hand's ``CollisionCfg``, so the stock tips' settings are final when disabled."""
  model: Tac3dFingertipModel = TAC3D_DL1

  def edit_spec(self, spec: mujoco.MjSpec) -> None:
    add_tac3d_fingertips(spec, self.model)


def add_tac3d_fingertips(spec: mujoco.MjSpec, m: Tac3dFingertipModel = TAC3D_DL1) -> None:
  hulls = np.load(HULLS_FILE)
  bodies = {b.name.split("/")[-1]: b for b in spec.bodies}
  for g in spec.geoms:
    leaf = g.name.split("/")[-1]
    if leaf in {f"{f}_tip" for f in TAC_FINGERS}:
      g.contype = 0
      g.conaffinity = 0
      if m.hide_stock_tips:
        g.rgba = [0.0, 0.0, 0.0, 0.0]
        g.group = 5
  for f in TAC_FINGERS:
    ds = bodies.get(f"{f}_ds")
    if ds is None:
      raise ValueError(f"no distal link {f}_ds in the spec")
    pos, quat = tac_body_pose(f, m)
    body = ds.add_body()
    body.name = f"{f}_tac"
    body.pos = pos.tolist()
    body.quat = quat.tolist()
    body.mass = m.mass
    body.ipos = list(m.com)
    body.inertia = list(m.inertia)
    body.explicitinertial = True
    for piece in TAC_PIECES:
      mesh = spec.add_mesh()
      mesh.name = f"{f}_tac_{piece}_mesh"
      mesh.uservert = np.asarray(hulls[piece], dtype=np.float64).reshape(-1).tolist()
      geom = body.add_geom()
      geom.name = f"{f}_tac_{piece}"
      geom.type = mujoco.mjtGeom.mjGEOM_MESH
      geom.meshname = mesh.name
      geom.mass = 0.0  # the body's explicit inertial carries the sensor's mass
      geom.contype = _CONTYPE[f]
      geom.conaffinity = _CONAFFINITY[f]
      if piece == "pad":
        geom.condim, geom.priority = m.pad_condim, 2
        geom.friction = list(m.pad_friction)
        geom.solref = list(m.pad_solref)
        geom.solimp = list(m.pad_solimp)
        geom.rgba = [0.95, 0.85, 0.55, 1.0]  # the translucent amber gel
      else:
        geom.condim, geom.priority = m.shell_condim, 1
        geom.friction = list(m.shell_friction)
        geom.solref = list(m.shell_solref)
        geom.rgba = [0.15, 0.15, 0.17, 1.0]
