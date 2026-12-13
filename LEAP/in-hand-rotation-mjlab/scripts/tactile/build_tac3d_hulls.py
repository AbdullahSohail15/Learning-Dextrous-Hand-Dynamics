"""Build the Tac3D-DL1 fingertip's collision hulls from the vendor CAD (run once; the result ships with the package).

  uv run --with cadquery-ocp python scripts/tactile/build_tac3d_hulls.py \
      data/tac3d/spec/Tac3D-DL1-model.STEP data/tac3d/spec/Tac3D-DL1-adapter.STEP \
      src/in_hand_rotation_mjlab/robots/leap_hand/tac3d_dl1_hulls.npz

The STEP frame is the sensor's own measurement frame (checked against the live sensor's 3D_Positions: the 400 markers
span x -9..11 mm, y +-10 mm and peak at z = 11.2 mm with normals along +z, which is the CAD's gel dome): +x runs along
the finger towards the tip, +z points out of the gel pad, the adapter plate (which bolts to the finger) is the -x end.
The body is split into convex pieces so that MuJoCo (which collides each mesh as its convex hull) keeps the shape:

  pad     the elastomer dome (z > 1.9 mm, x > -9.5 mm): the only surface that measures force
  front   the housing under the pad (x > -9.5 mm, z <= 2.5 mm), with the rounded tip
  rear    the camera housing behind the pad (x <= -9.5 mm, z <= 3 mm)
  adapter the 5 mm mounting plate

Vertices are stored in metres, in the sensor frame, with each hull reduced to at most ``--max-verts`` vertices.
"""

from __future__ import annotations

import argparse

import numpy as np
import trimesh


def step_vertices(path: str, deflection: float = 0.1) -> np.ndarray:
  """All triangulation vertices of a STEP shape (mm)."""
  from OCP.BRep import BRep_Tool
  from OCP.BRepMesh import BRepMesh_IncrementalMesh
  from OCP.STEPControl import STEPControl_Reader
  from OCP.TopAbs import TopAbs_FACE
  from OCP.TopExp import TopExp_Explorer
  from OCP.TopLoc import TopLoc_Location
  from OCP.TopoDS import TopoDS

  r = STEPControl_Reader()
  r.ReadFile(path)
  r.TransferRoots()
  shape = r.OneShape()
  BRepMesh_IncrementalMesh(shape, deflection, False, 0.2, True)
  pts = []
  ex = TopExp_Explorer(shape, TopAbs_FACE)
  while ex.More():
    face = TopoDS.Face(ex.Current())
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is not None:
      tr = loc.Transformation()
      for i in range(1, tri.NbNodes() + 1):
        p = tri.Node(i).Transformed(tr)
        pts.append((p.X(), p.Y(), p.Z()))
    ex.Next()
  return np.asarray(pts, dtype=np.float64)


def reduced_hull(pts: np.ndarray, max_verts: int) -> np.ndarray:
  """Hull vertices of ``pts``, thinned by farthest-point sampling on the hull vertices (re-hulled)."""
  h = trimesh.Trimesh(vertices=pts, process=False).convex_hull
  v = np.asarray(h.vertices)
  if len(v) <= max_verts:
    return v
  keep = [int(np.argmax(np.linalg.norm(v - v.mean(0), axis=1)))]
  d = np.linalg.norm(v - v[keep[0]], axis=1)
  while len(keep) < max_verts:
    i = int(np.argmax(d))
    keep.append(i)
    d = np.minimum(d, np.linalg.norm(v - v[i], axis=1))
  return np.asarray(trimesh.Trimesh(vertices=v[keep], process=False).convex_hull.vertices)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("model_step")
  ap.add_argument("adapter_step")
  ap.add_argument("out")
  ap.add_argument("--max-verts", type=int, default=64)
  a = ap.parse_args()

  body = step_vertices(a.model_step)
  adapter = step_vertices(a.adapter_step)
  # the CAD has a few stray far vertices (a cable stub at |y| = 32 mm): keep the housing's +-17 mm width
  body = body[np.abs(body[:, 1]) <= 17.5]
  x, z = body[:, 0], body[:, 2]
  pieces = {
    "pad": body[(z > 1.9) & (x > -9.5)],
    "front": body[(x > -9.5) & (z <= 2.5)],
    "rear": body[(x <= -9.5) & (z <= 3.0)],  # the housing top is z = 2.8; above it is the dome's base (pad)
    "adapter": adapter,
  }
  out = {}
  for k, p in pieces.items():
    v = reduced_hull(p, a.max_verts) / 1000.0
    h = trimesh.Trimesh(vertices=v, process=False).convex_hull
    lo, hi = v.min(0) * 1000, v.max(0) * 1000
    print(f"{k:8s}: {len(p):6d} pts -> {len(v):3d} hull verts, volume {h.volume * 1e9:7.0f} mm3, "
          f"x [{lo[0]:6.1f},{hi[0]:6.1f}] y [{lo[1]:6.1f},{hi[1]:6.1f}] z [{lo[2]:6.1f},{hi[2]:6.1f}] mm")
    out[k] = v.astype(np.float32)
  np.savez_compressed(a.out, **out)
  print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
