"""AprilTag/ArUco cube geometry shared by cube_tags.py, cube_calib.py and cube_pose.py.

Cube frame: origin at the cube center, axes along the face normals.
Tags: 24 small ArUco 4x4 tags (ids 0-23), stuck anywhere by hand (about 4 per face,
spread out, away from the fingertip contact area in the face centre, never across an edge).

Tag local frame (OpenCV ArUco convention, as printed): x = right, y = up, z = out of the
face; the detector returns corners in the order TL, TR, BR, BL.

There is no fixed layout: cube_calib.py measures where every tag is, finds the faces and the
cube centre from the geometry, and writes a JSON tag map that cube_pose.py loads.
FACES/face_frame are only used by the synthetic tests.
"""

import json

import numpy as np

DICT_NAME = "DICT_4X4_50"
DEFAULT_CUBE_EDGE_M = 0.060
DEFAULT_TAG_M = 0.015  # black square edge
DEFAULT_STICKER_M = 0.020  # tag + white quiet zone (cut size)
REF_ID = 49
DEFAULT_REF_M = 0.040

X, Y, Z = np.eye(3)
# face name -> (tag-x axis, tag-y axis) in the cube frame (tag z = outward normal).
FACES = {
  "+X": (-Z, +Y),
  "-X": (+Z, +Y),
  "+Y": (+X, -Z),
  "-Y": (+X, +Z),
  "+Z": (+X, +Y),
  "-Z": (+X, -Y),
}
FACE_NAMES = list(FACES)
CUBE_TAG_IDS = list(range(24))


def face_frame(face, edge):
  """(R, t): face-local (u right, v up, n out) -> cube frame, t = face center."""
  ax, ay = FACES[face]
  az = np.cross(ax, ay)
  return np.stack([ax, ay, az], axis=1), az * edge / 2


def square(size):
  s = size / 2
  return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


def tag_pose_from_corners(corners):
  """4x4 pose (tag-local -> parent) of a square tag from its 4 corners (TL, TR, BR, BL)."""
  corners = np.asarray(corners, float)
  x = (corners[1] - corners[0]) + (corners[2] - corners[3])
  y = (corners[0] - corners[3]) + (corners[1] - corners[2])
  x /= np.linalg.norm(x)
  z = np.cross(x, y)
  z /= np.linalg.norm(z)
  y = np.cross(z, x)
  T = np.eye(4)
  T[:3, :3] = np.stack([x, y, z], 1)
  T[:3, 3] = corners.mean(0)
  return T


def cube_vertices(edge):
  h = edge / 2
  return np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])


CUBE_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def save_map(path, tag_map, edge, tag_size, meta=None):
  data = {
    "dictionary": DICT_NAME,
    "edge_m": edge,
    "tag_m": tag_size,
    "tags": {str(k): np.asarray(v).round(6).tolist() for k, v in sorted(tag_map.items())},
    "meta": meta or {},
  }
  with open(path, "w") as f:
    json.dump(data, f, indent=1)


def load_map(path):
  with open(path) as f:
    d = json.load(f)
  assert d["dictionary"] == DICT_NAME, d["dictionary"]
  return {int(k): np.array(v) for k, v in d["tags"].items()}, d["edge_m"], d["tag_m"], d.get("meta", {})


def _self_check():
  for f in FACES:
    R, _ = face_frame(f, 1)
    assert np.isclose(np.linalg.det(R), 1)
    T = tag_pose_from_corners(square(0.02) @ R.T)
    assert np.allclose(T[:3, :3], R)
  return True


def make_detector():
  """ArUco detector for small (~15 mm) tags at 25-40 cm. Corners are re-fitted by refine_edges()."""
  import cv2

  params = cv2.aruco.DetectorParameters()
  # SUBPIX is ~15x faster than APRILTAG refinement (5 vs 77 ms/frame at 720p); its ~0.3 px
  # inward bias is removed by refine_edges(), which re-fits the corners from the tag edges.
  params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
  params.cornerRefinementWinSize = 3
  params.minMarkerPerimeterRate = 0.02
  dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
  return cv2.aruco.ArucoDetector(dic, params)


def refine_edges(gray, c, n_samp=12, half=2.5, step=0.2, min_contrast=8.0):
  """Sub-pixel corners as intersections of lines fitted to the 4 outer edges of the tag.

  OpenCV's SUBPIX refinement pulls L-shaped corners ~0.3 px inwards, which on a 30 px tag is a
  ~2% scale error (-> depth error). Edge-line fitting is unbiased for symmetric blur.
  """
  import cv2

  c = np.asarray(c, np.float64)
  ctr = c.mean(0)
  offs = np.arange(-half, half + 1e-9, step)
  lines = []
  for k in range(4):
    p0, p1 = c[k], c[(k + 1) % 4]
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 6:
      return c
    t = d / L
    n = np.array([-t[1], t[0]])
    if n @ ((p0 + p1) / 2 - ctr) < 0:
      n = -n  # point outwards (black border -> white quiet zone)
    pts = p0 + np.linspace(0.15, 0.85, n_samp)[:, None] * d
    grid = pts[:, None, :] + offs[None, :, None] * n
    prof = cv2.remap(gray, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(
      np.float64
    )
    g = np.diff(prof, axis=1)  # outward derivative: positive on the black->white edge
    edge_pts = []
    for r in range(n_samp):
      j = int(np.argmax(g[r]))
      if g[r, j] * (1 / step) < min_contrast or j == 0 or j == g.shape[1] - 1:
        continue
      a, b, cc = g[r, j - 1], g[r, j], g[r, j + 1]
      den = a - 2 * b + cc
      delta = 0.5 * (a - cc) / den if den != 0 else 0.0
      off = (offs[j] + offs[j + 1]) / 2 + delta * step
      edge_pts.append(pts[r] + off * n)
    if len(edge_pts) < 4:
      return c
    E = np.array(edge_pts)
    m = E.mean(0)
    _, _, Vt = np.linalg.svd(E - m)
    lines.append((m, Vt[0]))
  out = np.empty_like(c)
  for k in range(4):  # corner k = start of edge k = end of edge k-1
    (m1, d1), (m2, d2) = lines[k - 1], lines[k]
    A = np.stack([d1, -d2], 1)
    if abs(np.linalg.det(A)) < 1e-6:
      return c
    s_ = np.linalg.solve(A, m2 - m1)
    out[k] = m1 + s_[0] * d1
  if np.max(np.linalg.norm(out - c, axis=1)) > 2.0:  # refinement went astray
    return c
  return out


def start_color_stream(width=1280, height=720, fps=30):
  """Start a RealSense color stream at a fixed frame rate. Returns (pipeline, K, dist)."""
  import pyrealsense2 as rs

  pipe, cfg = rs.pipeline(), rs.config()
  cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
  prof = pipe.start(cfg)
  for s in prof.get_device().query_sensors():
    # keep the requested fps in dim light (auto exposure may otherwise stretch frames)
    if s.supports(rs.option.auto_exposure_priority):
      s.set_option(rs.option.auto_exposure_priority, 0)
  intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
  K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
  return pipe, K, np.array(intr.coeffs[:5])


def detect(detector, gray, refine=True):
  corners, ids, _ = detector.detectMarkers(gray)
  if ids is None or len(ids) == 0:
    return {}
  out = {}
  for i, cc in zip(ids.ravel(), corners):
    cc = cc.reshape(4, 2).astype(np.float64)
    if refine:  # two passes: the second removes the dependence on the SUBPIX starting corners
      cc = refine_edges(gray, refine_edges(gray, cc))
    out[int(i)] = cc
  return out


if __name__ == "__main__":
  print("self check:", _self_check())
