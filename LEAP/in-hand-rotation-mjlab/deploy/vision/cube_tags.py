"""AprilTag (tag36h11) geometry of the cube and the reference tag, and per-frame pose estimation.

Frames
  reference  the reference tag (default id 10) lying flat and face-up next to the hand: x right,
             y "up" in its image, z = up (out of the tag). Yaw is measured about this z axis.
  cube       the cube's centre, axes along its edges. Face tags 0-5, each centred on its face:
               id 0  top    (+z)   tag "up" edge toward the face with id 4
               id 1  bottom (-z)   tag "up" edge toward the face with id 5
               id 2  +x            tag "up" edge toward the top (id 0)
               id 3  -x            tag "up" edge toward the top
               id 4  +y            tag "up" edge toward the top
               id 5  -y            tag "up" edge toward the top
             (make_tag_sheet.py prints these instructions on each tag.)
  tag        OpenCV's square-marker frame: x right, y toward the tag's top edge, z out of the tag;
             corners in detection order top-left, top-right, bottom-right, bottom-left.

The tag size is the side of the black square (what make_tag_sheet.py prints at --tag-mm).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_APRILTAG_36h11
CUBE_IDS = (0, 1, 2, 3, 4, 5)
REF_ID = 10

# Columns: the tag's x, y, z axes expressed in the cube frame (z = outward face normal).
_FACE_AXES = {
  0: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
  1: ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
  2: ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
  3: ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
  4: ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
  5: ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}
FACE_NAMES = {0: "top (+z)", 1: "bottom (-z)", 2: "+x side", 3: "-x side", 4: "+y side", 5: "-y side"}
FACE_UP_HINT = {0: "tag top edge -> face 4", 1: "tag top edge -> face 5", 2: "tag top edge -> top (0)",
                3: "tag top edge -> top (0)", 4: "tag top edge -> top (0)", 5: "tag top edge -> top (0)"}


def tag_object_points(size_m: float) -> np.ndarray:
  """The 4 tag corners in the tag frame, in OpenCV's detection / IPPE_SQUARE order."""
  h = size_m / 2.0
  return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def face_transform(tag_id: int, cube_m: float) -> np.ndarray:
  """4x4 pose of face tag ``tag_id`` in the cube frame."""
  T = np.eye(4)
  T[:3, :3] = np.array(_FACE_AXES[tag_id], dtype=np.float64).T
  T[:3, 3] = T[:3, 2] * cube_m / 2.0
  return T


def _rt_to_T(rvec, tvec) -> np.ndarray:
  T = np.eye(4)
  T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))[0]
  T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
  return T


def _T_to_rt(T):
  return cv2.Rodrigues(T[:3, :3])[0].reshape(3), T[:3, 3].copy()


def _rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
  c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
  return float(np.arccos(np.clip(c, -1.0, 1.0)))


@dataclass
class Camera:
  K: np.ndarray
  dist: np.ndarray
  width: int
  height: int

  @staticmethod
  def from_json(d: dict, width: int, height: int) -> "Camera":
    K = np.array(d["K"], dtype=np.float64)
    dist = np.array(d.get("dist", [0, 0, 0, 0, 0]), dtype=np.float64).reshape(-1)
    w0, h0 = int(d.get("width", width)), int(d.get("height", height))
    if (w0, h0) != (width, height):  # same camera, rescaled video (e.g. 4K calibration, 1080p recording)
      sx, sy = width / w0, height / h0
      if abs(sx - sy) > 1e-3:
        raise ValueError(f"Calibration is {w0}x{h0} but the video is {width}x{height} (different aspect).")
      K = K.copy()
      K[0, :] *= sx
      K[1, :] *= sy
    return Camera(K, dist, width, height)

  @staticmethod
  def from_hfov(hfov_deg: float, width: int, height: int) -> "Camera":
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]])
    return Camera(K, np.zeros(5), width, height)


class TagPoseEstimator:
  """Detects the tags in a frame and returns the camera-frame poses of the reference tag and the cube."""

  def __init__(self, camera: Camera, cube_mm: float = 75.0, tag_mm: float = 55.0, ref_mm: float = 60.0,
               ref_id: int = REF_ID):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)
    self.cam = camera
    self.cube_m, self.tag_m, self.ref_m = cube_mm / 1e3, tag_mm / 1e3, ref_mm / 1e3
    self.ref_id = ref_id
    self._tag_obj = tag_object_points(self.tag_m)
    self._ref_obj = tag_object_points(self.ref_m)
    self._face_T = {i: face_transform(i, self.cube_m) for i in CUBE_IDS}
    self._face_T_inv = {i: np.linalg.inv(T) for i, T in self._face_T.items()}
    # each face tag's corners in the cube frame, for the joint multi-tag fit
    self._cube_pts = {i: (T[:3, :3] @ self._tag_obj.T).T + T[:3, 3] for i, T in self._face_T.items()}

  def detect(self, gray: np.ndarray) -> dict[int, np.ndarray]:
    corners, ids, _ = self.detector.detectMarkers(gray)
    if ids is None:
      return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.reshape(-1), corners)}

  def _square_solutions(self, obj, img):
    """Both IPPE solutions for a square, best reprojection error first: [(T_cam_tag, err), ...]."""
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, self.cam.K, self.cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    sols = [(_rt_to_T(rvecs[k], tvecs[k]), float(np.asarray(errs).reshape(-1)[k])) for k in range(n)]
    return sorted(sols, key=lambda s: s[1])

  def reference_pose(self, dets: dict[int, np.ndarray]) -> np.ndarray | None:
    if self.ref_id not in dets:
      return None
    return self._square_solutions(self._ref_obj, dets[self.ref_id])[0][0]

  def cube_pose(self, dets: dict[int, np.ndarray], prev_T_cam_cube: np.ndarray | None = None):
    """(T_cam_cube, tag ids used, reprojection rms px) or None. One tag: the IPPE solution, the planar
    ambiguity resolved toward the previous pose when the two fit about equally. Two or more: a joint fit."""
    seen = [i for i in CUBE_IDS if i in dets]
    if not seen:
      return None
    # best single-tag hypothesis (largest tag in the image = most reliable)
    areas = {i: cv2.contourArea(dets[i].astype(np.float32)) for i in seen}
    best = max(seen, key=lambda i: areas[i])
    sols = self._square_solutions(self._tag_obj, dets[best])
    cands = [T @ self._face_T_inv[best] for T, _ in sols]
    T = cands[0]
    if prev_T_cam_cube is not None and len(sols) > 1 and sols[1][1] < 2.0 * max(sols[0][1], 1e-6):
      T = min(cands, key=lambda C: _rot_angle(C[:3, :3], prev_T_cam_cube[:3, :3]))
    if len(seen) > 1:
      obj = np.concatenate([self._cube_pts[i] for i in seen])
      img = np.concatenate([dets[i] for i in seen])
      rvec, tvec = _T_to_rt(T)
      ok, rvec, tvec = cv2.solvePnP(obj, img, self.cam.K, self.cam.dist, rvec.copy(), tvec.copy(),
                                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
      if ok:
        T = _rt_to_T(rvec, tvec)
    obj = np.concatenate([self._cube_pts[i] for i in seen])
    img = np.concatenate([dets[i] for i in seen])
    rvec, tvec = _T_to_rt(T)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, self.cam.K, self.cam.dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return T, seen, rms
