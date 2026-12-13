#!/usr/bin/env python3
"""Live 6D pose of the tagged cube from an Intel RealSense (D405) color stream, at 30 fps.

    uv run --no-project --with-requirements deploy/vision/live/requirements.txt \
      python deploy/vision/live/cube_pose.py --ref-mm 37.3 --track outputs/vision/live/run1.npz

The tag map (cube_tag_map.json) comes from cube_calib.py: the tags are stuck freely and the map says
where they are. Poses are given in the reference-tag frame (id 49 lying flat and face-up next to the
hand, z = up) once it has been seen; before that, or with --frame cam, in the camera frame
(x right, y down, z forward).

Outputs (all optional):
  window     camera view with the cube wire-frame + a panel with the live numbers (--no-gui to skip)
  --log      CSV, one row per frame
  --track    .npz that analyze_run.py turns into yaw rate / drift / tilt / drop (same metrics as eval_yaw.py)
  --pub      ZMQ PUB of one JSON message per frame (see README.md for the fields)
  --save-dets  raw detections, to re-run the estimator offline with --replay
Keys: q/ESC quit, s snapshot, r reset the accumulated rotation angle.
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from cube_model import (
  CUBE_EDGES,
  DEFAULT_REF_M,
  REF_ID,
  cube_vertices,
  detect,
  load_map,
  make_detector,
  square,
  start_color_stream,
  tag_pose_from_corners,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def to_T(R, t):
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = R, np.ravel(t)
  return T


def rt_to_T(rvec, tvec):
  return to_T(cv2.Rodrigues(rvec)[0], tvec)


class CubePoseEstimator:
  def __init__(self, K, dist, tag_map, tag_size, edge, ref_id=REF_ID, ref_size=DEFAULT_REF_M, max_err_px=3.0):
    self.K, self.dist = np.asarray(K, np.float64), np.asarray(dist, np.float64)
    self.obj = {int(i): np.asarray(c, np.float64) for i, c in tag_map.items()}
    self.T_cube_tag = {i: tag_pose_from_corners(c) for i, c in self.obj.items()}
    self.tag_size, self.edge = tag_size, edge
    self.ref_id, self.ref_size = ref_id, ref_size
    self.max_err = max_err_px
    self.detector = make_detector()
    self.prev_T = None  # last cam<-cube pose (single-tag ambiguity resolution)
    self.prev_age = 0  # frames since prev_T was set
    self.max_prev_age = 10
    self.max_jump_deg = 45.0  # per frame, fits that see two or more faces
    self.max_jump_planar_deg = 20.0  # per frame, fits from one face (600 deg/s at 30 fps)
    self.relock_frames = 3
    self.pending_T, self.pending_n = None, 0

  def detect(self, gray):
    return detect(self.detector, gray)

  def _ippe(self, size, img):
    n, rv, tv, errs = cv2.solvePnPGeneric(square(size), img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [(rt_to_T(rv[i], tv[i]), float(np.ravel(errs)[i])) for i in range(n)]

  def _have_prev(self):
    return self.prev_T is not None and self.prev_age <= self.max_prev_age

  def _deg_to(self, T, ref):
    return np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ ref[:3, :3].T).as_rotvec()))

  def _candidates(self, ids, dets):
    """All plausible poses for this tag set: [(T, per_tag_err, rms_err)]."""
    obj = np.concatenate([self.obj[i] for i in ids])
    img = np.concatenate([dets[i] for i in ids])
    seeds = []
    if len(ids) == 1:
      i = ids[0]
      seeds += [T @ np.linalg.inv(self.T_cube_tag[i]) for T, _ in self._ippe(self.tag_size, dets[i])]
    else:
      ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
      if ok:
        seeds.append(rt_to_T(rv, tv))
      # all tags on one face -> planar pose ambiguity: add both IPPE solutions explicitly
      if np.linalg.svd(obj - obj.mean(0), compute_uv=False)[2] < 2e-4:
        n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        seeds += [rt_to_T(rvs[k], tvs[k]) for k in range(n)]
      if self._have_prev():
        seeds.append(self.prev_T)
    out = []
    for T in seeds:
      rv, tv = cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()
      if tv[2, 0] <= 0:
        continue
      rv, tv = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rv, tv)
      proj, _ = cv2.projectPoints(obj, rv, tv, self.K, self.dist)
      per_tag = np.sqrt(((proj.reshape(-1, 4, 2) - img.reshape(-1, 4, 2)) ** 2).sum(-1).mean(-1))
      out.append((rt_to_T(rv, tv), per_tag, float(np.sqrt(np.mean(per_tag**2)))))
    return out

  def _select(self, cands, single):
    """Lowest error, but among near-equal fits (pose ambiguity) take the one closest to the last pose."""
    emin = min(c[2] for c in cands)
    if single and self._have_prev():  # one small tag: the error barely separates the mirror poses
      near = [c for c in cands if c[2] <= self.max_err] or cands
    else:
      near = [c for c in cands if c[2] <= max(1.5 * emin, emin + 0.3)]
    if self._have_prev():
      return min(near, key=lambda c: self._deg_to(c[0], self.prev_T))
    best = min(near, key=lambda c: c[2])
    if any(self._deg_to(c[0], best[0]) > 10 for c in near):
      return None  # cold start and genuinely ambiguous: wait for a better view
    return best

  def estimate(self, dets):
    """Returns dict(T=cam<-cube 4x4, ids, err, rvec, tvec) or None."""
    self.prev_age += 1
    ids = sorted(i for i in dets if i in self.obj)
    while ids:
      cands = self._candidates(ids, dets)
      if not cands:
        return None
      c = self._select(cands, single=len(ids) == 1)
      if c is None:
        return None
      T, per_tag, err = c
      if err <= self.max_err:
        obj = np.concatenate([self.obj[i] for i in ids])
        planar = np.linalg.svd(obj - obj.mean(0), compute_uv=False)[2] < 2e-4  # one face only
        return self._accept(T, ids, err, planar)
      if len(ids) <= 2:
        return None
      ids = [i for k, i in enumerate(ids) if k != int(np.argmax(per_tag))]  # drop worst tag, refit
    return None

  def _accept(self, T, ids, err, planar=False):
    # a > max_jump_deg change in one frame is physically implausible (45 deg @ 30 fps = 1350 deg/s):
    # hold it back until it is confirmed by `relock_frames` consecutive mutually consistent frames.
    # Fits from a single face are weaker (mirror ambiguity), so they get a tighter gate.
    gate = self.max_jump_planar_deg if planar else self.max_jump_deg
    if self._have_prev() and self._deg_to(T, self.prev_T) > gate:
      if self.pending_T is not None and self._deg_to(T, self.pending_T) < 20:
        self.pending_n += 1
      else:
        self.pending_n = 1
      self.pending_T = T
      if self.pending_n < self.relock_frames:
        return None
    self.pending_T, self.pending_n = None, 0
    self.prev_T, self.prev_age = T, 0
    rvec, tvec = cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1)
    return {"T": T, "ids": ids, "err": err, "rvec": rvec, "tvec": tvec}


class RotationTracker:
  """Angular velocity (EMA-smoothed) and accumulated rotation about a fixed axis."""

  def __init__(self, axis=(0, 0, 1), alpha=0.3):
    self.axis, self.alpha = np.asarray(axis, float), alpha
    self.prev_R = self.prev_t = None
    self.omega = np.zeros(3)
    self.accum = 0.0

  def update(self, R, t):
    if self.prev_R is not None and t > self.prev_t:
      dt = t - self.prev_t
      dw = Rotation.from_matrix(R @ self.prev_R.T).as_rotvec()  # spatial frame
      if np.linalg.norm(dw) < np.deg2rad(60):  # ignore jumps (tracking glitches)
        self.accum += float(dw @ self.axis)
        self.omega = (1 - self.alpha) * self.omega + self.alpha * dw / dt
    self.prev_R, self.prev_t = R, t

  def lost(self):
    self.prev_R = None


def draw(img, est, K, dist, edge):
  rvec, tvec = est["rvec"], est["tvec"]
  pts, _ = cv2.projectPoints(cube_vertices(edge), rvec, tvec, K, dist)
  pts = pts.reshape(-1, 2).astype(int)
  for i, j in CUBE_EDGES:
    cv2.line(img, tuple(pts[i]), tuple(pts[j]), (0, 255, 255), 2, cv2.LINE_AA)
  L = edge * 0.8  # own axis drawing (cv2.drawFrameAxes spams warnings near the image border)
  ax, _ = cv2.projectPoints(np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], float), rvec, tvec, K, dist)
  ax = ax.reshape(-1, 2).astype(int)
  for k, col in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):  # x red, y green, z blue (BGR)
    cv2.line(img, tuple(ax[0]), tuple(ax[k]), col, 3, cv2.LINE_AA)


PANEL_W = 460


def panel(height, info, ref=None):
  """Side panel with the live pose numbers. info: dict (see Session.step) or None before the first pose."""
  pn = np.full((height, PANEL_W, 3), 30, np.uint8)
  if ref is not None:
    txt = "reference: locked" if ref.T is not None else f"reference: {len(ref.samples)}/{ref.n} views"
    cv2.putText(
      pn,
      txt,
      (18, height - 18),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.55,
      (0, 220, 0) if ref.T is not None else (0, 165, 255),
      1,
      cv2.LINE_AA,
    )
  F = cv2.FONT_HERSHEY_SIMPLEX
  y = [0]

  def line(txt, scale=0.75, color=(235, 235, 235), thick=2, dy=34):
    y[0] += dy
    cv2.putText(pn, txt, (18, y[0]), F, scale, color, thick, cv2.LINE_AA)

  def head(txt):
    y[0] += 14
    line(txt, 0.6, (120, 200, 255), 1, 30)

  if info is None:
    line("waiting for cube...", 0.8, (0, 165, 255))
    return pn
  lost = info["lost"]
  val = (140, 140, 140) if lost else (235, 235, 235)
  line("CUBE LOST (last pose)" if lost else "TRACKING", 0.85, (0, 0, 255) if lost else (0, 220, 0), 2, 40)
  line(f"{info['fps']:4.1f} fps   frame: {info['frame']}", 0.6, (200, 200, 200), 1, 30)
  head("POSITION  [mm]")
  for n, v in zip("xyz", info["p"] * 1000):
    line(f"{n} = {v:+8.1f}", 0.85, val)
  head("ORIENTATION  roll / pitch / yaw [deg]")
  r, pt, yw = info["euler"]
  line(f"{r:+7.1f}  {pt:+7.1f}  {yw:+7.1f}", 0.85, val)
  q = info["q"]
  line(f"quat wxyz  {q[3]:+.3f} {q[0]:+.3f} {q[1]:+.3f} {q[2]:+.3f}", 0.58, val, 1, 30)
  head("ANGULAR VELOCITY  [deg/s]")
  w = np.degrees(info["w"])
  line(f"{w[0]:+6.0f} {w[1]:+6.0f} {w[2]:+6.0f}   |w| {np.linalg.norm(w):4.0f}", 0.7, val)
  head(f"ROTATION ABOUT {info['frame']} Z  (r = reset)")
  line(f"{np.degrees(info['accum']):+8.1f} deg   {info['accum'] / (2 * np.pi):+.2f} turns", 0.8, val)
  head("DETECTION")
  line(f"tags: {info['ids']}", 0.55, (200, 200, 200), 1, 28)
  line(f"reprojection error: {info['err']:.2f} px", 0.55, (200, 200, 200), 1, 26)
  return pn


class RefLock:
  """Pose of the static reference tag: robust average of its first `n` good detections, then frozen."""

  def __init__(self, n=30, live=False):
    self.n, self.live = n, live
    self.samples, self.T = [], None

  def add(self, T):
    if T is None or (self.T is not None and not self.live):
      return
    self.samples.append(T)
    if self.live:
      self.samples = self.samples[-self.n :]
    if len(self.samples) >= self.n:
      Rs = Rotation.from_matrix(np.array([x[:3, :3] for x in self.samples]))
      # medoid + inliers within 5 deg (drops the occasional mirrored IPPE solution)
      d = np.array([(Rs * Rs[i].inv()).magnitude() for i in range(len(Rs))])
      m = int(np.argmin(np.median(d, axis=1)))
      inl = d[m] < np.radians(5)
      self.T = to_T(Rs[inl].mean().as_matrix(), np.mean([x[:3, 3] for x, k in zip(self.samples, inl) if k], 0))


def ref_detection(est, dets):
  """Single-frame pose of the reference tag (lowest-error IPPE solution) or None."""
  if est.ref_id is None or est.ref_id not in dets:
    return None
  T, err = min(est._ippe(est.ref_size, dets[est.ref_id]), key=lambda s: s[1])
  return T if err < 1.5 else None


class Session:
  """Per-frame processing shared by the live camera loop and --replay."""

  def __init__(self, est, frame_mode="auto", ref_live=False, log=None, track=None, pub=None):
    self.est, self.frame_mode = est, frame_mode
    self.ref = RefLock(live=ref_live)
    self.tracker = RotationTracker()
    self.frame = None
    self.info = None
    self.track_path = track
    self.trk = {"t": [], "cube": [], "ntags": [], "rms": [], "ref": []}
    self.logf = self.writer = None
    if log:
      os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
      self.logf = open(log, "w", newline="")
      self.writer = csv.writer(self.logf)
      self.writer.writerow(
        [
          "wall_t",
          "valid",
          "frame",
          "x",
          "y",
          "z",
          "qw",
          "qx",
          "qy",
          "qz",
          "wx",
          "wy",
          "wz",
          "accum_rad",
          "ntags",
          "reproj_px",
        ]
      )
    self.pub = None
    if pub:
      import zmq

      self.pub = zmq.Context.instance().socket(zmq.PUB)
      self.pub.setsockopt(zmq.LINGER, 0)
      self.pub.setsockopt(zmq.SNDHWM, 50)
      self.pub.bind(pub)
      print(f"publishing cube pose on {pub}", flush=True)

  def step(self, wall_t, dets, fps=0.0):
    est = self.est
    T_ref_det = ref_detection(est, dets)
    self.ref.add(T_ref_det)
    res = est.estimate(dets)
    want = (
      "cam"
      if self.frame_mode == "cam"
      else ("ref" if self.ref.T is not None else ("cam" if self.frame_mode == "auto" else None))
    )
    if want != self.frame:  # frame switch (e.g. reference just locked): restart the rotation integration
      self.tracker = RotationTracker()
      self.frame = want
    T = None
    if res is not None and want is not None:
      T = res["T"] if want == "cam" else np.linalg.inv(self.ref.T) @ res["T"]
    # analysis track: always camera frame + the reference pose, as eval_yaw.analyze() expects
    self.trk["t"].append(wall_t)
    self.trk["cube"].append(None if res is None else res["T"])
    self.trk["ntags"].append(0 if res is None else len(res["ids"]))
    self.trk["rms"].append(np.nan if res is None else res["err"])
    self.trk["ref"].append(self.ref.T if self.ref.T is not None else T_ref_det)
    msg = {"t": wall_t, "valid": T is not None, "frame": want}
    if T is not None:
      self.tracker.update(T[:3, :3], wall_t)
      q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x y z w
      p, w = T[:3, 3], self.tracker.omega.copy()
      self.info = {
        "lost": False,
        "fps": fps,
        "frame": want,
        "p": p,
        "q": q,
        "w": w,
        "euler": Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True),
        "accum": self.tracker.accum,
        "ids": res["ids"],
        "err": res["err"],
      }
      msg.update(
        pos=p.tolist(),
        quat_wxyz=[q[3], *q[:3]],
        omega=w.tolist(),
        yaw_accum=self.tracker.accum,
        tags=res["ids"],
        reproj_px=res["err"],
      )
      if self.writer:
        self.writer.writerow(
          [f"{wall_t:.4f}", 1, want, *p, q[3], *q[:3], *w, self.tracker.accum, len(res["ids"]), f"{res['err']:.3f}"]
        )
    else:
      self.tracker.lost()
      if self.info is not None:
        self.info.update(lost=True, fps=fps)
      if self.writer:
        self.writer.writerow([f"{wall_t:.4f}", 0, want] + [""] * 13)
    if self.pub is not None:
      import zmq

      try:
        self.pub.send_json(msg, flags=zmq.NOBLOCK)
      except zmq.Again:
        pass
    return res

  def close(self):
    if self.logf:
      self.logf.close()
    if self.track_path and self.trk["t"]:
      os.makedirs(os.path.dirname(os.path.abspath(self.track_path)), exist_ok=True)

      def stack(xs):
        return np.array([np.full((4, 4), np.nan) if x is None else x for x in xs])

      np.savez_compressed(
        self.track_path,
        t=np.array(self.trk["t"]),
        cube=stack(self.trk["cube"]),
        ref=stack(self.trk["ref"]),
        ntags=np.array(self.trk["ntags"]),
        rms=np.array(self.trk["rms"]),
        T_cam_ref=self.ref.T if self.ref.T is not None else np.full((4, 4), np.nan),
      )
      print(f"wrote {self.track_path} ({len(self.trk['t'])} frames)", flush=True)


def replay(a, tag_map, tag_size, edge):
  """Offline: run the estimator on saved detections (--save-dets) and print tracking statistics."""
  z = np.load(a.replay, allow_pickle=True)
  est = CubePoseEstimator(z["K"], z["dist"], tag_map, tag_size, edge, a.ref_id, a.ref_mm / 1000)
  ses = Session(est, a.frame, a.ref_live, a.log, a.track)
  Ts, ts, ntags = [], [], []
  for t, d in zip(z["t"], z["frames"]):
    r = ses.step(float(t), d)
    if r is not None:
      Ts.append(r["T"]), ts.append(t), ntags.append(len(r["ids"]))
  ses.close()
  if len(Ts) < 2:
    raise SystemExit("cube tracked in fewer than 2 frames")
  ts = np.array(ts)
  R = Rotation.from_matrix(np.array([T[:3, :3] for T in Ts]))
  steps = np.degrees((R[1:] * R[:-1].inv()).magnitude())
  cons = np.diff(ts) < 0.05  # consecutive frames at 30 fps
  print(
    f"frames {len(z['t'])}, pose output {len(Ts)} ({100 * len(Ts) / len(z['t']):.1f}%), "
    f"1-tag {100 * np.mean(np.array(ntags) == 1):.0f}%"
  )
  if cons.any():
    print(
      f"consecutive-frame rotation step: median {np.median(steps[cons]):.2f} deg, "
      f"p99 {np.percentile(steps[cons], 99):.1f}, >20 deg: {int(np.sum(steps[cons] > 20))}"
    )


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--map", default=os.path.join(HERE, "cube_tag_map.json"), help="tag map from cube_calib.py")
  ap.add_argument("--ref-id", type=int, default=REF_ID)
  ap.add_argument(
    "--ref-mm",
    type=float,
    default=DEFAULT_REF_M * 1000,
    help="printed size of the reference tag's black square (measure it!)",
  )
  ap.add_argument(
    "--frame",
    choices=["auto", "ref", "cam"],
    default="auto",
    help="auto: reference frame once the reference tag is locked, camera frame before",
  )
  ap.add_argument("--ref-live", action="store_true", help="keep updating the reference pose (moving camera)")
  ap.add_argument("--width", type=int, default=1280)
  ap.add_argument("--height", type=int, default=720)
  ap.add_argument("--fps", type=int, default=30)
  ap.add_argument("--log", default=None, help="CSV output, one row per frame")
  ap.add_argument("--track", default=None, help=".npz for analyze_run.py")
  ap.add_argument("--pub", default=None, help="ZMQ PUB endpoint, e.g. tcp://*:5557")
  ap.add_argument("--no-gui", action="store_true")
  ap.add_argument("--save-dets", default=None, help="save raw tag detections (npz) for offline --replay")
  ap.add_argument("--replay", default=None, help="run the estimator on a --save-dets file, no camera")
  a = ap.parse_args()
  if not os.path.exists(a.map):
    raise SystemExit(f"tag map {a.map} not found - run cube_calib.py first")
  tag_map, edge, tag_size, _ = load_map(a.map)
  print(
    f"loaded {len(tag_map)} tags from {a.map} (tag {tag_size * 1000:.2f} mm, cube {edge * 1000:.0f} mm)", flush=True
  )
  if a.replay:
    return replay(a, tag_map, tag_size, edge)

  pipe, K, dist = start_color_stream(a.width, a.height, a.fps)
  print(f"color {a.width}x{a.height} fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} dist={dist.round(4)}", flush=True)
  est = CubePoseEstimator(K, dist, tag_map, tag_size, edge, a.ref_id, a.ref_mm / 1000)
  ses = Session(est, a.frame, a.ref_live, a.log, a.track, a.pub)
  win = "Cube pose (q quit, s save, r reset angle)"
  if not a.no_gui:
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(a.width, 1280) + PANEL_W, min(a.height, 720))
  t_last, fps = time.time(), 0.0
  saved = []
  try:
    while True:
      c = pipe.wait_for_frames().get_color_frame()
      if not c:
        continue
      wall_t = time.time()  # same clock as policy_server.py --record ("t"), for syncing
      img = np.asanyarray(c.get_data()).copy()
      dets = est.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
      if a.save_dets:
        saved.append((wall_t, dets))
      fps = 0.9 * fps + 0.1 / max(wall_t - t_last, 1e-6)
      t_last = wall_t
      res = ses.step(wall_t, dets, fps)
      if a.no_gui:
        continue
      if res is not None:
        draw(img, res, K, dist, est.edge)
      if est.ref_id in dets:
        cv2.aruco.drawDetectedMarkers(
          img, [dets[est.ref_id].reshape(1, 4, 2).astype(np.float32)], np.array([[est.ref_id]]), (255, 0, 255)
        )
      img = np.hstack([img, panel(img.shape[0], ses.info, ses.ref)])
      cv2.imshow(win, img)
      k = cv2.waitKey(1) & 0xFF
      try:
        closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
      except cv2.error:
        closed = True
      if k in (ord("q"), 27) or closed:
        break
      if k == ord("s"):
        fn = time.strftime("cube_pose_%Y%m%d_%H%M%S.png")
        cv2.imwrite(fn, img)
        print("saved", fn, flush=True)
      if k == ord("r"):
        ses.tracker.accum = 0.0
  except KeyboardInterrupt:
    pass
  finally:
    pipe.stop()
    ses.close()
    if a.save_dets:
      np.savez(
        a.save_dets,
        K=K,
        dist=dist,
        t=np.array([x[0] for x in saved]),
        frames=np.array([x[1] for x in saved], dtype=object),
      )
      print(f"saved {len(saved)} frames of detections to {a.save_dets}", flush=True)
    cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
