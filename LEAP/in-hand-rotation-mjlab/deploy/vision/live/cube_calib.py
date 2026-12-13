#!/usr/bin/env python3
"""Measure where the hand-placed tags sit on the cube (marker-map calibration).

1) Record: slowly turn the cube in front of the camera so that every face and every edge between
   faces is seen (1-2 min). Frames with >= 2 tags are stored. Press q when the window says every
   tag has >= 20 views; the solve runs next (about 1 min).
       uv run --no-project --with-requirements deploy/vision/live/requirements.txt \
         python deploy/vision/live/cube_calib.py record --edge-mm 60
2) Solve again from an existing recording (e.g. with other options):
       ... python deploy/vision/live/cube_calib.py solve outputs/vision/live/calib_frames.npz --edge-mm 60

Solve = pairwise tag poses -> spanning-tree initialisation -> bundle adjustment (all tag poses and
all frame poses, robust reprojection loss) -> faces found by clustering the tag normals -> cube axes
and centre from the face planes -> tag corners written in the cube frame (cube_tag_map.json, next to
this file by default, where cube_pose.py looks for it).

The scale comes from the known cube edge (--edge-mm): printers often shrink the sheet a little, so
the printed tag size is inferred instead of trusted (--no-auto-scale to use --tag-mm as given).
"""

import argparse
import os
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from cube_model import (
  DEFAULT_CUBE_EDGE_M,
  DEFAULT_TAG_M,
  REF_ID,
  detect,
  make_detector,
  save_map,
  square,
  start_color_stream,
)


# ----------------------------------------------------------------------------- geometry utils
def to_T(R, t):
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = R, np.ravel(t)
  return T


def inv(T):
  Ti = np.eye(4)
  Ti[:3, :3] = T[:3, :3].T
  Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
  return Ti


def T_to_vec(T):
  return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def vec_to_T(v):
  return to_T(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:])


def rot_angle(R):
  return np.linalg.norm(Rotation.from_matrix(R).as_rotvec())


def project(P, K, dist):
  """Vectorised pinhole + Brown-Conrady (k1 k2 p1 p2 k3) projection of Nx3 camera-frame points."""
  x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
  k1, k2, p1, p2, k3 = dist
  r2 = x * x + y * y
  rad = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
  xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
  yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
  return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], 1)


# ----------------------------------------------------------------------------- solver
def ippe(corners, K, dist, tag):
  n, rv, tv, err = cv2.solvePnPGeneric(square(tag), corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
  sols = sorted([(float(np.ravel(err)[i]), to_T(cv2.Rodrigues(rv[i])[0], tv[i])) for i in range(n)], key=lambda s: s[0])
  return sols


def robust_mean_T(Ts, rot_tol=np.deg2rad(8), trans_tol=0.004):
  """Medoid-based robust average of a list of 4x4 poses. Returns (T, n_inliers)."""
  Rs = np.array([T[:3, :3] for T in Ts])
  ts = np.array([T[:3, 3] for T in Ts])
  if len(Ts) > 150:
    idx = np.random.default_rng(0).choice(len(Ts), 150, replace=False)
  else:
    idx = np.arange(len(Ts))
  best, best_score = 0, -1
  for i in idx:
    ang = np.array([rot_angle(Rs[i].T @ R) for R in Rs])
    score = np.sum((ang < rot_tol) & (np.linalg.norm(ts - ts[i], axis=1) < trans_tol))
    if score > best_score:
      best, best_score = i, score
  ang = np.array([rot_angle(Rs[best].T @ R) for R in Rs])
  inl = (ang < rot_tol) & (np.linalg.norm(ts - ts[best], axis=1) < trans_tol)
  R_mean = Rotation.from_matrix(Rs[inl]).mean().as_matrix()
  return to_T(R_mean, ts[inl].mean(0)), int(inl.sum())


def init_map(frames, K, dist, tag):
  """Initial tag poses (in the frame of the most observed tag) from pairwise relative poses."""
  single = []
  for dets in frames:
    poses = {}
    for i, c in dets.items():
      sols = ippe(c, K, dist, tag)
      # keep only unambiguous single-tag poses for the initialisation
      if len(sols) == 1 or sols[0][0] < 0.5 * sols[1][0]:
        poses[i] = sols[0][1]
    single.append(poses)
  pairs = {}
  for poses in single:
    ids = sorted(poses)
    for a in range(len(ids)):
      for b in range(a + 1, len(ids)):
        i, j = ids[a], ids[b]
        pairs.setdefault((i, j), []).append(inv(poses[i]) @ poses[j])
  edges = {}
  for (i, j), Ts in pairs.items():
    if len(Ts) >= 3:
      T, n = robust_mean_T(Ts)
      if n >= 3:
        edges[(i, j)] = (T, n)
  counts = {}
  for dets in frames:
    for i in dets:
      counts[i] = counts.get(i, 0) + 1
  root = max(counts, key=counts.get)
  # maximum spanning tree (Prim) on inlier counts
  T_root = {root: np.eye(4)}
  while True:
    best = None
    for (i, j), (T, n) in edges.items():
      if (i in T_root) != (j in T_root) and (best is None or n > best[2]):
        best = (i, j, n, T)
    if best is None:
      break
    i, j, _, T = best
    if i in T_root:
      T_root[j] = T_root[i] @ T
    else:
      T_root[i] = T_root[j] @ inv(T)
  return T_root, root


def bundle_adjust(frames, K, dist, tag, T_tags, root, iters=2, verbose=True):
  ids = sorted(T_tags)
  free = [i for i in ids if i != root]
  col = {i: k for k, i in enumerate(free)}
  sq = square(tag)
  # initial frame poses from all known tags
  obs, frame_T = [], []
  for dets in frames:
    known = [i for i in dets if i in T_tags]
    if len(known) < 2:
      continue
    obj = np.concatenate([(T_tags[i][:3, :3] @ sq.T).T + T_tags[i][:3, 3] for i in known])
    img = np.concatenate([dets[i] for i in known])
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
      continue
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rv, tv)
    f = len(frame_T)
    frame_T.append(to_T(cv2.Rodrigues(rv)[0], tv))
    for i in known:
      obs.append((f, i, dets[i]))
  n_f, n_t = len(frame_T), len(free)

  for it in range(iters):
    fi = np.array([o[0] for o in obs])
    ti = [o[1] for o in obs]
    tk = np.array([col[i] if i != root else n_t for i in ti])  # root -> extra identity slot
    uv = np.concatenate([o[2] for o in obs])

    def residual(x):
      tv = np.vstack([x[: 6 * n_t].reshape(n_t, 6), np.zeros((1, 6))])
      fr = x[6 * n_t :].reshape(n_f, 6)
      R_t = Rotation.from_rotvec(tv[:, :3]).as_matrix()
      R_f = Rotation.from_rotvec(fr[:, :3]).as_matrix()
      Rc = R_f[fi] @ R_t[tk]
      tc = np.einsum("nij,nj->ni", R_f[fi], tv[tk, 3:]) + fr[fi, 3:]
      P = np.einsum("nij,kj->nki", Rc, sq) + tc[:, None, :]
      return (project(P.reshape(-1, 3), K, dist) - uv).ravel()

    S = lil_matrix((len(obs) * 8, 6 * (n_t + n_f)), dtype=int)
    for k, (f, i) in enumerate(zip(fi, ti)):
      rows = slice(8 * k, 8 * k + 8)
      S[rows, 6 * n_t + 6 * f : 6 * n_t + 6 * f + 6] = 1
      if i != root:
        S[rows, 6 * col[i] : 6 * col[i] + 6] = 1
    x0 = np.r_[
      np.concatenate([T_to_vec(T_tags[i]) for i in free]) if free else np.zeros(0),
      np.concatenate([T_to_vec(T) for T in frame_T]),
    ]
    sol = least_squares(residual, x0, jac_sparsity=S, loss="huber", f_scale=1.0, x_scale="jac", max_nfev=200, verbose=0)
    r = sol.fun.reshape(-1, 4, 2)
    per_obs = np.sqrt((r**2).sum(-1).mean(-1))
    if verbose:
      print(
        f"  BA pass {it + 1}: {len(obs)} tag observations, {n_f} frames, "
        f"RMS {np.sqrt(np.mean(per_obs**2)):.3f} px, median {np.median(per_obs):.3f} px"
      )
    T_tags = {root: np.eye(4)}
    for i in free:
      T_tags[i] = vec_to_T(sol.x[6 * col[i] : 6 * col[i] + 6])
    frame_T = [vec_to_T(v) for v in sol.x[6 * n_t :].reshape(n_f, 6)]
    if it < iters - 1:
      thr = max(3 * np.median(per_obs), 1.5)
      obs = [o for o, e in zip(obs, per_obs) if e < thr]
  return T_tags, float(np.sqrt(np.mean(per_obs**2))), {i: int(sum(1 for o in obs if o[1] == i)) for i in ids}


def cube_frame_from_tags(T_tags, tag, edge, angle_tol_deg=25):
  """Cluster tag normals into faces; return (T_map_cube, report)."""
  ids = sorted(T_tags)
  normals = {i: T_tags[i][:3, 2] for i in ids}
  clusters = []  # list of lists of ids
  for i in ids:
    for c in clusters:
      m = np.mean([normals[j] for j in c], 0)
      if np.degrees(np.arccos(np.clip(normals[i] @ m / np.linalg.norm(m), -1, 1))) < angle_tol_deg:
        c.append(i)
        break
    else:
      clusters.append([i])
  cn = [np.mean([normals[j] for j in c], 0) for c in clusters]
  cn = [n / np.linalg.norm(n) for n in cn]
  w = np.array([len(c) for c in clusters], float)
  if len(clusters) > 6:
    raise RuntimeError(f"found {len(clusters)} face clusters (>6): some tags are not flat on a face")
  # initial axes: biggest cluster, then the most perpendicular one
  order = np.argsort(-w)
  a1 = cn[order[0]]
  others = [k for k in order[1:] if abs(cn[k] @ a1) < 0.5]
  if not others:
    raise RuntimeError("tags found on only one face direction; need at least two adjacent faces")
  a2 = cn[others[0]] - (cn[others[0]] @ a1) * a1
  a2 /= np.linalg.norm(a2)
  R = np.stack([a1, a2, np.cross(a1, a2)], 1)
  for _ in range(10):
    assign = []
    for n in cn:
      d = R.T @ n
      k = int(np.argmax(np.abs(d)))
      assign.append((k, np.sign(d[k])))
    H = sum(wk * np.outer(n, s * np.eye(3)[k]) for wk, n, (k, s) in zip(w, cn, assign))
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
  face_keys = [(k, s) for k, s in assign]
  if len(set(face_keys)) != len(face_keys):
    raise RuntimeError("two tag groups map to the same cube face - check that tags are flat")
  face_err = [np.degrees(np.arccos(np.clip(abs((R.T @ n)[k]), -1, 1))) for n, (k, _) in zip(cn, assign)]
  # centre from face planes
  center_c = np.zeros(3)
  edges_meas = {}
  for k in range(3):
    d = {}
    for c, (kk, s) in zip(clusters, assign):
      if kk == k:
        pts = np.concatenate([(T_tags[j][:3, :3] @ square(tag).T).T + T_tags[j][:3, 3] for j in c])
        d[s] = float(np.mean(pts @ R[:, k]))
    if 1.0 in d and -1.0 in d:
      center_c[k] = (d[1.0] + d[-1.0]) / 2
      edges_meas["xyz"[k]] = d[1.0] - d[-1.0]
    elif 1.0 in d:
      center_c[k] = d[1.0] - edge / 2
    elif -1.0 in d:
      center_c[k] = d[-1.0] + edge / 2
    else:
      raise RuntimeError(f"no tags on either face of cube axis {'xyz'[k]}")
  T_map_cube = to_T(R, R @ center_c)
  faces = {f"{'+' if s > 0 else '-'}{'XYZ'[k]}": sorted(c) for c, (k, s) in zip(clusters, assign)}
  plane_dev = {}  # how far each tag's corners sit from its face plane
  for c, (k, s) in zip(clusters, assign):
    h = {j: ((T_tags[j][:3, :3] @ square(tag).T).T + T_tags[j][:3, 3]) @ R[:, k] for j in c}
    d = np.mean(np.concatenate(list(h.values())))
    for j in c:
      plane_dev[j] = float(np.max(np.abs(h[j] - d)))
  return T_map_cube, {
    "faces": faces,
    "face_normal_err_deg": [round(e, 2) for e in face_err],
    "edge_measured_mm": {a: round(v * 1000, 2) for a, v in edges_meas.items()},
    "max_off_plane_mm": round(max(plane_dev.values()) * 1000, 2),
  }


def solve(frames, K, dist, tag=DEFAULT_TAG_M, edge=DEFAULT_CUBE_EDGE_M, verbose=True):
  frames = [{i: c for i, c in d.items() if i != REF_ID} for d in frames]  # any id except the reference
  frames = [d for d in frames if len(d) >= 2]
  if verbose:
    print(f"{len(frames)} frames with >= 2 cube tags")
  if len(frames) > 400:  # keep the BA fast: uniform subsample
    frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 400).astype(int)]
  T_init, root = init_map(frames, K, dist, tag)
  seen = sorted({i for d in frames for i in d})
  missing = [i for i in seen if i not in T_init]
  if verbose:
    print(f"init: {len(T_init)} tags connected (root id {root}); not connected: {missing}")
  T_tags, rms, n_obs = bundle_adjust(frames, K, dist, tag, T_init, root, verbose=verbose)
  T_map_cube, rep = cube_frame_from_tags(T_tags, tag, edge)
  T_cube_map = inv(T_map_cube)
  tag_map = {}
  for i, T in T_tags.items():
    Tc = T_cube_map @ T
    tag_map[i] = square(tag) @ Tc[:3, :3].T + Tc[:3, 3]
  rep.update({"rms_px": round(rms, 3), "n_obs": n_obs, "not_connected": missing})
  return tag_map, rep


# ----------------------------------------------------------------------------- record (camera)
def record(out, width, height, fps, min_dt=0.1):
  pipe, K, dist = start_color_stream(width, height, fps)
  det = make_detector()
  frames, counts, pairs = [], {}, set()
  win = "cube calib - turn the cube slowly (q = finish)"
  cv2.namedWindow(win, cv2.WINDOW_NORMAL)
  cv2.resizeWindow(win, min(width, 1280), min(height, 720))
  t_last = 0
  try:
    while True:
      c = pipe.wait_for_frames().get_color_frame()
      if not c:
        continue
      img = np.asanyarray(c.get_data()).copy()
      d = {i: v for i, v in detect(det, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).items() if i != REF_ID}
      now = time.time()
      if len(d) >= 2 and now - t_last > min_dt:
        frames.append(d)
        t_last = now
        for i in d:
          counts[i] = counts.get(i, 0) + 1
        ids = sorted(d)
        pairs.update((ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids)))
      for i, v in d.items():
        cv2.polylines(img, [v.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(img, str(i), tuple(v.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
      seen = sorted(counts)
      weak = [i for i in seen if counts[i] < 20]
      lines = [
        f"saved frames {len(frames)} | tags seen {len(seen)} | tag pairs {len(pairs)}",
        f"need more views (<20): {weak}" if weak else "all seen tags have >= 20 views",
        f"seen ids: {seen}",
        "turn slowly; show every face + every edge between faces; q = finish",
      ]
      for k, s in enumerate(lines):
        y = 25 + 24 * k
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
      cv2.imshow(win, img)
      k = cv2.waitKey(1) & 0xFF
      try:
        closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
      except cv2.error:
        closed = True
      if k in (ord("q"), 27) or closed:
        break
  finally:
    pipe.stop()
    cv2.destroyAllWindows()
  os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
  np.savez(out, K=K, dist=dist, frames=np.array(frames, dtype=object))
  print(f"saved {len(frames)} frames to {out}")
  return out


def load_frames(path):
  z = np.load(path, allow_pickle=True)
  return list(z["frames"]), z["K"], z["dist"]


def run_solve(npz, edge_mm, tag_mm, map_path, auto_scale=True, paper_mm=0.1):
  frames, K, dist = load_frames(npz)
  tag_map, rep = solve(frames, K, dist, tag_mm / 1000, edge_mm / 1000)
  tag_m = tag_mm / 1000
  meas = rep["edge_measured_mm"]
  print("faces (tag ids):", rep["faces"])
  print("face normal error vs. perfect cube (deg):", rep["face_normal_err_deg"])
  print("measured edge (mm):", meas, f"(nominal {edge_mm}, assuming tag {tag_mm} mm)")
  if auto_scale and meas:
    # the cube edge is known; printed tags are often scaled by the printer -> fix the scale from the edge
    k = (edge_mm + 2 * paper_mm) / float(np.mean(list(meas.values())))
    tag_map = {i: c * k for i, c in tag_map.items()}
    tag_m *= k
    rep["scale_correction"] = round(k, 4)
    rep["edge_measured_mm"] = {a: round(v * k, 2) for a, v in meas.items()}
    print(
      f"auto scale: x{k:.4f} -> inferred printed tag size {tag_m * 1000:.2f} mm (edge now {rep['edge_measured_mm']})"
    )
  elif auto_scale:
    print("WARNING no pair of opposite faces has tags: cannot check the scale (using --tag-mm as given)")
  print("max tag off-plane (mm):", rep["max_off_plane_mm"], "| final RMS (px):", rep["rms_px"])
  if rep["not_connected"]:
    print("WARNING tags not connected to the map:", rep["not_connected"])
  save_map(map_path, tag_map, edge_mm / 1000, tag_m, meta=rep)
  print(f"wrote {map_path} with {len(tag_map)} tags: {sorted(tag_map)}")


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)
  r = sub.add_parser("record")
  r.add_argument("--out", default="outputs/vision/live/calib_frames.npz")
  r.add_argument("--width", type=int, default=1280)
  r.add_argument("--height", type=int, default=720)
  r.add_argument("--fps", type=int, default=30)
  r.add_argument("--no-solve", action="store_true")
  for p in (r, sub.add_parser("solve")):
    p.add_argument("--edge-mm", type=float, default=DEFAULT_CUBE_EDGE_M * 1000)
    p.add_argument("--tag-mm", type=float, default=DEFAULT_TAG_M * 1000)
    p.add_argument("--map", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cube_tag_map.json"))
    p.add_argument("--no-auto-scale", action="store_true", help="trust --tag-mm instead of the cube edge")
  sub.choices["solve"].add_argument("npz")
  a = ap.parse_args()
  if a.cmd == "record":
    npz = record(a.out, a.width, a.height, a.fps)
    if not a.no_solve:
      run_solve(npz, a.edge_mm, a.tag_mm, a.map, not a.no_auto_scale)
  else:
    run_solve(a.npz, a.edge_mm, a.tag_mm, a.map, not a.no_auto_scale)


if __name__ == "__main__":
  main()
