"""Experiment 05: one thumbnail per real-hand gesture target (RealGestures.goal), for the gesture GUI.
Matplotlib render of the dex-urdf visual meshes at the target pose, palm side, simple Lambert shading.
Output: assets/inspire_hand/gesture_thumbs/<gesture>.png (+ index.json with the servo targets in degrees).

Usage (VM): python scripts/real/render_gesture_thumbs.py
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from inspire_dynamics.urdf_kin import URDFKin
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics.real_hand import ServoMap, DEFAULT_MAP
from inspire_dynamics.gestures_real import RealGestures

out = ROOT / "assets/inspire_hand/gesture_thumbs"; out.mkdir(parents=True, exist_ok=True)
K = URDFKin(); kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
G = RealGestures(kin, np.maximum(kin.lo.numpy(), plo), np.minimum(kin.hi.numpy(), phi))
meshes = K.visual_meshes()
light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
base_col = {True: np.array([0.55, 0.60, 0.68]), False: np.array([0.86, 0.88, 0.91])}


def render(a, path):
    X = K.fk(dict(zip(G.order, a)))
    fig = plt.figure(figsize=(3.2, 3.6), dpi=110); ax = fig.add_subplot(111, projection="3d")
    allv = []
    for link, parts in meshes.items():
        M = X[link]
        for m in parts:
            V = (np.asarray(m.vertices) @ M[:3, :3].T) + M[:3, 3]; F = np.asarray(m.faces)
            tri = V[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            shade = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
            col = base_col[link == "hand_base_link"][None] * shade[:, None]
            ax.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(col, 0, 1), edgecolors="none")); allv.append(V)
    V = np.concatenate(allv); c = (V.max(0) + V.min(0)) / 2; r = (V.max(0) - V.min(0)).max() / 2 * 0.62
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=15, azim=-55); ax.set_box_aspect((1, 1, 1)); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(path, transparent=False, facecolor="white", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    from PIL import Image
    im = Image.open(path).convert("RGB"); bg = Image.new("RGB", im.size, (255, 255, 255))
    from PIL import ImageChops
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox; pad = 8; im = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)))
    im.thumbnail((200, 220)); canvas = Image.new("RGB", (200, 220), (255, 255, 255)); canvas.paste(im, ((200 - im.width) // 2, (220 - im.height) // 2)); canvas.save(path)


index = {}
for g in G.names:
    render(G.goal[g], out / f"{g}.png")
    index[g] = dict(target_deg=np.degrees(G.goal[g]).round(1).tolist(), thumb_scaled=G.scaled.get(g))
    print("rendered", g, flush=True)
json.dump(dict(servo_order=G.order, thumb_margin_mm=G.tm * 1000, gestures=index), open(out / "index.json", "w"), indent=1)
print("THUMBS_COMPLETE", out)
