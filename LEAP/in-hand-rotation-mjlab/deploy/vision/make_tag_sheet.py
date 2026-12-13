"""Print-ready PDF of the cube's six face tags and the reference tag (tag36h11), at exact size.

  uv run --with opencv-python-headless python deploy/vision/make_tag_sheet.py --out outputs/vision/cube_tags.pdf

Print at 100% / "actual size" (no fit-to-page), then check the 50 mm scale bar with a ruler. Cut
each face tag along its grey square (the cube face, --cube-mm) and stick it centred on the face
the label names, with the tag's top edge (the arrow) as labelled. Glue the reference tag flat and
face-up on a horizontal surface next to the hand (the mount base), where it stays in view.
"""

from __future__ import annotations

import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from cube_tags import CUBE_IDS, DICTIONARY, FACE_NAMES, FACE_UP_HINT, REF_ID  # noqa: E402

A4 = (210.0, 297.0)


def _tag_img(tag_id: int):
  d = cv2.aruco.getPredefinedDictionary(DICTIONARY)
  return cv2.aruco.generateImageMarker(d, tag_id, 8 * 60, borderBits=1)  # black square, edge to edge


def _page():
  fig = plt.figure(figsize=(A4[0] / 25.4, A4[1] / 25.4))
  ax = fig.add_axes([0, 0, 1, 1])
  ax.set_xlim(0, A4[0])
  ax.set_ylim(0, A4[1])
  ax.set_aspect("equal")
  ax.axis("off")
  return fig, ax


def _draw_tag(ax, tag_id, cx, cy, cell_mm, tag_mm, title, hint):
  h = cell_mm / 2
  ax.add_patch(plt.Rectangle((cx - h, cy - h), cell_mm, cell_mm, fill=False, ec="0.6", lw=0.4, ls="--"))
  t = tag_mm / 2
  ax.imshow(_tag_img(tag_id), cmap="gray", vmin=0, vmax=255, interpolation="nearest",
            extent=(cx - t, cx + t, cy - t, cy + t))
  m = (cell_mm - tag_mm) / 2  # white margin between the tag and the cut line
  ax.text(cx, cy + t + m * 0.45, "^ top edge", ha="center", va="center", fontsize=5.5)
  ax.text(cx, cy - t - m * 0.35, f"id {tag_id} - {title}", ha="center", va="center", fontsize=6)
  ax.text(cx, cy - t - m * 0.72, hint, ha="center", va="center", fontsize=5)


def _scale_bar(ax, x, y):
  ax.plot([x, x + 50], [y, y], "k-", lw=1)
  for xx in (x, x + 50):
    ax.plot([xx, xx], [y - 1.5, y + 1.5], "k-", lw=1)
  ax.text(x + 25, y + 3, "50 mm - check with a ruler after printing", ha="center", fontsize=6)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", default="outputs/vision/cube_tags.pdf")
  p.add_argument("--cube-mm", type=float, default=75.0, help="cube edge (the training cube is 75 mm)")
  p.add_argument("--tag-mm", type=float, default=55.0, help="black-square size of the face tags")
  p.add_argument("--ref-mm", type=float, default=60.0, help="black-square size of the reference tag")
  p.add_argument("--ref-id", type=int, default=REF_ID)
  a = p.parse_args()
  if a.tag_mm > a.cube_mm - 8:
    raise SystemExit("--tag-mm must leave a white margin of at least 4 mm per side on the face")
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

  with PdfPages(a.out) as pdf:
    fig, ax = _page()
    ax.text(A4[0] / 2, A4[1] - 12, f"Cube face tags (tag36h11), {a.cube_mm:.0f} mm cube, {a.tag_mm:.0f} mm tags",
            ha="center", fontsize=9)
    xs = (A4[0] / 2 - a.cube_mm / 2 - 6, A4[0] / 2 + a.cube_mm / 2 + 6)
    ys = (A4[1] - 30 - a.cube_mm / 2 - k * (a.cube_mm + 10) for k in range(3))
    cells = [(x, y) for y in ys for x in xs]
    for tag_id, (cx, cy) in zip(CUBE_IDS, cells):
      _draw_tag(ax, tag_id, cx, cy, a.cube_mm, a.tag_mm, FACE_NAMES[tag_id], FACE_UP_HINT[tag_id])
    _scale_bar(ax, 20, 12)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = _page()
    ax.text(A4[0] / 2, A4[1] - 12, f"Reference tag (id {a.ref_id}): flat and face-up next to the hand",
            ha="center", fontsize=9)
    cell = a.ref_mm + 20
    _draw_tag(ax, a.ref_id, A4[0] / 2, A4[1] - 30 - cell / 2, cell, a.ref_mm, "reference",
              "x right, y = top edge, z up: yaw is measured about z")
    _scale_bar(ax, 20, 12)
    pdf.savefig(fig)
    plt.close(fig)
  print(f"wrote {a.out}  (print at 100% scale)")


if __name__ == "__main__":
  main()
