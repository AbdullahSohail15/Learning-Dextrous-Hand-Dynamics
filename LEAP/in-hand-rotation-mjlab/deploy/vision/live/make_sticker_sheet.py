#!/usr/bin/env python3
"""Printable A4 sticker sheet: 24 small ArUco 4x4 cube tags + 1 reference tag.

    uv run --no-project --with-requirements deploy/vision/live/requirements.txt \
      python deploy/vision/live/make_sticker_sheet.py --out outputs/vision/live/cube_stickers.pdf

Print at 100% / "actual size" on matte sticker paper and check the 50 mm scale bar.
Stick the tags anywhere (any id on any face, any rotation); cube_calib.py measures them.
"""

import argparse
import os

import cv2
from PIL import Image, ImageDraw, ImageFont

from cube_model import CUBE_TAG_IDS, DEFAULT_REF_M, DEFAULT_STICKER_M, DEFAULT_TAG_M, DICT_NAME, REF_ID

DPI = 600
PX_PER_MM = DPI / 25.4
A4_MM = (210, 297)


def mm(v):
  return int(round(v * PX_PER_MM))


def font(size_mm):
  for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    try:
      return ImageFont.truetype(name, mm(size_mm))
    except OSError:
      pass
  return ImageFont.load_default()


def tag_image(tag_id, side_px):
  d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
  img = cv2.aruco.generateImageMarker(d, tag_id, d.markerSize + 2, borderBits=1)
  return Image.fromarray(cv2.resize(img, (side_px, side_px), interpolation=cv2.INTER_NEAREST))


def sticker(page, dr, x, y, tag_id, tag_mm, sticker_mm):
  """Draw one sticker (tag + white quiet zone + grey cut outline) with top-left at (x, y) mm."""
  off = (sticker_mm - tag_mm) / 2
  page.paste(tag_image(tag_id, mm(tag_mm)), (mm(x + off), mm(y + off)))
  dr.rectangle([mm(x), mm(y), mm(x + sticker_mm), mm(y + sticker_mm)], outline=170, width=mm(0.12))


def make_page(tag_mm, sticker_mm, ref_mm, edge_mm):
  page = Image.new("L", (mm(A4_MM[0]), mm(A4_MM[1])), 255)
  dr = ImageDraw.Draw(page)
  f3, f25 = font(3.0), font(2.5)
  lines = [
    f"Cube tags  |  {DICT_NAME}  |  tag {tag_mm:.0f} mm, sticker {sticker_mm:.0f} mm  |  cube {edge_mm:.0f} mm",
    "Print at 100% (actual size) on MATTE sticker paper. Cut on the grey outlines.",
    "Stick anywhere: any id, any face, any rotation. ~4 per face, spread out, keep face centres free,",
    "never across an edge, keep the white border. Then run cube_calib.py to measure the placement.",
  ]
  for i, t in enumerate(lines):
    dr.text((mm(15), mm(8 + i * 4.5)), t, fill=0, font=f3)

  cols, pitch_x, pitch_y = 6, sticker_mm + 10, sticker_mm + 9
  x0 = (A4_MM[0] - (cols * pitch_x - 10)) / 2
  y0 = 34
  for n, tid in enumerate(CUBE_TAG_IDS):
    x, y = x0 + (n % cols) * pitch_x, y0 + (n // cols) * pitch_y
    sticker(page, dr, x, y, tid, tag_mm, sticker_mm)
    dr.text((mm(x + sticker_mm / 2 - 2), mm(y + sticker_mm + 1)), f"{tid}", fill=110, font=f25)

  ry = y0 + (len(CUBE_TAG_IDS) + cols - 1) // cols * pitch_y + 14
  ref_sticker = ref_mm * 8 / 6  # one-cell quiet zone on each side
  dr.text(
    (mm(15), mm(ry - 7)),
    f"reference tag id {REF_ID}: stick flat on the hand base / mount, visible to the camera (optional)",
    fill=0,
    font=f3,
  )
  sticker(page, dr, 15, ry, REF_ID, ref_mm, ref_sticker)

  by = ry + ref_sticker + 10
  dr.rectangle([mm(15), mm(by), mm(65), mm(by + 2)], fill=0)
  dr.text((mm(68), mm(by - 0.8)), "50 mm  (check with a ruler)", fill=0, font=f3)
  return page


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tag-mm", type=float, default=DEFAULT_TAG_M * 1000)
  ap.add_argument("--sticker-mm", type=float, default=DEFAULT_STICKER_M * 1000)
  ap.add_argument("--ref-mm", type=float, default=DEFAULT_REF_M * 1000)
  ap.add_argument("--edge-mm", type=float, default=60.0)
  ap.add_argument("--out", default="outputs/vision/live/cube_stickers.pdf")
  ap.add_argument("--preview", default=None, help="optional PNG preview path")
  a = ap.parse_args()
  page = make_page(a.tag_mm, a.sticker_mm, a.ref_mm, a.edge_mm)
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  page.save(a.out, "PDF", resolution=DPI)
  if a.preview:
    page.save(a.preview, dpi=(DPI, DPI))
  print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
