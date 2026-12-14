"""Demo: coloured URDFs for RViz (gesture benchmark). RViz ignores URDF colours on OBJ meshes that carry their own material, so the
visual meshes are converted to STL (meshes/visual_stl/) and two URDFs are written: inspire_hand_rviz.urdf (graphite palm, silver
fingers: the measured hand) and inspire_hand_rviz_target.urdf (green: the target ghost). Collision meshes are unchanged.

Usage (any Python with trimesh, e.g. the VM's ~/inspire_venv):  python INSPIRE/scripts/demo/make_rviz_urdf.py INSPIRE/assets/inspire_hand
"""
import re, sys, trimesh
from pathlib import Path
A = Path(sys.argv[1]); out = A / "meshes/visual_stl"; out.mkdir(exist_ok=True)
for f in (A / "meshes/visual_obj").glob("*.obj"):
    m = trimesh.load(f, force="mesh"); m.export(out / (f.stem + ".stl"))
u = (A / "inspire_hand_right.urdf").read_text()
u = re.sub(r"meshes/visual_obj/([^\"]+)\.obj", r"meshes/visual_stl/\1.stl", u)
DARK = {"hand_base_link", "thumb_proximal_base"}
def colorize(urdf, pick):
    def link(m):
        name = re.search(r'name="([^"]+)"', m.group(0)).group(1)
        r, g, b, a = pick(name)
        return re.sub(r"(<visual>.*?</geometry>)", lambda v: v.group(1) + f'\n      <material name="m_{name}"><color rgba="{r} {g} {b} {a}"/></material>', m.group(0), flags=re.S)
    return re.sub(r"<link name=.*?</link>", link, urdf, flags=re.S)
(A / "inspire_hand_rviz.urdf").write_text(colorize(u, lambda n: (0.16, 0.18, 0.22, 1) if n in DARK else (0.88, 0.89, 0.92, 1)))
(A / "inspire_hand_rviz_target.urdf").write_text(colorize(u, lambda n: (0.13, 0.77, 0.37, 1)))
print("ok", len(list(out.glob("*.stl"))))
