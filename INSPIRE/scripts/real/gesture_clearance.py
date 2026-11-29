"""Thumb-finger and other-pair hull clearance of every library gesture (real-hand safety check)."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from inspire_dynamics.torch_kin import InspireKin
kin = InspireKin("cpu")
L = json.load(open(ROOT / "assets/inspire_hand/gesture_library.json"))["gestures"]
FL = {l for f in ("index", "middle", "ring", "pinky") for l in (f"{f}_proximal", f"{f}_intermediate")}
tp = torch.tensor([a.startswith("thumb") and b in FL for a, b in kin.pairs])
for g, v in L.items():
    d = -kin.depth(torch.tensor(v["a"])[None])[0]; a = np.degrees(v["a"]).round(0)
    print(f"{g:12s} thumb-finger {float(d[tp].min()) * 1000:6.1f} mm   other {float(d[~tp].min()) * 1000:5.1f} mm   a_deg {a}")
