"""Headless check of the adaptive grasp (inspire_dynamics.grasp_model) on the simulated hand with simulated objects (no hardware)."""
import sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
torch.set_num_threads(4)
from inspire_dynamics.torch_kin import InspireKin
from inspire_dynamics.real_hand import RealHand, ServoMap, DEFAULT_MAP
from inspire_dynamics.gestures_real import RealGestures
from inspire_dynamics.grasp_model import ModelGrasp
from inspire_rh56e2_driver.fake_hand import FakeHand

kin = InspireKin("cpu"); smap = ServoMap(kin.hi.numpy(), DEFAULT_MAP); plo, phi = smap.p_limits()
G = RealGestures(kin, np.maximum(kin.lo.numpy(), plo), np.minimum(kin.hi.numpy(), phi))
FX = torch.load(ROOT / "artifacts/exp05/r1_explore/20261128_155252/ext_fit/fits_ext.pt", weights_only=False)["+delay"]
fr = lambda deg: int(1000 - deg / 84.2 * 1000)      # finger raw at a contact angle
tr = lambda deg: int(1000 - deg / 34.4 * 1000)      # thumb-pitch raw
# HW order: little, ring, middle, index, thumb_bend, thumb_rotation
CASES = {
    "cylinder across the palm (wrap expected)": ({"palm": True, "contact": [fr(50), fr(50), fr(50), fr(50), None, None]}, "auto"),
    "tall box (power with thumb expected)": ({"palm": True, "contact": [fr(25), fr(25), fr(25), fr(25), tr(10), None], "tactile": False}, "auto"),
    "object at index+middle (tripod expected)": ({"palm": True, "contact": [None, None, fr(45), fr(45), tr(12), None]}, "auto"),
    "small object at the index (pinch expected)": ({"palm": True, "contact": [None, None, None, fr(47), tr(12), None]}, "auto"),
    "small object, operator forces pinch": ({"palm": True, "contact": [None, None, None, fr(47), tr(12), None]}, "pinch"),
}
for name, (obj, req) in CASES.items():
    fake = FakeHand(1).start()
    H = RealHand(fake.port, sigma=300, force_set=500, servo_map=str(DEFAULT_MAP), hi=kin.hi.numpy(), log=lambda m: None)
    g = ModelGrasp(H, G, kin, FX, log=lambda m: None); g.request = req; g.arm()
    t0 = time.monotonic(); placed = False
    while time.monotonic() - t0 < 45:
        g.step()
        if g.state == "READY_WAIT" and not placed: fake.object = obj; placed = True
        if g.state == "HOLDING": break
    st = g.status(); c = g.cur or {}
    used = [j for j, J in st["joints"].items() if J.get("reason") in ("model", "force", "tactile")]
    print(f"\n== {name}: {st['state']} | grasp {st['mode']} | {time.monotonic() - t0:.1f} s")
    print("   decision:", (st["decision"] or {}).get("why", "—"))
    for j, J in st["joints"].items():
        if J.get("reason"): print(f"   {j:12s} {J['reason']:8s} at {J['lock_deg']:5.1f} deg  force {J['peak_g']:4.0f} g  lag {J['peak_res']:4.1f} deg")
    print("   in contact:", used, "| thumb-finger gap mm:", c.get("aperture_mm"))
    H.close(); fake.stop()
