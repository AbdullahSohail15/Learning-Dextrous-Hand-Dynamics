"""Check the four Tac3D fingertips against the simulator's sensor model before running the tactile policy.

  uv run --with opencv-python-headless --with ruamel.yaml python deploy/tactile/touch_check.py

Needs Tac3D-Core streaming (bash deploy/tactile/start_tac3d_windows.sh start). The hand can be off. Checks:
  1. all four sensors stream (~30 Hz each; only two per USB bus can, so cables A and B in two laptop ports);
  2. zeroing (fingertips untouched);
  3. per finger, guided by prompts: the right sensor answers (finger <-> sensor mapping), and the force has the
     direction the policy was trained with (frames from robots/leap_hand/tac3d_fingertip.py at the start pose):
       press      the gel straight in                                  -> Fz < 0 (dominant)
       tipward    push the gel along the finger towards its tip        -> Fx > 0 (dominant)
       sideways   index/middle/ring: push the gel away from the thumb  -> Fy > 0 (dominant)
                  thumb: push the gel towards the other fingertips     -> Fy > 0 (dominant)
     A swapped x/y sign means the sensor module is mounted rotated relative to the model.
Push LIGHTLY, 2-6 N (the policy itself stays under ~3 N; the sensors are rated 10 N, max 20 N): above --f-max the
gel's reconstruction breaks down (Tac3D prints "DMP errors detected", and the resultant gets a large spurious +Fz),
so such a push is not judged; repeat it lighter. Each prompt waits up to --window-s for a push of at least --f-min.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tac3d_reader import FINGERS, Tac3dReader  # noqa: E402

SIDEWAYS = {
  "index": "sideways, AWAY from the thumb (towards the ring finger)",
  "middle": "sideways, AWAY from the thumb/index side (towards the ring finger)",
  "ring": "sideways, AWAY from the thumb/index side (towards the outer edge of the hand)",
  "thumb": "sideways, TOWARDS the other fingers' tips (away from the wrist)",
}
TESTS = (  # name, instruction, axis, expected sign
  ("press", "press the gel straight in (towards the finger)", 2, -1),
  ("tipward", "push the gel along the finger, TOWARDS ITS TIP (shear, keep light normal force)", 0, +1),
  ("sideways", None, 1, +1),
)


def capture(reader: Tac3dReader, window_s: float, f_min: float):
  """Wait for a push: return (finger index, force (3,)) at the largest |F| seen, or None."""
  t0, best = time.monotonic(), (0.0, None, None)
  while time.monotonic() - t0 < window_s:
    F, _ = reader.read()
    n = np.linalg.norm(F, axis=1)
    k = int(n.argmax())
    if n[k] > best[0]:
      best = (float(n[k]), k, F[k].copy())
    if best[0] >= f_min and n.max() < 0.3 * best[0]:  # pushed and released
      break
    time.sleep(0.01)
  return None if best[0] < f_min else (best[1], best[2])


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--port", type=int, default=9988)
  ap.add_argument("--window-s", type=float, default=10.0)
  ap.add_argument("--f-min", type=float, default=1.0, help="a push counts above this |F| [N]")
  ap.add_argument("--f-max", type=float, default=8.0, help="a push above this |F| [N] is too hard to judge")
  ap.add_argument("--fingers", default=",".join(FINGERS))
  a = ap.parse_args()

  reader = Tac3dReader(port=a.port)
  print(f"sensors: {reader.describe()}\nwaiting for all four streams on UDP {a.port} ...", flush=True)
  reader.wait_for_sensors()
  time.sleep(1.0)
  rates = reader.rates(3.0)
  ok = True
  for f, r in zip(FINGERS, rates):
    good = r >= 20
    ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {f:6s} streams at {r:4.1f} Hz", flush=True)
  if not ok:
    print("  a sensor streams too slowly: plug cables A and B into two different laptop USB ports (not the dock)")
  print("zeroing: keep all fingertips untouched ...", flush=True)
  reader.zero()
  print("  PASS  zeroed", flush=True)

  results = []
  for finger in a.fingers.split(","):
    for name, instr, axis, sign in TESTS:
      instr = instr or SIDEWAYS[finger]
      for attempt in range(3):
        input(f"\n[{finger}] {name}: {instr}, LIGHTLY (2-6 N). Press Enter, then push within {a.window_s:.0f} s ...")
        got = capture(reader, a.window_s, a.f_min)
        if got is None or np.linalg.norm(got[1]) <= a.f_max:
          break
        print(f"  too hard: |F| = {np.linalg.norm(got[1]):.1f} N (> {a.f_max:.0f} N). Repeat, lighter.", flush=True)
      if got is None:
        print(f"  FAIL  no push above {a.f_min} N on any sensor", flush=True)
        results.append(False)
        continue
      k, F = got
      dom = int(np.abs(F).argmax())
      checks = {
        "sensor": FINGERS[k] == finger,
        "axis": dom == axis,
        "sign": np.sign(F[axis]) == sign,
      }
      passed = all(checks.values())
      results.append(passed)
      msg = f"F = ({F[0]:+.2f}, {F[1]:+.2f}, {F[2]:+.2f}) N on the {FINGERS[k]} sensor"
      if not checks["sensor"]:
        msg += f"; expected the {finger} sensor: the finger <-> sensor mapping (deploy/tactile/sensors.json) is wrong"
      elif not checks["axis"]:
        msg += f"; expected mostly {'xyz'[axis]} (try a cleaner push)"
      elif not checks["sign"]:
        msg += f"; expected F{'xyz'[axis]} {'> 0' if sign > 0 else '< 0'}: the module is mounted rotated vs the model"
      print(f"  {'PASS' if passed else 'FAIL'}  {msg}", flush=True)
  n_ok = sum(results)
  print(f"\n{n_ok}/{len(results)} touch checks passed" + ("" if n_ok == len(results) else
        " -- re-run failed fingers with --fingers <name>; report a sign/mapping failure before running the policy"))
  return 0 if ok and n_ok == len(results) else 1


if __name__ == "__main__":
  sys.exit(main())
