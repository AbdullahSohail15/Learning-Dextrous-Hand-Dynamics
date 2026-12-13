"""Write the reference servo models of LEAP experiment 01 as ServoModel JSON (``leap_cube/servo_model.py``):

  gear_2026_10.json     the borrowed model (Team06's measured gear plant, its training randomization as the spread)
  prior_N0.json         the spec-sheet prior the identification starts from
  simhand<k>.json       the simulated "unknown hands" of stage 1 (their truths: scoring and sim-to-sim evaluation only)

  python scripts/identify/make_servo_models.py --output artifacts/exp01/servo_models --hands 0 1 2

Run from ``LEAP/`` with the vendored package's environment (``in-hand-rotation-mjlab/.venv/bin/python``).
"""
import argparse
import sys
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

from leap_cube.servo_model import from_gear, prior_model, unknown_hand  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--output", required=True)
p.add_argument("--hands", type=int, nargs="*", default=[0, 1, 2])
args = p.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)
from_gear().save(out / "gear_2026_10.json")
prior_model().save(out / "prior_N0.json")
for h in args.hands:
    unknown_hand(h).save(out / f"simhand{h}.json")
print(f"[servo models] {sorted(x.name for x in out.iterdir())}")
