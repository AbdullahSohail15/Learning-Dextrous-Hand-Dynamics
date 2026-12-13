"""Step 5: compare both Point controllers from near-open and partly curled starts."""
from pathlib import Path
import sys

import numpy as np

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent / "step_4"))
from benchmark_controllers import main


def near_open_pose(geometry):
    # Keep the reference off the open end stops, especially on thumb rotation.
    return geometry.goal["open"] + np.radians([6, 1, 2, 2, 2, 2])


def point_cases(geometry):
    opened = near_open_pose(geometry)
    partly_curled = opened.copy()
    # Bend the four fingers halfway toward Thumbs Up and keep the thumb fixed.
    partly_curled[2:] = (opened[2:] + geometry.goal["thumbs_up"][2:]) / 2
    return [("near_open", "point", opened), ("partly_curled", "point", partly_curled)]


if __name__ == "__main__":
    try:
        main(step_dir=STEP, make_cases=point_cases, description=__doc__, default_repeats=3)
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))
