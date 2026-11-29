#!/bin/bash
# R3 grasp panel on the real hand: the fingers probe the object (thumb open), then the hand chooses wrap / power / tripod / pinch;
# each joint stops on model lag, force or tactile. RViz: measured hand + translucent learned-model prediction. Starts DISARMED.
# Options: --fake (simulated hand + demo object), --sigma, --force-set, --abort-g.
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"; need_serial "$@"
trap 'kill 0' EXIT
rviz_with_ghost; sleep 2
place "tactile grasp (R3)" 10 40 1200 780; place "gesture_gui.rviz" 1230 40 900 780
"$PY" -W ignore "$INSPIRE/scripts/real/r04_grasp_gui.py" "$@"
