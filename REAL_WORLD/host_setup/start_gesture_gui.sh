#!/bin/bash
# Gesture GUI on the real hand: click a gesture -> CEM-MPC on the learned (87 ms delay) model reaches it through collision-checked
# waypoints. RViz: measured hand + translucent target. Starts DISARMED. Options: --fake (simulated hand), --sigma, --abort-g.
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"; need_serial "$@"
trap 'kill 0' EXIT
rviz_with_ghost; sleep 2
place "gestures (learned" 10 40 1060 800; place "gesture_gui.rviz" 1090 40 1000 800
"$PY" -W ignore "$INSPIRE/scripts/real/gesture_gui.py" "$@"
