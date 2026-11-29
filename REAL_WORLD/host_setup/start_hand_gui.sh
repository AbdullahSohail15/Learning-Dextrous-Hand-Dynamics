#!/bin/bash
# Live slider panel (hand_node + RViz): ARM, then each slider drives one servo (% closed, capped by MAX_CLOSURE, default 0.7).
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"; need_serial "$@"
CFG=${CFG:-$DRIVER/config/rh56e2_first_motion.json}
place "RH56E2 live control" 80 60 720 520; place "inspire_hand.rviz" 820 60 1100 900
exec ros2 launch inspire_rh56e2_ros hand.launch.py port:=/dev/ttyUSB0 config:="$CFG" \
  allow_unverified:=true rate_hz:=15.0 rviz:=true sliders:=true max_closure:=${MAX_CLOSURE:-0.7}
