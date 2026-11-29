#!/bin/bash
# Tactile-only grasp mode (the R3 baseline): palm touch -> thumb 70 deg -> fingers close, each stops on tactile / force / stall.
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"; need_serial "$@"
place "RH56E2 grasp mode" 80 60 720 420; place "inspire_hand.rviz" 820 60 1100 900
exec ros2 launch inspire_rh56e2_ros grasp.launch.py port:=/dev/ttyUSB0 allow_unverified:=true "$@"
