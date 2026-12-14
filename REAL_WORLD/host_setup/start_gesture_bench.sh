#!/bin/bash
# Gesture benchmark GUI: click a gesture, run Stack 1 (CEM-MPC), Stack 2 (RRT + iLQR + CBF), direct, or all three paired, with live
# plots and a comparison table. RViz: measured hand (graphite/silver) + green target ghost. Starts DISARMED.
# Options: --sim (simulated hand = the learned model, no hardware), --run <R1 run dir>, --sigma, --abort-g.
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
[[ " $* " == *" --sim "* ]] || need_serial "$@"
ASSET="$INSPIRE/assets/inspire_hand"
URDF=$(sed "s#filename=\"meshes/#filename=\"file://$ASSET/meshes/#g" "$ASSET/inspire_hand_rviz.urdf")
URDF_T=$(sed "s#filename=\"meshes/#filename=\"file://$ASSET/meshes/#g" "$ASSET/inspire_hand_rviz_target.urdf")
trap 'kill 0' EXIT
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" >/tmp/rsp_act.log 2>&1 &
ros2 run robot_state_publisher robot_state_publisher --ros-args -r __ns:=/target -p frame_prefix:=target/ -p robot_description:="$URDF_T" >/tmp/rsp_tgt.log 2>&1 &
ros2 run tf2_ros static_transform_publisher --x 0 --y 0 --z 0 --frame-id world --child-frame-id base >/dev/null 2>&1 &
ros2 run tf2_ros static_transform_publisher --x 0 --y 0.2 --z 0 --frame-id world --child-frame-id target/base >/dev/null 2>&1 &
rviz2 -d "$HERE/gesture_bench.rviz" >/tmp/rviz_bench.log 2>&1 &
sleep 2
place "gesture benchmark" 0 40 2700 1935; place "gesture_bench.rviz" 2710 40 1120 1935
"$PY" -W ignore "$INSPIRE/scripts/demo/gesture_bench_gui.py" "$@"
