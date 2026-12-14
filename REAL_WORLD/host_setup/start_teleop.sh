#!/bin/bash
# Live teleoperation from the asMagic iPhone app (hand tracking) + RViz (robot hand + your hand as the green target). Starts DISARMED.
# Options: --ip <phone IP> (default 10.127.125.253), --sim (learned-model hand), --fake-stream (synthetic hand, no phone), --hand left|right.
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
[[ " $* " == *" --sim "* ]] || need_serial "$@"
"$PY" -c "import asMagic" 2>/dev/null || "$PY" -m pip install -q "asmagic>=1.7.0"
ASSET="$INSPIRE/assets/inspire_hand"
URDF=$(sed "s#filename=\"meshes/#filename=\"file://$ASSET/meshes/#g" "$ASSET/inspire_hand_rviz.urdf")
URDF_T=$(sed "s#filename=\"meshes/#filename=\"file://$ASSET/meshes/#g" "$ASSET/inspire_hand_rviz_target.urdf")
trap 'kill 0' EXIT
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" >/tmp/rsp_act.log 2>&1 &
ros2 run robot_state_publisher robot_state_publisher --ros-args -r __ns:=/target -p frame_prefix:=target/ -p robot_description:="$URDF_T" >/tmp/rsp_tgt.log 2>&1 &
ros2 run tf2_ros static_transform_publisher --x 0 --y 0 --z 0 --frame-id world --child-frame-id base >/dev/null 2>&1 &
ros2 run tf2_ros static_transform_publisher --x 0 --y 0.2 --z 0 --frame-id world --child-frame-id target/base >/dev/null 2>&1 &
rviz2 -d "$HERE/gesture_bench.rviz" >/tmp/rviz_teleop.log 2>&1 &
sleep 2
place "asMagic teleoperation" 0 40 2250 1470; place "gesture_bench.rviz" 2270 40 1500 1470
"$PY" -W ignore "$INSPIRE/scripts/demo/teleop_asmagic.py" "$@"
