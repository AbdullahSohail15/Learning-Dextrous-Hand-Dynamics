# Sourced by the start_*.sh scripts (run INSIDE the Ubuntu VM). Sets the repository paths, ROS 2, the display, and the serial link.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LDHD_ROOT="$(cd "$HERE/../.." && pwd)"                   # repository root (mounted at the same path as on the Mac)
INSPIRE="$LDHD_ROOT/INSPIRE"; DRIVER="$LDHD_ROOT/REAL_WORLD/inspire_rh56e2_driver"
PY="${INSPIRE_VENV:-$HOME/inspire_venv}/bin/python"
source /opt/ros/humble/setup.bash
[ -f "$HOME/ros2_ws/install/setup.bash" ] && source "$HOME/ros2_ws/install/setup.bash"
export DISPLAY=${DISPLAY:-:0} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
need_serial() {   # create /dev/ttyUSB0 from the Mac bridge unless --fake is used
  if [[ " $* " != *" --fake "* ]] && [ ! -e /dev/ttyUSB0 ]; then
    setsid nohup "$HERE/vm_serial_link.sh" >/tmp/link.log 2>&1 </dev/null &
    sleep 2; [ -e /dev/ttyUSB0 ] || { echo "no /dev/ttyUSB0 — is mac_serial_bridge.py running on the Mac?"; exit 1; }
  fi
}
place() {   # place a window: place "<title part>" x y w h   (after a delay, in the background)
  ( sleep 7; wmctrl -r "$1" -b remove,maximized_vert,maximized_horz 2>/dev/null; wmctrl -r "$1" -e 0,$2,$3,$4,$5 2>/dev/null ) &
}
rviz_with_ghost() {   # measured hand (/joint_states) + translucent second hand (/target/joint_states), side by side
  local ASSET="$INSPIRE/assets/inspire_hand" URDF
  URDF=$(sed "s#filename=\"meshes/#filename=\"file://$ASSET/meshes/#g" "$ASSET/inspire_hand_right.urdf")
  ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" >/tmp/rsp_act.log 2>&1 &
  ros2 run robot_state_publisher robot_state_publisher --ros-args -r __ns:=/target -p frame_prefix:=target/ -p robot_description:="$URDF" >/tmp/rsp_tgt.log 2>&1 &
  ros2 run tf2_ros static_transform_publisher --x 0 --y 0 --z 0 --frame-id world --child-frame-id base >/dev/null 2>&1 &
  ros2 run tf2_ros static_transform_publisher --x 0 --y 0.2 --z 0 --frame-id world --child-frame-id target/base >/dev/null 2>&1 &
  rviz2 -d "$HERE/gesture_gui.rviz" >/tmp/rviz.log 2>&1 &
}
