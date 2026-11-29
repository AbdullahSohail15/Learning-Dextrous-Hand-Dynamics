#!/bin/bash
# Run ONCE inside the Ubuntu VM after it is created (docs/real_world.md, section 1). Idempotent.
#  - Python env ~/inspire_venv: CPU torch, numpy, scipy, trimesh, matplotlib, pillow, pyyaml, pyserial, pymodbus, pytest + the driver
#  - the driver importable from the ROS (system) Python too
#  - ROS 2 workspace ~/ros2_ws with the inspire_rh56e2_ros package (symlinked from this repository) built
#  - GUI helpers (python3-tk, wmctrl, imagemagick) and no screen lock in the VM desktop
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; DRIVER="$ROOT/REAL_WORLD/inspire_rh56e2_driver"
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-tk wmctrl imagemagick socat >/dev/null
VENV=${INSPIRE_VENV:-$HOME/inspire_venv}
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" -q install --upgrade pip
"$VENV/bin/pip" -q install torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" -q install numpy scipy trimesh matplotlib pillow pyyaml pyserial pymodbus pytest
"$VENV/bin/pip" -q install -e "$DRIVER"
SP=$(python3 -m site --user-site); mkdir -p "$SP"; echo "$DRIVER" > "$SP/inspire_rh56e2_driver.pth"     # for the ROS (system) Python
mkdir -p "$HOME/ros2_ws/src"; ln -sfn "$DRIVER/ros2/inspire_rh56e2_ros" "$HOME/ros2_ws/src/inspire_rh56e2_ros"
( source /opt/ros/humble/setup.bash && cd "$HOME/ros2_ws" && colcon build --symlink-install )
grep -q "ros2_ws/install/setup.bash" "$HOME/.bashrc" || echo 'source ~/ros2_ws/install/setup.bash' >> "$HOME/.bashrc"
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus
gsettings set org.gnome.desktop.screensaver lock-enabled false 2>/dev/null || true
gsettings set org.gnome.desktop.session idle-delay 0 2>/dev/null || true
echo "bootstrap done: $VENV, ~/ros2_ws. Test: (cd $DRIVER && $VENV/bin/python -m pytest -q tests)"
