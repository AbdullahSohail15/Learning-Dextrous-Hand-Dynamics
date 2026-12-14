#!/bin/bash
# Inspire RH56E2: start the two demo GUIs from the Mac terminal.
#
#   ./run_guis.sh gesture            gesture benchmark GUI on the REAL hand (two controller stacks, self-exploration, live plots) + RViz
#   ./run_guis.sh gesture --sim      same GUI on the simulated hand (learned model), no hardware needed
#   ./run_guis.sh teleop             live teleoperation from the asMagic iPhone app on the REAL hand + RViz
#   ./run_guis.sh teleop --ip <IP>   phone IP if it is not 10.127.125.253 (asMagic: Stream > Send settings > IP address)
#   ./run_guis.sh teleop --sim       teleoperation on the simulated hand
#   ./run_guis.sh model              Model Lab: tweak the learned model with sliders, click a gesture, see the response (simulated hand)
#   ./run_guis.sh model --real       same, with the gesture clicks linked to the REAL hand (closes the gesture GUI: one owner of the port)
#   ./run_guis.sh stop               close every GUI and RViz in the VM (the hand holds its pose)
#   ./run_guis.sh record start NAME  screen-record the VM screen (for the demo video) to .video_tmp/raw/NAME.mp4
#   ./run_guis.sh record stop        stop and save the screen recording
#
# The windows open on the Ubuntu VM screen (the Lima window "ros2"). Both start DISARMED: press ARM in the window.
# Ctrl-C here also closes the GUI.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/lima/bin:$PATH"
PHONE_IP_DEFAULT=10.127.125.253
ok()   { printf '  \033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✘\033[0m %s\n' "$*"; exit 1; }

what="${1:-}"; shift || true
[[ "$what" =~ ^(gesture|teleop|model|stop|record)$ ]] || { sed -n '2,16p' "$0"; exit 1; }
sim=0; for a in "$@"; do [ "$a" = "--sim" ] && sim=1; done

echo "Checking the setup ..."
limactl list ros2 2>/dev/null | grep -q Running && ok "Ubuntu VM running" || { warn "starting the Ubuntu VM (about 30 s) ..."; limactl start ros2 >/dev/null; ok "Ubuntu VM running"; }
if [ "$what" = "stop" ]; then limactl shell ros2 -- bash "$PWD/REAL_WORLD/host_setup/vm_stop_all.sh"; exit 0; fi
if [ "$what" = "record" ]; then
  mkdir -p .video_tmp/raw; act="${1:-}"; name="${2:-screen_$(date +%H%M%S)}"
  if [ "$act" = "start" ]; then
    limactl shell ros2 -- bash -lc "export DISPLAY=:0 XAUTHORITY=/run/user/\$(id -u)/gdm/Xauthority; setsid nohup ffmpeg -y -loglevel error -f x11grab -framerate 20 -video_size 3840x2400 -i :0.0 -vf scale=1920:1200 -c:v libx264 -preset veryfast -crf 21 -pix_fmt yuv420p '$PWD/.video_tmp/raw/$name.mp4' >/tmp/screenrec.log 2>&1 < /dev/null & echo \$! > /tmp/screenrec.pid"
    ok "recording the VM screen to .video_tmp/raw/$name.mp4 — stop with: ./run_guis.sh record stop"
  else
    limactl shell ros2 -- bash -c 'kill -INT $(cat /tmp/screenrec.pid) 2>/dev/null; sleep 3'; ok "recording saved: $(ls -t .video_tmp/raw/*.mp4 | head -1)"
  fi
  exit 0
fi
if [ "$what" = "model" ] && [[ " $* " != *" --real "* ]]; then
  echo; echo "Opening the MODEL LAB on the VM screen (simulated hand, no hardware): move the sliders or press a preset, then click a gesture."
  exec limactl shell ros2 -- bash -lc "$PWD/REAL_WORLD/host_setup/start_model_lab.sh"
fi

if [ $sim -eq 0 ]; then
  ls /dev/cu.usbserial-* >/dev/null 2>&1 && ok "USB-RS485 adapter: $(ls /dev/cu.usbserial-* | head -1)" \
    || die "no USB-RS485 adapter — plug it in (directly into the Mac, not the hub) and check the hand has power"
  if pgrep -f "[m]ac_serial_bridge.py" >/dev/null; then ok "serial bridge running"
  else ./demo.sh bridge >/dev/null; sleep 2; pgrep -f "[m]ac_serial_bridge.py" >/dev/null && ok "serial bridge started" || die "serial bridge did not start (log: /tmp/rh56e2_bridge.log)"; fi
fi

if [ "$what" = "teleop" ]; then
  ip="$PHONE_IP_DEFAULT"; prev=""; for a in "$@"; do [ "$prev" = "--ip" ] && ip="$a"; prev="$a"; done
  if nc -z -G 3 "$ip" 8101 >/dev/null 2>&1; then ok "phone $ip is streaming hand tracking"
  else warn "phone $ip is not streaming yet — in asMagic: Stream > Send settings > hand tracking ON (same Wi-Fi). The window will connect when it starts."; fi
  echo; echo "Opening TELEOPERATION on the VM screen: calibrate OPEN HAND, then FIST, then press ARM. STOP / Esc holds the hand."
  if [ $sim -eq 1 ]; then exec ./demo.sh teleop-sim --ip "$ip"
  else exec ./demo.sh teleop --ip "$ip"; fi
fi

if [ "$what" = "model" ]; then
  limactl shell ros2 -- bash -c 'pgrep -f "gesture_bench_gui|teleop_asmagic" >/dev/null' && { warn "closing the gesture/teleop GUI (one program at a time owns the hand)"; limactl shell ros2 -- bash "$PWD/REAL_WORLD/host_setup/vm_stop_all.sh" >/dev/null; }
  echo; echo "Opening the MODEL LAB linked to the REAL hand: press ARM, choose 'REAL hand', click a gesture. STOP / Esc halts."
  exec limactl shell ros2 -- bash -lc "$PWD/REAL_WORLD/host_setup/start_model_lab.sh --real"
fi

echo; echo "Opening the GESTURE GUI on the VM screen: press ARM, pick a controller, click a gesture. STOP / Esc halts."
if [ $sim -eq 1 ]; then exec ./demo.sh gestures-sim; else exec ./demo.sh gestures; fi
