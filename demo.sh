#!/bin/bash
# Inspire RH56E2 demo — one entry point for every step. Run on the Mac from this folder:  ./demo.sh <command> [options]
# Real-hand GUIs open on the Ubuntu VM screen (Lima window "ros2"); the MuJoCo cube simulation opens on the Mac.
# Full runbook: docs/demo.md. The VM must mount this repository at the same path (docs/real_world.md §1).
set -e
P="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.local/lima/bin:$PATH"
VM=ros2
VPY='~/inspire_venv/bin/python -W ignore'
MAC_PY="$P/.venv_mac/bin/python"; MJPY="$P/.venv_mac/bin/mjpython"
RUN_DEFAULT="$P/INSPIRE/artifacts/exp05/r1_explore/20261128_155252"     # the R1 run all controllers use (learned model)

vm()      { limactl shell "$VM" -- bash -lc "cd '$P' && $*"; }
need_vm() { limactl list "$VM" 2>/dev/null | grep -q Running || { echo "starting the Ubuntu VM ..."; limactl start "$VM" >/dev/null; }; }
need_bridge() {
  pgrep -f "[m]ac_serial_bridge.py" >/dev/null || { echo "serial bridge not running -> starting it (USB-RS485 adapter must be plugged in)"; bridge_bg; sleep 2; }
}
bridge_bg() { (cd "$P/REAL_WORLD/host_setup" && nohup /usr/bin/python3 mac_serial_bridge.py --baud 115200 >/tmp/rh56e2_bridge.log 2>&1 &); }
latest_run() { ls -d "$P"/INSPIRE/artifacts/exp05/r1_explore/2* 2>/dev/null | while read d; do [ -f "$d/fits.pt" ] && echo "$d"; done | tail -1; }
banner()  { printf '\n\033[1;44;97m  %s  \033[0m\n\n' "$*"; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  help|-h|--help)
    cat <<EOF
Inspire RH56E2 demo  (./demo.sh <command>)

 setup / status
   setup-mac       one-time: Mac Python env (.venv_mac) for MuJoCo + report
   vm              start the Ubuntu VM (ROS 2 Humble, RViz)
   bridge          start the Mac <-> VM serial bridge (USB-RS485 adapter plugged in)
   status          VM, bridge, hand link: read angles/forces/errors from the hand
   open            open the hand (safe pose)
   stop            stop every GUI/RViz in the VM (the hand holds its pose)

 1) self-exploration and model fitting  (real hand, ~10 min; --quick ~4 min)
   explore [--quick]   R1: closed-loop self-exploration -> held-out test -> delay-model fit -> report JPEGs
   report [RUN]        curves + parameter table as JPEG for a run (default: latest), opens them

 2) gesture benchmark — Stack 1 CEM-MPC vs Stack 2 RRT+iLQR+CBF vs direct, live plots, comparison table
   gestures            GUI on the REAL hand + RViz
   gestures-sim        same GUI, SIMULATED hand (learned model) + RViz — no hardware
   bench [--sim|--real] headless paired benchmark over all gestures, prints the comparison table

 3) cube rotation in MuJoCo (on the Mac) — CEM-MPC + MuJoCo rollouts + learned servo model
   cube [--loop]       viewer window, goals +20,-20,+30,-30 deg (options: --goals 10,-10)
   cube-bench [N]      N episodes headless (default 24), success rate
   cube-video          record an MP4 of 4 episodes (backup for the demo)

 teleoperation (asMagic iPhone app, hand tracking)
   teleop [--ip IP]    your hand drives the REAL hand + RViz (default phone IP 10.127.125.253)
   teleop-sim          same on the learned-model hand (no hardware);  add --fake-stream to test without the phone

 extra (existing)
   grasp               R3 adaptive grasp with the learned model (real hand) + RViz
EOF
    ;;

  vm) need_vm; limactl list "$VM" ;;

  setup-mac)   # Mac Python for the MuJoCo cube and the report JPEGs (uv: https://docs.astral.sh/uv/)
    uv venv --python 3.12 "$P/.venv_mac" && VIRTUAL_ENV="$P/.venv_mac" uv pip install mujoco numpy scipy matplotlib torch pillow imageio imageio-ffmpeg ;;

  bridge)
    if pgrep -f "[m]ac_serial_bridge.py" >/dev/null; then echo "bridge already running (log /tmp/rh56e2_bridge.log)"; else bridge_bg; sleep 2; tail -3 /tmp/rh56e2_bridge.log; fi ;;

  status)
    need_vm; pgrep -fl "[m]ac_serial_bridge.py" >/dev/null && echo "bridge: running" || echo "bridge: NOT running (./demo.sh bridge)"
    ls /dev/cu.usbserial-* 2>/dev/null || echo "no USB-RS485 adapter seen on the Mac"
    vm "[ -e /dev/ttyUSB0 ] || (setsid nohup REAL_WORLD/host_setup/vm_serial_link.sh >/tmp/link.log 2>&1 </dev/null & sleep 2); ~/inspire_venv/bin/rh56e2 --config REAL_WORLD/inspire_rh56e2_driver/config/rh56e2_driver.json read" ;;

  open)
    need_vm; need_bridge
    vm "[ -e /dev/ttyUSB0 ] || (setsid nohup REAL_WORLD/host_setup/vm_serial_link.sh >/tmp/link.log 2>&1 </dev/null & sleep 2); ~/inspire_venv/bin/rh56e2 --config REAL_WORLD/inspire_rh56e2_driver/config/rh56e2_driver.json open" ;;

  stop) need_vm; vm "bash REAL_WORLD/host_setup/vm_stop_all.sh" ;;

  explore)
    need_vm; need_bridge
    ROUNDS="5,5,10,20,20"; TEST=20; VAR="base,+delay,all"
    [ "$1" = "--quick" ] && { ROUNDS="5,5,10"; TEST=10; VAR="+delay"; }
    banner "R1 self-exploration on the real hand (rounds $ROUNDS x 3 s) — operator at the E-stop"
    vm "[ -e /dev/ttyUSB0 ] || (setsid nohup REAL_WORLD/host_setup/vm_serial_link.sh >/tmp/link.log 2>&1 </dev/null & sleep 2); $VPY INSPIRE/scripts/real/r02_explore_real.py --at-bench --rounds $ROUNDS"
    RUN=$(latest_run); echo "run: $RUN"
    banner "Held-out test program ($TEST x 3 s) — scores N0 and the fits on data never used for fitting"
    vm "$VPY INSPIRE/scripts/real/r02b_test_real.py --at-bench --run '$RUN' --chunks $TEST"
    banner "Fit the delay-extended model (PACE-style 87 ms delay) — offline"
    vm "$VPY INSPIRE/scripts/real/r02c_fit_ext.py --run '$RUN' --variants '$VAR'"
    banner "Report JPEGs"
    "$MAC_PY" "$P/INSPIRE/scripts/demo/make_model_report.py" --run "$RUN"
    open "$RUN/report/model_report.jpg"
    echo; echo "To use this new model in the GUIs:  RUN=$RUN ./demo.sh gestures" ;;

  report)
    RUN="${1:-$(latest_run)}"
    "$MAC_PY" "$P/INSPIRE/scripts/demo/make_model_report.py" --run "$RUN"
    open "$RUN/report/model_curves.jpg" "$RUN/report/model_parameters.jpg" ;;

  gestures)
    need_vm; need_bridge; banner "Gesture benchmark GUI — REAL HAND (look at the VM window). ARM first; STOP/Esc halts."
    limactl shell "$VM" -- bash "$P/REAL_WORLD/host_setup/vm_stop_all.sh" >/dev/null; vm "REAL_WORLD/host_setup/start_gesture_bench.sh --run '${RUN:-$RUN_DEFAULT}' $*" ;;

  gestures-sim)
    need_vm; banner "Gesture benchmark GUI — SIMULATED hand (learned model). Look at the VM window."
    limactl shell "$VM" -- bash "$P/REAL_WORLD/host_setup/vm_stop_all.sh" >/dev/null; vm "REAL_WORLD/host_setup/start_gesture_bench.sh --sim --run '${RUN:-$RUN_DEFAULT}' $*" ;;

  bench)
    need_vm; MODE="--sim"; [ "$1" = "--real" ] && { MODE="--at-bench"; need_bridge; shift; }; [ "$1" = "--sim" ] && shift
    banner "Headless gesture benchmark ($MODE): every gesture from the open hand, Stack 1 / Stack 2 / direct"
    vm "[ '$MODE' = '--sim' ] || [ -e /dev/ttyUSB0 ] || (setsid nohup REAL_WORLD/host_setup/vm_serial_link.sh >/tmp/link.log 2>&1 </dev/null & sleep 2); $VPY INSPIRE/scripts/demo/gesture_bench_headless.py $MODE --run '${RUN:-$RUN_DEFAULT}' $*" ;;

  cube)
    banner "MuJoCo cube rotation — CEM-MPC with MuJoCo rollouts, learned real-hand servo model (window opens on the Mac)"
    "$MJPY" "$P/INSPIRE/sim_mujoco/inspire_cube.py" --run "${RUN:-$RUN_DEFAULT}" "$@" ;;

  cube-bench)
    N="${1:-24}"; shift || true
    "$MAC_PY" "$P/INSPIRE/sim_mujoco/inspire_cube.py" --headless --episodes "$N" --goals 10,-10,20,-20,30,-30 --run "${RUN:-$RUN_DEFAULT}" \
      --out "$P/INSPIRE/artifacts/exp06_mujoco_cube/bench_$(date +%Y%m%d_%H%M%S).json" "$@" ;;

  cube-video)
    OUT="$P/INSPIRE/artifacts/exp06_mujoco_cube/cube_rotation.mp4"
    "$MAC_PY" "$P/INSPIRE/sim_mujoco/inspire_cube.py" --headless --goals 20,-20,30,-30 --record "$OUT" --run "${RUN:-$RUN_DEFAULT}" && echo "video: $OUT" ;;

  teleop)
    need_vm; need_bridge; banner "asMagic teleoperation — REAL HAND (VM window). Calibrate open/fist, then ARM. STOP/Esc holds."
    limactl shell "$VM" -- bash "$P/REAL_WORLD/host_setup/vm_stop_all.sh" >/dev/null; vm "REAL_WORLD/host_setup/start_teleop.sh $*" ;;

  teleop-sim)
    need_vm; banner "asMagic teleoperation — SIMULATED hand (learned model)"
    limactl shell "$VM" -- bash "$P/REAL_WORLD/host_setup/vm_stop_all.sh" >/dev/null; vm "REAL_WORLD/host_setup/start_teleop.sh --sim $*" ;;

  grasp)
    need_vm; need_bridge; limactl shell "$VM" -- bash "$P/REAL_WORLD/host_setup/vm_stop_all.sh" >/dev/null; vm "REAL_WORLD/host_setup/start_grasp_model.sh $*" ;;

  *) echo "unknown command '$cmd' — ./demo.sh help"; exit 1 ;;
esac
