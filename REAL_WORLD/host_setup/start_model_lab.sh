#!/bin/bash
# Model Lab: tweak the learned Inspire servo model (sliders, presets) and see the consequences on real held-out data, on a step
# response and on CEM-MPC gesture control (simulation only; the hand does not move, no serial link needed).
set -e; source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
[[ " $* " == *" --real "* ]] && need_serial "$@"
place "Model Lab" 0 40 2700 1890
"$PY" -W ignore "$INSPIRE/scripts/demo/model_lab_gui.py" "$@"
