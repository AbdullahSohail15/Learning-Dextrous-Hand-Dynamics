"""Demo: a tweaked copy of the learned servo model (Model Lab), shared by the Model Lab GUI and the gesture GUI.

A tweak scales the selected servos' stiffness K, damping D, inertia m, speed limit v_max and torque cap u_max of the learned '+delay'
fit, sets the command delay T_d and adds a position offset (bias). The Model Lab saves the current tweak to LAB_FILE; the gesture GUI's
'Model Lab model' controller loads it at the start of every run.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LAB_FILE = ROOT / "artifacts/demo/model_lab/current_model.json"
SERV = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
PARAMS = [("K", "stiffness K", 0), ("D", "damping D", 1), ("m", "inertia m", 2), ("v", "speed limit v_max", 3), ("u", "torque cap u_max", 4)]


def default_state(delay_ms):
    return dict(servo=-1, mult={k: 1.0 for k, _, _ in PARAMS}, delay_ms=float(delay_ms), offset_deg=0.0)


def tweak(th0, state):
    """th0 (1, 6, 9) learned theta; state as default_state -> (theta, delay tensor (1,))."""
    th = th0.clone(); idx = list(range(6)) if state["servo"] < 0 else [state["servo"]]
    for key, _, col in PARAMS:
        f = math.log(max(float(state["mult"][key]), 1e-3))
        th[0, idx, col] += f
        if key == "v": th[0, idx, 8] += f                                # the opening speed follows the closing speed
    th[0, idx, 7] = math.radians(state["offset_deg"]) * 100
    return th, torch.tensor([state["delay_ms"] / 1000.0])


def switches(sw):
    s = dict(sw); s["use_bias"] = True                                   # bias is 0 in the learned model: no change by itself
    return s


def describe(state, learned_delay_ms):
    parts = []
    for key, name, _ in PARAMS:
        m = float(state["mult"][key])
        if abs(m - 1) > 0.01: parts.append(f"{name.split()[-1]}×{m:.2f}")
    if abs(state["delay_ms"] - learned_delay_ms) > 0.5: parts.append(f"delay {state['delay_ms']:.0f} ms")
    if abs(state["offset_deg"]) > 0.05: parts.append(f"offset {state['offset_deg']:+.1f}°")
    who = "all servos" if state["servo"] < 0 else SERV[state["servo"]]
    return ("unchanged (= learned model)" if not parts else ", ".join(parts) + f" · {who}")


def save(state, held_out_err=None):
    LAB_FILE.parent.mkdir(parents=True, exist_ok=True)
    d = dict(state=state, held_out_error_deg=held_out_err, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    LAB_FILE.write_text(json.dumps(d, indent=1)); return LAB_FILE


def load():
    if not LAB_FILE.exists(): return None
    return json.loads(LAB_FILE.read_text())
