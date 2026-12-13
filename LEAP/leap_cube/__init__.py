"""The right Tac3D LEAP hand's own servo model (experiment 01: self-exploration and identification) and the controller that uses
it around Team06's blind PPO policy (experiment 02: PPO proposes, the model estimates and evaluates, iLQR / TVLQR / CBF acts).

  servo_model.py   the per-joint servo model as JSON (identified / simulated unknown hand / gear version)
  id_servo.py      that model as an mjlab actuator + its randomization
  tasks.py         the cube scene on any plant (the simulated "real hand")
  sysid/           self-exploration programs, simulated collection, and the fit
"""
from pathlib import Path

LEAP_ROOT = Path(__file__).resolve().parents[1]
MJLAB_ROOT = LEAP_ROOT / "in-hand-rotation-mjlab"
