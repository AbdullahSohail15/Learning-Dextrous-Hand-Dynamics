"""Serve a proprio hand_cube policy over ZMQ to the robot-side client (deploy/real_world/deploy.py).

  uv run --with pyzmq python deploy/policy_server.py \
    --checkpoint logs/rsl_rl/leap_right_hand_cube_rotate/<run>/model_3000.pt --bind tcp://0.0.0.0:5555

Protocol: deploy/real_world/policy_client.py. All arrays are in the policy joint order; the client
does the hardware remap. One client, one robot: a ``reset`` starts a new episode.

Tactile tasks (``Mjlab-Leap-Right-Tac3D-HandCube-Rotate``): the server reads the four Tac3D fingertip sensors itself
(``--touch tac3d``, the default for them: Tac3D-Core streams to this machine, deploy/tactile/tac3d_reader.py), so the
robot-side client is unchanged. At startup it waits for all four sensors and zeroes them: keep the fingertips
untouched until it says "listening". A sensor whose stream lags more than ``--stale-s`` reads zero (as the dead
sensors the policy was trained with); one silent for ``--max-silent-s`` stops the run (the step returns an error, the
client stops, the hand holds its last setpoint). ``--touch client``: the client sends the forces (parity check).
``--record out.npz`` saves every step's joints, forces, target and timing.

Cube-state estimate: with ``cube_estimator.pt`` next to the checkpoint (``scripts/tactile/train_cube_estimator.py``)
or ``--estimator``, the server also estimates the cube's position / yaw / tilt from the policy's own input every step,
records it, and publishes each step (joints, touch, target, estimate) as JSON on ``--viz-pub`` (ZMQ PUB, default
tcp://0.0.0.0:5556) for ``deploy/tactile/viz_cube_estimate.py --live``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import zmq  # noqa: E402

from policy import DeployPolicy, decode_array, encode_array  # noqa: E402

DEFAULT_TASK = "Mjlab-Leap-Right-HandCube-Rotate"


def _parse_args(argv=None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--checkpoint", required=True, help="model_*.pt from a training run of --task")
  p.add_argument("--task", default=DEFAULT_TASK)
  p.add_argument("--bind", default="tcp://0.0.0.0:5555")
  p.add_argument("--device", default=None, help="torch device (default: cuda:0 if available)")
  p.add_argument("--obs-delay", action="store_true",
                 help="also replay the training observation delay (0-1 steps); off: the robot's own latency plays that role")
  p.add_argument("--log-every", type=int, default=200, help="log timing every N steps (0: never)")
  p.add_argument("--keep-alive", action="store_true", help="keep serving after a client sends 'close'")
  p.add_argument("--touch", choices=("tac3d", "client"), default="tac3d",
                 help="tactile tasks: read the Tac3D sensors here, or take the forces from each request")
  p.add_argument("--tac3d-port", type=int, default=9988)
  p.add_argument("--stale-s", type=float, default=0.2, help="a sensor frame older than this reads zero")
  p.add_argument("--max-silent-s", type=float, default=1.0, help="stop if a sensor sends nothing for this long")
  p.add_argument("--record", default=None, help="save every step (q, touch, target, timing) to this .npz")
  p.add_argument("--estimator", default="auto",
                 help="cube-state estimator .pt ('auto': cube_estimator.pt next to the checkpoint if present; 'none')")
  p.add_argument("--viz-pub", default="tcp://0.0.0.0:5556", help="publish every step for the visualizer ('' = off)")
  return p.parse_args(argv)


class PolicyZmqServer:
  def __init__(self, policy: DeployPolicy, bind: str, log_every: int = 200, keep_alive: bool = False,
               touch_reader=None, stale_s: float = 0.2, max_silent_s: float = 1.0, record: str | None = None,
               viz_pub: str = ""):
    self.policy = policy
    self._pub = None
    if viz_pub:
      self._pub = zmq.Context.instance().socket(zmq.PUB)
      self._pub.setsockopt(zmq.LINGER, 0)
      self._pub.setsockopt(zmq.SNDHWM, 50)
      self._pub.bind(viz_pub)
    self.reader = touch_reader
    self.stale_s, self.max_silent_s = float(stale_s), float(max_silent_s)
    self.record = record
    self._rec: dict[str, list] = {k: [] for k in ("t", "episode", "q", "touch", "touch_age", "target", "policy_ms",
                                                  "est_pos", "est_yaw", "est_yaw_conf", "est_tilt")}
    self._episode = -1
    self.log_every = int(log_every)
    self.keep_alive = keep_alive
    self._sock = zmq.Context.instance().socket(zmq.REP)
    self._sock.setsockopt(zmq.LINGER, 0)
    self._sock.bind(bind)
    self.bind = bind
    self._steps = 0
    self._ms_total = 0.0
    self._last_step_t: float | None = None

  def _handle(self, req: dict) -> tuple[dict, bool]:
    kind = req.get("type")
    if kind == "ping":
      return {"ok": True}, True
    if kind == "init":
      return {"ok": True, "metadata": self.policy.metadata()}, True
    if kind == "reset":
      target = self.policy.reset(decode_array(req["q"]))
      self._episode += 1
      self._steps, self._ms_total, self._last_step_t = 0, 0.0, None
      print(f"[server] reset at q = {[round(float(x), 3) for x in decode_array(req['q'])]}", flush=True)
      return {"ok": True, "target": encode_array(target)}, True
    if kind == "step":
      t0 = time.perf_counter()
      q = decode_array(req["q"])
      touch, age = self._touch(req)
      target = self.policy.step(q, touch)
      ms = (time.perf_counter() - t0) * 1e3
      est = self.policy.last_estimate
      if self.record:
        for k, v in (("t", time.time()), ("episode", self._episode), ("q", q), ("touch", touch), ("touch_age", age),
                     ("target", target), ("policy_ms", ms)):
          self._rec[k].append(v)
        if est is not None:
          for k in ("pos", "yaw", "yaw_conf", "tilt"):
            self._rec["est_" + k].append(est[k])
      if self._pub is not None:
        msg = {"t": time.time(), "step": self._steps, "episode": self._episode, "q": q.tolist(),
               "joint_names": list(self.policy.joint_names), "target": target.tolist(),
               "touch": None if touch is None else touch.tolist()}
        if est is not None:
          msg["est"] = {k: v.tolist() for k, v in est.items()}
        try:
          self._pub.send_json(msg, flags=zmq.NOBLOCK)
        except zmq.Again:
          pass
      now = time.monotonic()
      if self._last_step_t is not None and now - self._last_step_t > 3 * self.policy.step_dt:
        print(f"[server] warning: {1e3 * (now - self._last_step_t):.0f} ms since the last step "
              f"(control period {1e3 * self.policy.step_dt:.0f} ms)", flush=True)
      self._last_step_t = now
      self._steps += 1
      self._ms_total += ms
      if self.log_every and self._steps % self.log_every == 0:
        tac = ""
        if touch is not None:
          tac = "  touch |F| " + " ".join(f"{n[:2]} {v:4.1f}" for n, v in zip(("index", "middle", "ring", "thumb"),
                                                                              np.linalg.norm(touch, axis=1))) + " N"
        print(f"[server] step {self._steps}: policy {ms:.2f} ms (mean {self._ms_total / self._steps:.2f} ms){tac}", flush=True)
      return {"ok": True, "target": encode_array(target)}, True
    if kind == "close":
      return {"ok": True}, self.keep_alive
    return {"ok": False, "error": f"unknown request type {kind!r}"}, True

  def _touch(self, req: dict):
    """The fingertip forces for this step ((4, 3) N, ages (4,) s), or (None, None) for joint-only tasks."""
    if not self.policy.needs_touch:
      return None, None
    if self.reader is None:
      if "touch" not in req:
        raise ValueError("this tactile policy needs 'touch' in each step request (server started with --touch client)")
      return decode_array(req["touch"]).astype(np.float32).reshape(4, 3), np.zeros(4, dtype=np.float32)
    F, age = self.reader.read()
    silent = [n for n, a in zip(("index", "middle", "ring", "thumb"), age) if a > self.max_silent_s]
    if silent:
      raise RuntimeError(f"Tac3D sensor stream stopped: {silent} silent for > {self.max_silent_s} s")
    stale = age > self.stale_s
    if stale.any():
      F[stale] = 0.0
      now = time.monotonic()
      if now - getattr(self, "_stale_warned", 0.0) > 1.0:
        self._stale_warned = now
        print(f"[server] warning: stale touch from {[n for n, s in zip(('index', 'middle', 'ring', 'thumb'), stale) if s]}"
              f" ({1e3 * float(age.max()):.0f} ms): reading zero", flush=True)
    return F, age.astype(np.float32)

  def save_record(self) -> None:
    if self.record and self._rec["t"]:
      np.savez_compressed(self.record, **{k: np.asarray(v) for k, v in self._rec.items() if v and v[0] is not None},
                          joint_names=np.array(self.policy.joint_names))
      print(f"[server] wrote {self.record} ({len(self._rec['t'])} steps)", flush=True)

  def serve_forever(self) -> None:
    print(f"[server] {self.policy.task_id}: listening on {self.bind} "
          f"(control period {1e3 * self.policy.step_dt:.0f} ms, actor terms {list(self.policy.actor_term_names)})",
          flush=True)
    running = True
    while running:
      req = self._sock.recv_json()
      try:
        resp, running = self._handle(req)
      except Exception as exc:  # report to the client instead of dying mid-request
        traceback.print_exc()
        resp, running = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, True
      self._sock.send_json(resp)
    print("[server] closed by client", flush=True)
    self._sock.close(linger=0)


def main(argv=None) -> None:
  args = _parse_args(argv)
  est = args.estimator
  if est == "auto":
    cand = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "cube_estimator.pt")
    est = cand if os.path.exists(cand) else None
  elif est == "none":
    est = None
  policy = DeployPolicy(args.task, args.checkpoint, device=args.device, obs_delay=args.obs_delay, estimator_file=est)
  if est:
    print(f"[server] cube-state estimator: {est}", flush=True)
  reader = None
  if policy.needs_touch and args.touch == "tac3d":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tactile"))
    from tac3d_reader import Tac3dReader

    reader = Tac3dReader(port=args.tac3d_port)
    print(f"[server] waiting for the four Tac3D sensors on UDP {args.tac3d_port} ({reader.describe()}) ...", flush=True)
    reader.wait_for_sensors()
    print("[server] zeroing the sensors: keep the fingertips untouched ...", flush=True)
    reader.zero()
    rates = reader.rates()
    print("[server] touch streams: " + ", ".join(f"{n} {r:.0f} Hz" for n, r in zip(("index", "middle", "ring", "thumb"), rates)),
          flush=True)
    if (rates < 15).any():
      print("[server] warning: a sensor streams below 15 Hz (training assumed ~30 Hz); check the USB ports", flush=True)
  server = PolicyZmqServer(policy, args.bind, log_every=args.log_every, keep_alive=args.keep_alive, touch_reader=reader,
                           stale_s=args.stale_s, max_silent_s=args.max_silent_s, record=args.record,
                           viz_pub=args.viz_pub)
  if args.viz_pub:
    print(f"[server] publishing each step for the visualizer on {args.viz_pub}", flush=True)
  try:
    server.serve_forever()
  finally:
    server.save_record()
    policy.close()


if __name__ == "__main__":
  main()
