"""ZMQ client for deploy/policy_server.py (Python 3.8, numpy + pyzmq only; no ROS, no torch).

Protocol (REQ/REP, JSON, arrays as {"dtype", "shape", "data_b64"}; all arrays in POLICY order):
  {"type": "ping"}                 -> {"ok": true}
  {"type": "init"}                 -> {"ok": true, "metadata": {joint_names, default_joint_pos,
                                        soft_joint_pos_limits, step_dt, max_command_lead, ...}}
  {"type": "reset", "q": array}    -> {"ok": true, "target": array}   start an episode at pose q
  {"type": "step",  "q": array}    -> {"ok": true, "target": array}   one control step
     (+ "touch": (4, 3) array, fingertip forces [N], for a tactile policy served with --touch client)
  {"type": "close"}                -> {"ok": true}                    (server exits if configured)
Errors come back as {"ok": false, "error": "..."}.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import numpy as np
import zmq


def encode_array(x) -> Dict[str, Any]:
  x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
  return {"dtype": str(x.dtype), "shape": list(x.shape), "data_b64": base64.b64encode(x.tobytes(order="C")).decode("ascii")}


def decode_array(payload: Dict[str, Any]) -> np.ndarray:
  raw = base64.b64decode(str(payload["data_b64"]))
  return np.frombuffer(raw, dtype=np.dtype(str(payload["dtype"]))).copy().reshape(tuple(int(v) for v in payload["shape"]))


class PolicyClient:
  def __init__(self, endpoint: str, timeout_ms: int = 2000):
    self.endpoint = endpoint
    self._timeout_ms = int(timeout_ms)
    self._ctx = zmq.Context.instance()
    self._socket = None  # type: Optional[zmq.Socket]
    self._connect()

  def _connect(self) -> None:
    s = self._ctx.socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
    s.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
    s.connect(self.endpoint)
    self._socket = s

  def _request(self, payload: Dict[str, Any], timeout_ms: Optional[int] = None) -> Dict[str, Any]:
    assert self._socket is not None
    if timeout_ms is not None:
      self._socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
    try:
      self._socket.send_json(payload)
      response = self._socket.recv_json()
    except zmq.Again:
      # A REQ socket that missed its reply is stuck; rebuild it so the caller can retry or stop cleanly.
      self._socket.close(linger=0)
      self._connect()
      raise TimeoutError("No reply from policy server at '%s' (request '%s')." % (self.endpoint, payload.get("type")))
    finally:
      if timeout_ms is not None and self._socket is not None:
        self._socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
    if not response.get("ok", False):
      raise RuntimeError("Policy server error: %s" % response.get("error", "unknown"))
    return response

  def ping(self, timeout_ms: int = 5000) -> None:
    self._request({"type": "ping"}, timeout_ms=timeout_ms)

  def init(self) -> Dict[str, Any]:
    md = dict(self._request({"type": "init"}, timeout_ms=30000)["metadata"])
    for key in ("default_joint_pos", "soft_joint_pos_limits", "max_command_lead"):
      if md.get(key) is not None:
        md[key] = decode_array(md[key])
    return md

  def reset(self, q_policy) -> np.ndarray:
    return decode_array(self._request({"type": "reset", "q": encode_array(q_policy)})["target"]).reshape(-1)

  def step(self, q_policy, touch=None) -> np.ndarray:
    """``touch``: (4, 3) fingertip forces [N], only for a server started with ``--touch client`` (a tactile policy
    normally reads the sensors on the server side)."""
    req = {"type": "step", "q": encode_array(q_policy)}
    if touch is not None:
      req["touch"] = encode_array(touch)
    return decode_array(self._request(req)["target"]).reshape(-1)

  def close(self, shutdown_server: bool = False) -> None:
    if shutdown_server:
      try:
        self._request({"type": "close"}, timeout_ms=1000)
      except Exception:
        pass
    if self._socket is not None:
      self._socket.close(linger=0)
      self._socket = None
