"""Cube state from touch: a network that reads exactly the blind tactile policy's input (``Mjlab-Leap-Right-Tac3D-
HandCube-Rotate`` actor observation: 10 steps of joint positions, commanded targets and the four Tac3D resultant
forces) and estimates where the cube is. Trained in simulation on rollouts of the policy itself
(``scripts/tactile/train_cube_estimator.py``); run next to the policy on the robot (``deploy/policy_server.py
--estimator``), shown live by ``deploy/tactile/viz_cube_estimate.py``.

Outputs (``decode``):
  pos       (3,) m, the cube centre minus HOME, env frame (x towards the fingertips, y towards the ring finger, z up)
  yaw       rad in (-pi/4, pi/4]: the cube's yaw modulo 90 deg (a cube looks the same every quarter turn)
  yaw_conf  0..1: length of the predicted (sin 4yaw, cos 4yaw); trained with a squared loss, it shrinks towards 0
            when the touch history cannot tell the yaw
  tilt      rad, the angle between world up and the cube's nearest face normal (0 = flat)
"""

from __future__ import annotations

import torch
from torch import nn

TARGETS = ("dx_cm", "dy_cm", "dz_cm", "sin4yaw", "cos4yaw", "tilt")


class CubeEstimator(nn.Module):
  def __init__(self, obs_dim: int, hidden: tuple[int, ...] = (512, 256, 128)):
    super().__init__()
    self.obs_dim, self.hidden = int(obs_dim), tuple(hidden)
    self.register_buffer("mu", torch.zeros(obs_dim))
    self.register_buffer("sigma", torch.ones(obs_dim))
    layers, d = [], obs_dim
    for h in hidden:
      layers += [nn.Linear(d, h), nn.ELU()]
      d = h
    layers.append(nn.Linear(d, len(TARGETS)))
    self.net = nn.Sequential(*layers)

  def set_normalizer(self, obs: torch.Tensor) -> None:
    self.mu.copy_(obs.float().mean(0))
    self.sigma.copy_(obs.float().std(0).clamp(min=1e-3))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.net((obs - self.mu) / self.sigma)

  @staticmethod
  def targets(rel_pos: torch.Tensor, yaw: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
    """Training targets: (N, 6) from the cube's offset from HOME [m], world yaw [rad] and tilt [rad]."""
    return torch.cat([rel_pos * 100.0, torch.sin(4 * yaw)[:, None], torch.cos(4 * yaw)[:, None], tilt[:, None]], -1)

  @staticmethod
  def decode(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    s, c = raw[..., 3], raw[..., 4]
    return {"pos": raw[..., :3] / 100.0, "yaw": torch.atan2(s, c) / 4.0,
            "yaw_conf": torch.sqrt(s * s + c * c).clamp(max=1.0), "tilt": raw[..., 5].clamp(min=0.0)}

  @torch.no_grad()
  def estimate(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
    return self.decode(self(obs))

  def checkpoint(self, **meta) -> dict:
    return {"kind": "cube_estimator", "obs_dim": self.obs_dim, "hidden": list(self.hidden), "targets": list(TARGETS),
            "state_dict": self.state_dict(), **meta}

  @classmethod
  def from_checkpoint(cls, ck: dict | str, device: str = "cpu") -> "CubeEstimator":
    if isinstance(ck, str):
      ck = torch.load(ck, map_location=device, weights_only=False)
    if ck.get("kind") != "cube_estimator":
      raise ValueError("not a cube_estimator checkpoint")
    m = cls(ck["obs_dim"], tuple(ck["hidden"]))
    m.load_state_dict(ck["state_dict"])
    m.meta = {k: v for k, v in ck.items() if k not in ("state_dict",)}
    return m.to(device).eval()
