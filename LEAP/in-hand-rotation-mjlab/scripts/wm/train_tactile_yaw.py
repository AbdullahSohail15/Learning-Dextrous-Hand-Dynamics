"""SuperMimic-style policy learning (as ``train_yaw.py``) for the blind right-hand Tac3D cube-yaw task: a deterministic
actor that reads joints AND touch, trained by backpropagating imagined returns through a world model refit online.

Differences from ``train_yaw.py`` (world_model/tactile_yaw.py has the task definitions):
  * the actor's observation frame is (joint positions, commanded targets, the four Tac3D sensors' 12 force values);
  * a ``TactileHead`` learns the pads' forces (sensor frames) and housing contact from the predicted state, on the
    replay's true values; imagination feeds them through the env's sensor model (thresholds, gain, offset, noise,
    saturation, scale), with the env's latencies (joints 0-1 step, touch 1-2 steps);
  * rewards anchor the cube to HOME (rotation paid near it, pulled back to it), and add the pad-force, housing-contact
    and pads-in-contact terms; the curriculum-scheduled weights follow the env's current ones.

  MUJOCO_GL=egl uv run python scripts/wm/train_tactile_yaw.py --out outputs/wm/tac_yaw --hours 6
  ... --parity [--collect-policy <ppo model.pt>]   # check the reward / observation adapter against the env, then exit
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import in_hand_rotation_mjlab.tasks  # noqa: F401
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOME, PALM_TOP_Z
from in_hand_rotation_mjlab.world_model import record as R
from in_hand_rotation_mjlab.world_model.model import CommandMap, StateError, WMConfig, WorldModel, mlp
from in_hand_rotation_mjlab.world_model.policy import Actor, Critic
from in_hand_rotation_mjlab.world_model.replay import Replay
from in_hand_rotation_mjlab.world_model.tactile_yaw import H_OBS, TactileHead, TactileYaw, tactile_signals
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

TASK = "Mjlab-Leap-Right-Tac3D-HandCube-Rotate"
REW_NAMES = ("object_linvel_penalty", "pose_diff_penalty", "torque_penalty", "work_penalty", "object_fallen", "rotate",
             "home_pull", "home_wall", "pad_force", "shell_contact", "pads_in_contact")
TW = (REW_NAMES.index("torque_penalty"), REW_NAMES.index("work_penalty"))
SCHEDULED = ("object_linvel_penalty", "pose_diff_penalty", "torque_penalty", "work_penalty")


def actor_obs(o):
  return o["actor"] if not torch.is_tensor(o) else o


def env_weights(env) -> dict:
  return {n: float(env.reward_manager.get_term_cfg(n).weight) for n in SCHEDULED}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--envs", type=int, default=2048)
  ap.add_argument("--replay", type=int, default=800, help="steps per env kept")
  ap.add_argument("--hours", type=float, default=3.0, help="wall-clock budget")
  ap.add_argument("--max-updates", type=int, default=0, help="stop after this many updates (0: time only)")
  ap.add_argument("--horizon", type=int, default=16)
  ap.add_argument("--starts", type=int, default=2048)
  ap.add_argument("--wm-steps", type=int, default=10)
  ap.add_argument("--wm-batch", type=int, default=2048)
  ap.add_argument("--wm-k", type=int, default=8)
  ap.add_argument("--wm-hidden", default="1024,1024,1024")
  ap.add_argument("--wm-only", type=int, default=300)
  ap.add_argument("--utd", type=float, default=0.4, help="updates per env step")
  ap.add_argument("--noise", type=float, default=0.1, help="collection action noise (added after the squash)")
  ap.add_argument("--imag-noise", type=float, default=0.0)
  ap.add_argument("--gamma", type=float, default=0.99)
  ap.add_argument("--lam", type=float, default=0.95)
  ap.add_argument("--lr", type=float, default=2e-4)
  ap.add_argument("--ema", type=float, default=0.999, help="weight averaging of the saved actor (0: off)")
  ap.add_argument("--warmup", type=int, default=64)
  ap.add_argument("--warmup-noise", type=float, default=0.5)
  ap.add_argument("--ckpt-min", type=float, default=10.0)
  ap.add_argument("--log-every", type=int, default=50)
  ap.add_argument("--parity", action="store_true")
  ap.add_argument("--collect-policy", default=None, help="collect with this rsl_rl checkpoint (parity / warm data)")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()

  torch.manual_seed(args.seed)
  torch.backends.cuda.matmul.allow_tf32 = True
  dev = args.device
  out = Path(args.out)
  (out / "ckpt").mkdir(parents=True, exist_ok=True)
  (out / "args.json").write_text(json.dumps(vars(args), indent=1))

  env_cfg = load_env_cfg(TASK, play=False)
  env_cfg.scene.num_envs = args.envs
  env_cfg.seed = args.seed
  env_cfg.recorders = {"wm_terminal": RecorderTermCfg(func=R.TerminalRecorder)}
  env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
  wenv = RslRlVecEnvWrapper(env, clip_actions=1.0)
  L = R.layout(env)
  rec = env.recorder_manager.get_term("wm_terminal")
  rec.L = L
  nj, N, dt = L.nj, args.envs, env.step_dt
  robot = env.scene["robot"]
  assert tuple(env.reward_manager._term_names) == REW_NAMES, env.reward_manager._term_names
  task = TactileYaw(nj, robot.data.default_joint_pos[0, L.term.target_ids].clone(), L.base_p[0].clone(),
                    L.base_q[0].clone(), env.scene.env_origins[0].clone(), HOME, PALM_TOP_Z, dt, env_weights(env))
  # the task's frame helpers assume every env shares the hand's pose relative to its origin
  assert torch.allclose(L.base_p - env.scene.env_origins, (L.base_p - env.scene.env_origins)[:1], atol=1e-5)
  full, names = R.context_full(env)
  cidx, cnames = R.varying_columns(full, names)
  meta = dict(delta_min=L.term._delta_min.tolist(), delta_max=L.term._delta_max.tolist(),
              max_lead=None if L.term._max_lead is None else L.term._max_lead.tolist(),
              soft_limits=robot.data.soft_joint_pos_limits[0][L.term.target_ids].tolist(),
              clip_to_joint_limits=bool(L.term.cfg.clip_to_joint_limits), step_dt=dt, nj=nj)
  cmap = CommandMap(meta).to(dev)

  collect_policy = None
  if args.collect_policy:
    from rsl_rl.runners import OnPolicyRunner

    from in_hand_rotation_mjlab.utils.rl import prepare_agent_cfg
    from mjlab.tasks.registry import load_rl_cfg

    runner = OnPolicyRunner(wenv, prepare_agent_cfg(load_rl_cfg(TASK)), device=dev)
    runner.load(args.collect_policy, map_location=dev)
    collect_policy = runner.get_inference_policy(device=dev)

  actor = Actor(task.obs_dim, nj).to(dev)
  actor_ema = Actor(task.obs_dim, nj).to(dev)
  actor_ema.load_state_dict(actor.state_dict())
  from in_hand_rotation_mjlab.robots.leap_hand.gear_servo import LeapGearServoActuator

  servo = next(a for a in robot.actuators if isinstance(a, LeapGearServoActuator))
  plant_now = lambda: torch.cat([servo.current_gain, servo.current_damping, servo.current_limit,  # noqa: E731
                                 servo.torque_constant], -1).clone()
  replay = Replay(args.replay, N, L.dim, nj, len(cidx), task.frame_dim, task.info_dim, len(REW_NAMES), dev,
                  d_plant=4 * nj)
  replay.tac = torch.zeros(args.replay, N, 13, device=dev)  # true touch after the step (sensor frames, N)

  # --- collection state ---
  obs = wenv.get_observations()
  obs = obs[0] if isinstance(obs, tuple) else obs
  cur_s = R.read_state(env, L)
  cur_frame = task.newest(actor_obs(obs))
  cur_epi = torch.arange(N, device=dev)
  n_epi = N
  cur_ctx = full[:, cidx].clone()
  cur_info = cur_s[:, :nj].clone()
  cur_ok = torch.ones(N, dtype=torch.bool, device=dev)
  cur_step = env.episode_length_buf.clone().long()
  cur_plant = plant_now()
  ep_drops = 0
  noise = args.noise

  def env_step():
    nonlocal obs, cur_s, cur_frame, n_epi, cur_step, ep_drops, cur_plant
    with torch.no_grad():
      ob = actor_obs(obs)
      if collect_policy is not None:
        a = collect_policy(obs)
      else:
        actor.norm.update(ob)
        a = actor(ob)
      a = (a + noise * torch.randn_like(a)).clamp(-1.0, 1.0)
      rec.clear()
      obs2, _, d, _ = wenv.step(a)
      d = d.bool()
      s_post = R.read_state(env, L)
      s_true = s_post.clone()
      if d.any():
        s_true[rec.ids] = rec.rows
      done = torch.where(d, torch.where(env.reset_time_outs.bool(), 2, 1), 0).to(torch.uint8)
      ep_drops += int((done == 1).sum())
      replay.add(s=cur_s, s_next=s_true, a=a, ctx=cur_ctx, frame=cur_frame, info=cur_info, info_ok=cur_ok,
                 plant=cur_plant, rew=env.reward_manager._step_reward.clone(), done=done, epi=cur_epi, ep_step=cur_step,
                 tac=tactile_signals(env))
      cur_s = s_post
      obs = obs2
      cur_frame = task.newest(actor_obs(obs2))
      cur_step = env.episode_length_buf.clone().long()
      if d.any():
        ids = d.nonzero().squeeze(-1)
        cur_epi[ids] = torch.arange(n_epi, n_epi + len(ids), device=dev)
        n_epi += len(ids)
        f2, _ = R.context_full(env)
        cur_ctx[ids] = f2[ids][:, cidx]
        cur_info[ids] = s_post[ids, :nj]
        cur_plant = plant_now()

  if args.parity:
    for _ in range(args.warmup):
      env_step()
    parity(replay, task, nj, out)
    return

  # --- models ---
  wcfg = WMConfig(nj=nj, dc=len(cidx), hidden=tuple(int(h) for h in args.wm_hidden.split(",")), dt=dt)
  wm = WorldModel(wcfg).to(dev)
  head = TactileHead(nj, len(cidx)).to(dev)
  err = StateError(nj).to(dev)
  c_mu = torch.zeros(len(cidx), device=dev)
  c_sd = torch.ones(len(cidx), device=dev)
  aux = mlp(2 * nj + len(cidx), (256, 256), 1, layer_norm=True).to(dev)
  critic_in = task.critic_features(cur_s[:2], cur_info[:2], torch.zeros(2, 3, device=dev), cur_ctx[:2],
                                   torch.zeros(2, 4, 3, device=dev)).shape[-1]
  critic = Critic(critic_in).to(dev)
  opt_wm = torch.optim.Adam(list(wm.parameters()) + list(head.parameters()), lr=args.lr)
  opt_pi = torch.optim.Adam(actor.parameters(), lr=args.lr, betas=(0.9, 0.95))
  opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)
  r_max = 0.45 * dt  # rotation 1.25 x 0.25 + pads 0.1 per second

  noise = args.warmup_noise
  for _ in range(args.warmup):
    env_step()
  noise = args.noise
  with torch.no_grad():
    G = replay.G
    rows = torch.arange(G, device=dev) % replay.L
    s = replay.s[rows].reshape(-1, L.dim)
    sn = replay.s_next[rows].reshape(-1, L.dim)
    cx = replay.ctx[rows].reshape(-1, len(cidx))
    c_mu.copy_(cx.mean(0))
    c_sd.copy_(cx.std(0).clamp_min(1e-6))
    wm.fit_stats(s, sn[:, wm.S["cmd"]], (cx - c_mu) / c_sd, sn)
    head.fit_stats(sn, sn[:, wm.S["cmd"]], (cx - c_mu) / c_sd)
    err.fit(s, sn)
  norm_c = lambda c: (c - c_mu) / c_sd  # noqa: E731

  log = (out / "log.jsonl").open("a")
  t0 = time.time()
  last_ckpt = t0
  n_up, acc, hist = 0, 0.0, []
  last_G, last_drops = replay.G, ep_drops

  def set_grad(mods, flag):
    for m in mods:
      for p in m.parameters():
        p.requires_grad_(flag)

  def save(tag: str):
    m = actor_ema if args.ema > 0 else actor
    torch.save(m.checkpoint(update=n_up, env_steps=replay.G * N, wall_s=time.time() - t0, task=TASK, obs="joints+tac3d"),
               out / "ckpt" / f"actor_{tag}.pt")

  while time.time() - t0 < args.hours * 3600 and (args.max_updates <= 0 or n_up < args.max_updates):
    env_step()
    acc += args.utd
    while acc >= 1.0:
      acc -= 1.0
      n_up += 1
      st = {}
      # 1. world model + touch head
      for _ in range(args.wm_steps):
        g, e = replay.sample_windows(args.wm_batch, args.wm_k)
        s0, acts, snx, cx, dn = replay.window(g, e, args.wm_k)
        c = norm_c(cx)
        sh, ld = s0, 0.0
        for j in range(args.wm_k):
          sh, _ = wm(sh, cmap(sh[..., wm.S["cmd"]], acts[j], sh[..., wm.S["q"]]), c)
          ld = ld + err(sh, snx[j]).mean()
        ld = ld / args.wm_k
        term = (replay.done == 1).nonzero()
        nt = min(len(term), args.wm_batch // 4)
        hi = replay.L if replay.G >= replay.L else replay.G
        rr = torch.randint(0, hi, (args.wm_batch - nt,), device=dev)
        ee = torch.randint(0, N, (args.wm_batch - nt,), device=dev)
        if nt:
          pick = term[torch.randint(len(term), (nt,), device=dev)]
          rr, ee = torch.cat([rr, pick[:, 0]]), torch.cat([ee, pick[:, 1]])
        s1, a1, n1, c1 = replay.s[rr, ee], replay.a[rr, ee], replay.s_next[rr, ee], norm_c(replay.ctx[rr, ee])
        cmd1 = cmap(s1[..., wm.S["cmd"]], a1, s1[..., wm.S["q"]])
        with torch.no_grad():
          p1, _ = wm(s1, cmd1, c1)
        lt = F.binary_cross_entropy_with_logits(wm.term((wm._term_feat(p1) - wm.t_mu) / wm.t_sd).squeeze(-1),
                                                (replay.done[rr, ee] == 1).float())
        # touch head on true next states (rows that did not reset: their touch reading is the next state's)
        live = replay.done[rr, ee] == 0
        lh = head.loss(head(n1[live], cmd1[live], c1[live]), replay.tac[rr, ee][live])
        opt_wm.zero_grad(set_to_none=True)
        (ld + lt + lh).backward()
        torch.nn.utils.clip_grad_norm_(list(wm.parameters()) + list(head.parameters()), 1.0)
        opt_wm.step()
      st.update(wm=float(ld), term=float(lt), tac=float(lh))
      if n_up <= args.wm_only:
        hist.append(st)
        continue
      # 2. actor through imagination
      set_grad([wm, head], False)
      g, e = replay.sample_starts(args.starts, H_OBS)
      r0 = g % replay.L
      s, info, ctx, plant = replay.s[r0, e], replay.info[r0, e], norm_c(replay.ctx[r0, e]), replay.plant[r0, e]
      B = len(g)
      frames = replay.history("frame", g, e, H_OBS)
      sh4 = replay.history("s", g, e, 4)
      dprev = torch.stack([task.dyaw(sh4[:, i], sh4[:, i + 1]) for i in range(3)], -1)
      tbuf = replay.history("tac", g, e, 3)[..., :12].reshape(B, 3, 4, 3)  # touch of the last 3 states
      sens = task.sample_sensor(B, dev)
      J, surv, disc = 0.0, torch.ones(B, device=dev), 1.0
      feats, rews, conts = [], [], []
      for h in range(args.horizon):
        feats.append(task.critic_features(s, info, dprev, ctx, tbuf[:, -1]).detach())
        a = actor(task.flatten(frames), noise=args.imag_noise)
        cmd = cmap(s[..., wm.S["cmd"]], a, s[..., wm.S["q"]])
        s2, logit = wm(s, cmd, ctx)
        tac = head(s2, cmd, ctx)
        aux_rate = task.torque_work_rate(s2, cmd, plant)
        terms, dprev = task.reward_rates(s, s2, info, dprev, aux_rate, tac)
        r = sum(terms.values()) * dt
        p = torch.sigmoid(logit)
        J = J + disc * surv * r
        rews.append(r.detach())
        conts.append((1 - p).detach())
        surv = surv * (1 - p)
        disc *= args.gamma
        tbuf = torch.cat([tbuf[:, 1:], tac["F"][:, None]], 1)
        lag_q = torch.rand(B, device=dev) < 0.5
        q_obs = torch.where(lag_q[:, None], s[..., wm.S["q"]], s2[..., wm.S["q"]])
        lag_t = (torch.rand(B, device=dev) < 0.5)[:, None, None]
        F_obs = torch.where(lag_t, tbuf[:, 0], tbuf[:, 1])  # 2 or 1 steps old
        frames = torch.cat([frames[:, 1:], task.obs_frame(q_obs, cmd, task.tactile_obs(F_obs, sens))[:, None]], 1)
        s = s2
      fH = task.critic_features(s, info, dprev, ctx, tbuf[:, -1])
      J = J + disc * surv * critic(fH)
      loss_pi = -J.mean()
      opt_pi.zero_grad(set_to_none=True)
      loss_pi.backward()
      gn = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
      torch.nn.utils.clip_grad_value_(actor.parameters(), 0.1)
      ok = all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
      if ok:
        opt_pi.step()
        if args.ema > 0:
          with torch.no_grad():
            for pe, pa in zip(actor_ema.parameters(), actor.parameters()):
              pe.mul_(args.ema).add_(pa, alpha=1 - args.ema)
            actor_ema.norm.load_state_dict(actor.norm.state_dict())
      set_grad([wm, head], True)
      # 3. critic: TD(lambda) on the detached rollout
      with torch.no_grad():
        feats.append(fH.detach())
        X = torch.stack(feats)
        critic.norm.update(X)
        V = critic(X)
        Rt = V[-1]
        tgt = []
        for h in reversed(range(args.horizon)):
          Rt = rews[h] + args.gamma * conts[h] * ((1 - args.lam) * V[h + 1] + args.lam * Rt)
          tgt.append(Rt)
        T = torch.stack(tgt[::-1]).clamp(-r_max / (1 - args.gamma) * 5, r_max / (1 - args.gamma))
      Xf, Tf = X[:-1].reshape(-1, X.shape[-1]), T.reshape(-1)
      lv = 0.0
      for _ in range(5):
        perm = torch.randperm(len(Xf), device=dev)
        for mb in perm.chunk(4):
          l = (critic(Xf[mb]) - Tf[mb]).pow(2).mean()
          opt_v.zero_grad(set_to_none=True)
          l.backward()
          torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
          opt_v.step()
          lv = float(l)
      st.update(J=float(J.mean()), imag_r=float(torch.stack(rews).mean() / dt), v=lv, gn=float(gn),
                surv=float(surv.mean()), finite=ok)
      hist.append(st)
    if n_up and n_up % args.log_every == 0 and hist:
      task.w = env_weights(env)  # follow the env's curriculum
      G = replay.G
      k = min(G - last_G, replay.L)
      rows = torch.arange(G - k, G, device=dev) % replay.L
      real = replay.rew[rows].mean((0, 1))
      wall = time.time() - t0
      row = dict(update=n_up, env_steps=G * N, wall_s=wall, s_per_update=wall / max(1, n_up),
                 real_reward_per_s=float(real.sum()), real_rotate=float(real[REW_NAMES.index("rotate")]),
                 real_home_pull=float(real[REW_NAMES.index("home_pull")]),
                 real_drops_per_env_min=(ep_drops - last_drops) / N / max(1e-9, (G - last_G) * dt / 60),
                 **{k2: sum(h[k2] for h in hist if k2 in h) / max(1, sum(k2 in h for h in hist))
                    for k2 in ("wm", "term", "tac", "J", "imag_r", "v", "gn", "surv")})
      log.write(json.dumps(row) + "\n")
      log.flush()
      print(f"[tac_yaw] up {n_up} steps {G * N / 1e6:.1f}M {wall / 60:.1f} min  real r/s {row['real_reward_per_s']:.3f} "
            f"rot {row['real_rotate']:.3f} home {row['real_home_pull']:.3f} drops/min {row['real_drops_per_env_min']:.3f}  "
            f"imag r/s {row.get('imag_r', 0):.3f}  wm {row['wm']:.2f} tac {row['tac']:.3f} term {row['term']:.3f} "
            f"surv {row.get('surv', 0):.3f}", flush=True)
      hist, last_G, last_drops = [], G, ep_drops
    if time.time() - last_ckpt > args.ckpt_min * 60 and n_up > args.wm_only:
      last_ckpt = time.time()
      save(f"{n_up:06d}")
  save("final")
  torch.save(dict(wm=wm.state_dict(), head=head.state_dict(), cfg=wcfg.__dict__, critic=critic.state_dict(),
                  ctx_names=cnames, c_mu=c_mu, c_sd=c_sd, meta=meta), out / "models_final.pt")
  print("[tac_yaw] done")


@torch.no_grad()
def parity(replay: Replay, task: TactileYaw, nj: int, out: Path):
  """Analytic reward terms from recorded states and true touch vs the env's own, on rows with a full yaw window."""
  G = replay.G
  g = torch.arange(4, G, device=replay.device)
  e = torch.arange(replay.N, device=replay.device)
  gg = g[:, None].expand(-1, replay.N).reshape(-1)
  ee = e[None].expand(len(g), -1).reshape(-1)
  r = gg % replay.L
  ok = (replay.ep_step[r, ee] >= 4) & (replay.done[r, ee] == 0)
  gg, ee = gg[ok], ee[ok]
  s4 = replay.history("s", gg, ee, 4)
  dprev = torch.stack([task.dyaw(s4[:, i], s4[:, i + 1]) for i in range(3)], -1)
  r = gg % replay.L
  s, s2, info = replay.s[r, ee], replay.s_next[r, ee], replay.info[r, ee]
  env_rew = replay.rew[r, ee]
  tac = replay.tac[r, ee]
  tw = task.torque_work_rate(s2, s2[:, task.S["cmd"]], replay.plant[r, ee])
  terms, _ = task.reward_rates(s, s2, info, dprev, tw, dict(F=tac[:, :12].reshape(-1, 4, 3),
                                                            shell_p=(tac[:, 12] > 0.3).float()))
  res = {}
  pairs = [(n, n) for n in ("rotate", "home_pull", "home_wall", "object_linvel_penalty", "pose_diff_penalty",
                             "pad_force", "shell_contact", "pads_in_contact", "object_fallen")]
  for ours, env_name in pairs + [("torque_work", None)]:
    a = terms[ours]
    b = env_rew[:, list(TW)].sum(-1) if env_name is None else env_rew[:, REW_NAMES.index(env_name)]
    c = float(torch.corrcoef(torch.stack([a, b]))[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    res[ours] = dict(n=len(a), env_mean=float(b.mean()), ours_mean=float(a.mean()),
                     mean_abs_diff=float((a - b).abs().mean()), max_abs_diff=float((a - b).abs().max()), corr=c)
    print(f"[parity] {ours:22s} env {res[ours]['env_mean']:+.4f} ours {res[ours]['ours_mean']:+.4f}  mean|diff| "
          f"{res[ours]['mean_abs_diff']:.2e}  max|diff| {res[ours]['max_abs_diff']:.2e}  corr {c:.4f}")
  # the observation adapter: the newest frame's joints / command part vs the recorded state
  (out / "parity.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
