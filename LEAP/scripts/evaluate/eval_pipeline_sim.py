"""LEAP experiment 02, amendment 2, stage A: Team06's joints + Tac3D policy (``tac3d_recover``, unchanged) alone, and as
the proposer of the contact-only pipeline (``leap_cube/control/pipeline.py``), on a simulated "real hand", with videos.

The "real hand" is an exp 01 truth (``--truth``, nominal: no servo randomization; nominal link masses) in Team06's recover
env: the policy's own observation (joints, commanded target, Tac3D through the sensor model). Arms (``--arms``):

  T          the policy mean, executed directly: the complete PPO pipeline, every state from the simulated world
  TC_ID      K candidates, evaluated on the identified model (``--fit``), iLQR + TVLQR + CBF + hold on it
  TC_G       the same on ``gear_2026_10`` (``--gear``): reference = prediction, so the controller only filters
  TC_ID_K1   the mean only, then the controller on the identified model

Amendment 3 ablation arms, all with the policy mean only (no evaluation); FF = the plan's feedforward command alone:
  P0         gear plan, FF, no CBF: the policy's target through this harness (should reproduce T)
  G_FB       gear plan, FF + TVLQR feedback, no CBF
  G_CBF      gear plan, FF, CBF + hold
  G_FB_CBF   gear plan, FF + TVLQR + CBF + hold (TC_G without evaluation)
  ID_FF      identified plan (plant-matching iLQR), FF, no CBF
  ID_FB      identified plan, FF + TVLQR, no CBF (with the CBF it is TC_ID_K1)

Every arm runs in a fresh env with the same seed, so the arms start from the same states (paired). Metrics as Team06's
``eval_tactile_yaw.py``: counter-clockwise yaw rate (reset steps excluded), drops per env-minute, time within 2 cm of
HOME, pad force p99 (true forces), plus the pipeline's timing and hold share. Truth (cube pose, true pad forces) is read
only for these metrics and the video overlay, never by the pipeline.

Video (``--video-envs N``): the first N envs of the first two arms side by side (one row per env), MuJoCo render.

  cd LEAP/in-hand-rotation-mjlab && MUJOCO_GL=egl uv run --frozen python ../scripts/evaluate/eval_pipeline_sim.py \\
      --policy <Team06>/models/tac3d_recover/model_4999.pt \\
      --truth ../artifacts/exp01/sim/explore/truth/simhand0.json \\
      --fit ../artifacts/exp01/sim/explore/fits/180s/simhand0_CL.json \\
      --gear ../artifacts/exp02/servo_models/gear_2026_10.json \\
      --output ../artifacts/exp02/pipeline/simhand0_nominal
"""
import argparse
import json
import sys
import time
from pathlib import Path

LEAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LEAP))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--policy", required=True)
p.add_argument("--truth", required=True, help="the simulated hand's true ServoModel JSON")
p.add_argument("--fit", required=True, help="the identified ServoModel JSON (exp 01)")
p.add_argument("--gear", required=True, help="gear_2026_10 as a ServoModel JSON")
p.add_argument("--arms", default="T,TC_ID,TC_G,TC_ID_K1")
p.add_argument("--scenario", default="nominal", choices=["nominal", "pushes"])
p.add_argument("--envs", type=int, default=64)
p.add_argument("--seconds", type=float, default=40.0)
p.add_argument("--seed", type=int, default=123)
p.add_argument("--K", type=int, default=16)
p.add_argument("--sigma", type=float, default=0.5)
p.add_argument("--video-envs", type=int, default=0)
p.add_argument("--video-size", type=int, default=480)
p.add_argument("--device", default="cuda:0")
p.add_argument("--output", required=True)
args = p.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)
(out / "args.json").write_text(json.dumps(vars(args), indent=1))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import in_hand_rotation_mjlab.tasks  # noqa: E402,F401
from in_hand_rotation_mjlab.tasks.hand_cube import tactile as T  # noqa: E402
from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_tactile.env_cfgs import HOME  # noqa: E402
from in_hand_rotation_mjlab.utils.rl import prepare_agent_cfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from mjlab.utils.lab_api.math import wrap_to_pi, yaw_quat  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from leap_cube.control.estimator import HandDynamics  # noqa: E402
from leap_cube.control.pipeline import Config, Pipeline, model_lag  # noqa: E402
from leap_cube.control.proposer import Proposer, actor_std  # noqa: E402
from leap_cube.servo_model import JOINTS, ServoModel  # noqa: E402
from leap_cube.tasks import leap_cube_env_cfg  # noqa: E402

torch.set_num_threads(1)  # the pipeline's CPU part runs on one core, as on the laptop that drives the real hand
TASK = "Mjlab-Leap-Right-Tac3D-HandCube-Rotate-Recover"
SCEN = {"nominal": dict(displaced_prob=0.0, push=False), "pushes": dict(displaced_prob=None, push=True)}
dev = args.device
truth = ServoModel.load(args.truth)
fit, gear = ServoModel.load(args.fit), ServoModel.load(args.gear)
std = actor_std(args.policy)
f64 = dict(dtype=torch.float64)


# arm -> (plan model, evaluate K candidates, TVLQR feedback, CBF + hold)
ARMS = dict(TC_ID=("ID", True, True, True), TC_G=("G", True, True, True), TC_ID_K1=("ID", False, True, True),
            P0=("G", False, False, False), G_FB=("G", False, True, False), G_CBF=("G", False, False, True),
            G_FB_CBF=("G", False, True, True), ID_FF=("ID", False, False, False), ID_FB=("ID", False, True, False))
for _a in args.arms.split(","):
    assert _a == "T" or _a in ARMS, f"unknown arm {_a}"


def cube_yaw(env):
    qy = yaw_quat(env.scene["cube"].data.root_link_quat_w)
    return 2.0 * torch.atan2(qy[:, 3], qy[:, 0])


def run(arm: str) -> tuple[dict, dict]:
    cfg = leap_cube_env_cfg(truth, touch=True, play=False, nominal=True, base="recover", **SCEN[args.scenario])
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    cfg.episode_length_s = args.seconds + 5.0
    cfg.curriculum = {}
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    wenv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
    runner = OnPolicyRunner(wenv, prepare_agent_cfg(load_rl_cfg(TASK)), device=dev)
    runner.load(args.policy, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    act = list(robot.actuators)[0]
    names, tnames, anames = list(robot.joint_names), list(term._target_names), list(act._target_names)
    jidx = torch.tensor([names.index(j) for j in JOINTS], device=dev)
    t2j = torch.tensor([tnames.index(j) for j in JOINTS], device=dev)  # term order -> JOINTS
    j2t = torch.tensor([JOINTS.index(n) for n in tnames], device=dev)  # JOINTS -> term order
    a2j = torch.tensor([anames.index(j) for j in JOINTS], device=dev)
    term_ids = torch.as_tensor(term._target_ids, device=dev) if not isinstance(term._target_ids, slice) \
        else torch.arange(len(names), device=dev)
    E, dt, period = args.envs, env.physics_dt, act.cfg.host_period
    m = env.sim.mj_model
    mjb = out / "model.mjb"
    if not mjb.exists():
        mujoco.mj_saveModel(m, str(mjb), None)
    qadr = robot.indexing.joint_q_adr[jidx].cpu().numpy()
    vadr = robot.indexing.joint_v_adr[jidx].cpu().numpy()
    pad_body = T.tac(env).body_ids_global.cpu().numpy()
    # actor observation layout: the Tac3D term's newest frame (history oldest first)
    om = env.observation_manager
    off, tac_sl = 0, None
    for name, dim in zip(om._group_obs_term_names["actor"], om._group_obs_term_dim["actor"]):
        n = int(np.prod(dim))
        if name == "tactile":
            tac_sl = slice(off + n - 12, off + n)
        off += n
    tac_scale = float(env.cfg.observations["actor"].terms["tactile"].params.get("scale", 0.2))

    def state():
        q = robot.data.joint_pos[:, jidx].double().cpu()
        qd = robot.data.joint_vel[:, jidx].double().cpu()
        return q, qd

    pipe = None
    if arm != "T":
        plan, evaluate, feedback, cbf = ARMS[arm]
        plan_model = gear if plan == "G" else fit
        lag = model_lag(plan_model, identified=plan == "ID")
        pipe = Pipeline(plan_model, gear, HandDynamics(mjb, qadr, vadr, pad_body), E, lag=lag,
                        cfg=Config(K=args.K, evaluate=evaluate, feedback=feedback, cbf=cbf))
        prop = Proposer(term, std, K=args.K if evaluate else 1, sigma=args.sigma, seed=args.seed)
        sub = {"s": 0, "t": 0.0}

        def apply_actions():
            q, qd = state()
            c = pipe.command(sub["s"], q, qd).float().to(dev)[:, j2t]
            sub["s"] += 1
            if term._max_lead is not None:
                qt = term._entity.data.joint_pos[:, term._target_ids]
                c = qt + torch.clamp(c - qt, -term._max_lead, term._max_lead)
            term._entity.set_joint_position_target(c, joint_ids=term._target_ids)

        term.apply_actions = apply_actions
        _update = env.scene.update

        def update_and_observe(dt):
            _update(dt=dt)
            sub["t"] += env.physics_dt
            q, qd = state()
            pipe.observe(sub["t"], q.numpy(), qd.numpy(), act.current[:, a2j].double().cpu().numpy())

        env.scene.update = update_and_observe
        q0, _ = state()
        pipe.reset(range(E), q0)

    obs = wenv.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    steps = int(round(args.seconds / env.step_dt))
    prev = cube_yaw(env).clone()
    yaw_sum, near, dist_sum, shell_sum = 0.0, 0.0, 0.0, 0.0
    drops = torch.zeros(E, device=dev)
    pads = []
    V = args.video_envs
    vid = dict(qpos=[], mocap_pos=[], mocap_quat=[], turned=[], dist=[], pad=[])
    turned = torch.zeros(E, device=dev)
    t0 = time.time()
    with torch.no_grad():
        for t in range(steps):
            mean = policy(obs)
            if pipe is None:
                action = mean
            else:
                a, targets, prior = prop.candidates(mean)
                bias = robot.data.encoder_bias[:, term_ids]
                phys = (targets - bias.unsqueeze(1))[..., t2j].double().cpu()
                q, qd = state()
                goal = act._goal[:, a2j].double().cpu()
                clock, now = act._clock.clone(), act._tick_now.clone()
                ticks = []
                for _ in range(20):
                    clock = clock + dt
                    due = clock >= period
                    ticks.append(now | due)
                    clock = torch.where(due, clock - period, clock)
                    now = torch.zeros_like(now)
                ticks = torch.stack(ticks).unsqueeze(-1).cpu()
                tac = obs["actor"][:, tac_sl] / tac_scale
                F = tac.view(E, 4, 3).double().cpu()
                best = pipe.decide(q, qd, goal, ticks, F, phys, prior.double().cpu()).to(dev)
                action = a[torch.arange(E, device=dev), best]
                sub["s"] = 0
            obs, _, done, _ = wenv.step(action)
            done = done.bool()
            if pipe is not None and bool(done.any()):
                q, _ = state()
                pipe.reset(done.nonzero().flatten().tolist(), q)
            yaw = cube_yaw(env)
            dyaw = torch.where(done, torch.zeros_like(yaw), wrap_to_pi(yaw - prev))
            prev = yaw.clone()
            yaw_sum += float(dyaw.mean())
            turned = torch.where(done, torch.zeros_like(turned), turned + dyaw)
            drops += (env.reset_terminated.bool() & done).float()
            dist = T.cube_home_distance(env, HOME)
            near += float((dist < 0.02).float().mean())
            dist_sum += float(dist.mean())
            fpad = T.update_readings(env).f_true.norm(dim=-1)
            pads.append(fpad.flatten().cpu())
            shell = env.scene.sensors[T.SHELL_SENSOR].data.force.norm(dim=-1).amax(-1)
            shell_sum += float((shell > 0.3).float().mean())
            if V:
                d = env.sim.data
                vid["qpos"].append(d.qpos[:V].cpu().numpy())
                if m.nmocap:
                    vid["mocap_pos"].append(d.mocap_pos[:V].cpu().numpy())
                    vid["mocap_quat"].append(d.mocap_quat[:V].cpu().numpy())
                vid["turned"].append(turned[:V].cpu().numpy())
                vid["dist"].append(dist[:V].cpu().numpy())
                vid["pad"].append(fpad[:V].cpu().numpy())
    pads = torch.cat(pads)
    res = dict(arm=arm, scenario=args.scenario, envs=E, seconds=args.seconds,
               yaw_rate_ccw=yaw_sum / steps / env.step_dt,
               drops_per_env_min=float(drops.sum()) / E / (args.seconds / 60.0),
               share_envs_dropped=float((drops > 0).float().mean()),
               time_within_2cm=near / steps, mean_home_distance_m=dist_sum / steps,
               pad_force_p50_N=float(pads[pads > 0.05].median()) if (pads > 0.05).any() else 0.0,
               pad_force_p99_N=float(torch.quantile(pads[torch.randperm(len(pads))[:200000]], 0.99)),
               housing_contact_share=shell_sum / steps, wall_s=time.time() - t0)
    if pipe is not None:
        res["pipeline"] = pipe.summary()
    env.close()
    vid = {k: np.stack(v) for k, v in vid.items() if v}
    return res, vid


arms = args.arms.split(",")
results, videos = {}, {}
for arm in arms:
    r, v = run(arm)
    results[arm] = r
    (out / "results.json").write_text(json.dumps(results, indent=1))
    if v:
        np.savez_compressed(out / f"video_{arm}.npz", **v)
        videos[arm] = v
    pl = r.get("pipeline", {})
    print(f"[{arm:9s}] yaw {r['yaw_rate_ccw']:.3f} rad/s, drops/env-min {r['drops_per_env_min']:.3f}, "
          f"within 2 cm {100 * r['time_within_2cm']:.0f}%, pad p99 {r['pad_force_p99_N']:.1f} N"
          + (f", decide p95 {pl['decide_ms_p95']:.0f} ms, command p95 {pl['command_ms_p95']:.1f} ms, "
             f"holds {100 * pl['hold_share']:.1f}%, non-mean {100 * pl['nonmean_share']:.0f}%, "
             f"iLQR cost ratio {pl['ilqr_cost_ratio_median']:.2f}" if pl else "") + f" ({r['wall_s']:.0f} s)", flush=True)

# ------------------------------------------------------------------ side-by-side video
if args.video_envs and len(videos) >= 2:
    import mediapy
    from PIL import Image, ImageDraw

    def overlay(img, label, t, turned, dist, forces):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 34], fill=(0, 0, 0))
        dr.text((6, 3), label, fill=(255, 255, 255))
        dr.text((6, 18), f"t {t:5.1f} s   cube turned {np.degrees(turned):5.0f} deg   from HOME {1000 * dist:4.1f} mm",
                fill=(255, 220, 120))
        x0, y0, w, hmax, fmax = 8, im.height - 14, 22, 60, 10.0
        dr.rectangle([x0 - 4, y0 - hmax - 16, x0 + 4 * (w + 6), y0 + 12], fill=(0, 0, 0))
        dr.text((x0, y0 - hmax - 14), "pad N", fill=(255, 255, 255))
        for i, (lab, f) in enumerate(zip("IMRT", forces)):
            x = x0 + i * (w + 6)
            h = hmax * min(f, fmax) / fmax
            dr.rectangle([x, y0 - h, x + w, y0], fill=(80, 200, 120) if f < 6 else (230, 60, 60))
            dr.text((x + 7, y0 + 1), lab, fill=(200, 200, 200))
        y6 = y0 - hmax * 6 / fmax
        dr.line([x0 - 2, y6, x0 + 4 * (w + 6) - 4, y6], fill=(230, 60, 60), width=1)
        return np.asarray(im)

    show = arms[:2]
    label = {"T": "PPO alone (states from the world)", "TC_ID": "PPO + identified model + controller",
             "TC_G": "PPO + gear_2026_10 + controller", "TC_ID_K1": "PPO mean + identified controller"}
    m = mujoco.MjModel.from_binary_path(str(out / "model.mjb"))
    d = mujoco.MjData(m)
    S = args.video_size
    ren = mujoco.Renderer(m, S, S)
    cube_body = m.body("cube/cube").id
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 200, -40, 0.42
    look = {}
    frames = []
    n = min(len(videos[a]["qpos"]) for a in show)
    for t in range(n):
        rows = []
        for e in range(args.video_envs):
            cols = []
            for arm in show:
                v = videos[arm]
                d.qpos[:] = v["qpos"][t, e]
                if m.nmocap and "mocap_pos" in v:
                    d.mocap_pos[:] = v["mocap_pos"][t, e]
                    d.mocap_quat[:] = v["mocap_quat"][t, e]
                mujoco.mj_forward(m, d)
                if (arm, e) not in look:
                    look[(arm, e)] = d.xpos[cube_body].copy()
                cam.lookat[:] = look[(arm, e)]
                ren.update_scene(d, cam)
                img = ren.render()
                cols.append(overlay(img, f"{label.get(arm, arm)}   (env {e})", (t + 1) * 0.05,
                                          float(v["turned"][t, e]), float(v["dist"][t, e]), v["pad"][t, e]))
            rows.append(np.concatenate(cols, 1))
        frames.append(np.concatenate(rows, 0))
    ren.close()
    mediapy.write_video(str(out / f"compare_{show[0]}_vs_{show[1]}.mp4"), frames, fps=20)
    print(f"[video] {out / f'compare_{show[0]}_vs_{show[1]}.mp4'} ({len(frames)} frames)")
