"""Cube rotation on the palm of the Inspire hand in MuJoCo: CEM-MPC on our learned real-hand servo model + MuJoCo contact physics.

Task (experiment 04, ported from Isaac to MuJoCo): the hand is palm up, a 4 cm / 30 g cube lies near the finger bases; turn the cube
about the vertical axis by a goal angle (default +-10..30 deg) without dropping it. Success: |yaw error| < 5.7 deg (0.1 rad) with the
cube on the palm.

Hand model ("our best model"): the R1 fit of the real RH56E2 with the PACE-style command delay (servo_model_ext '+delay': 87 ms
delay, identified K, D, inertia, torque cap and speed limits; 0.69 deg held-out error on the real hand). Each 20 Hz step the model
predicts where each servo goes from its measured state and the commands in flight; that prediction is the target of a stiff,
torque-capped MuJoCo position actuator, ramped over the 25 physics substeps. So in free space the simulated hand moves like the
identified real hand, and against the cube it pushes with a bounded force (the servo stalls), while MuJoCo resolves the contacts.

Planner: CEM-MPC (exp 04 settings): 4 held-target knots over a 1.2 s horizon, re-solved every
3 steps (0.15 s). Each candidate is rolled out in MuJoCo (mujoco.rollout, multi-threaded) from a copy of the live state, with the same
learned servo layer in the loop, and scored on the cube: yaw error over the horizon (+2x terminal) + drop penalty + off-centre penalty
+ command smoothness.

Usage (Mac):  .venv_mac/bin/mjpython INSPIRE/sim_mujoco/inspire_cube.py                 # viewer, goals +20,-20,+30,-30 deg
              .venv_mac/bin/python  INSPIRE/sim_mujoco/inspire_cube.py --headless --episodes 12   # success rate, no window
              ... --record out.mp4                                                        # also save a video (headless)
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import mujoco
from mujoco import rollout as mjr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import inspire_mjcf as M
from inspire_dynamics import servo_model_ext as se

CONTROL_DT = 0.05
DEFAULT_RUN = ROOT / "artifacts/exp05/r1_explore/20261128_155252"


# ---------------------------------------------------------------------------------------------------------- learned servo layer
class ServoLayer:
    """The learned real-hand servo model, batched over B hands. State: commands in flight (B, KD, 6) rad."""

    def __init__(self, run=DEFAULT_RUN, variant="+delay"):
        FX = torch.load(Path(run) / "ext_fit/fits_ext.pt", weights_only=False)[variant]
        z = np.load(Path(run) / "explore.npz")
        self.th, self.delay, self.sw = FX["theta"].double(), FX["delay"].double(), FX["switches"]
        self.lo, self.hi = torch.tensor(z["lo"]).double(), torch.tensor(z["hi"]).double()
        self.delay_ms = float(self.delay[0]) * 1000
        torch.set_num_threads(1)

    def predict(self, p, v, hist, a):
        """p, v, a (B, 6) rad / rad/s; hist (B, KD, 6). Returns the predicted servo positions after one 20 Hz step (B, 6)."""
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))[None]
        pn, _ = se.step(self.th, self.delay, t(p), t(v), t(hist), t(a), self.lo, self.hi, **self.sw)
        return pn[0].numpy()


# ---------------------------------------------------------------------------------------------------------- scene helpers
def yaw_of(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class CubeWorld:
    SUB = 25                                                     # 2 ms physics, 50 ms control

    def __init__(self, servo: ServoLayer, nb=24, threads=None, **scene):
        self.m = M.load(**scene)
        self.d = mujoco.MjData(self.m)
        self.servo, self.nb = servo, nb
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in M.ACTUATED])
        self.vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in M.ACTUATED])
        self.cq = m.jnt_qposadr[m.joint("cube").id]
        self.lo, self.hi = servo.lo.numpy(), servo.hi.numpy()
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.ns = mujoco.mj_stateSize(m, self.spec)
        o_t = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_TIME)
        self.o_q = o_t; self.o_v = o_t + m.nq
        self.rdata = [mujoco.MjData(m) for _ in range(threads or 12)]
        self.pool = mjr.Rollout(nthread=len(self.rdata))
        self.hist = np.zeros((se.KD, 6)); self.ref = np.zeros(6)
        self.goal_mocap = m.body("goal").mocapid[0]

    # ----- live hand
    def reset(self, settle_steps=30, rng=None):
        mujoco.mj_resetData(self.m, self.d)
        if rng is not None:                                      # small random spawn offset (benchmark variety)
            self.d.qpos[self.cq:self.cq + 2] += rng.uniform(-0.004, 0.004, 2)
            a = rng.uniform(-0.3, 0.3); self.d.qpos[self.cq + 3:self.cq + 7] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        mujoco.mj_forward(self.m, self.d)
        self.hist[:] = 0; self.ref[:] = 0
        for _ in range(settle_steps):
            self.step(np.zeros(6))
        self.d.time = 0.0
        self.spawn_xy = self.d.qpos[self.cq:self.cq + 2].copy(); self.rest_z = float(self.d.qpos[self.cq + 2])

    def p(self):
        return self.d.qpos[self.qadr].copy()

    def cube(self):
        return self.d.qpos[self.cq:self.cq + 7].copy()

    def step(self, a, on_substep=None):
        a = np.clip(a, self.lo, self.hi)
        p, v = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
        r = self.servo.predict(p[None], v[None], self.hist[None], a[None])[0]
        r0 = self.ref.copy()
        for s in range(self.SUB):
            self.d.ctrl[:] = r0 + (r - r0) * (s + 1) / self.SUB
            mujoco.mj_step(self.m, self.d)
            if on_substep: on_substep(s)
        self.ref = r; self.hist = np.concatenate([self.hist[1:], a[None]], 0)

    def dropped(self, c):
        off = np.hypot(c[..., 0] - self.spawn_xy[0], c[..., 1] - self.spawn_xy[1])
        return (c[..., 2] < self.rest_z - 0.012) | (off > 0.045), off

    def set_goal_marker(self, yaw):
        c = self.cube()
        self.d.mocap_pos[self.goal_mocap] = [c[0], c[1], c[2] + 0.0005]
        self.d.mocap_quat[self.goal_mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    # ----- planner rollouts
    def rollout(self, U):
        """U (NB, H, 6) rad targets. Rolls each candidate out from the live state with the learned servo layer; returns the cube
        poses after every control step (NB, H, 7)."""
        NB, Hh, _ = U.shape
        s0 = np.empty(self.ns); mujoco.mj_getState(self.m, self.d, s0, self.spec)
        S = np.repeat(s0[None], NB, 0); hist = np.repeat(self.hist[None], NB, 0); ref = np.repeat(self.ref[None], NB, 0)
        frac = (np.arange(self.SUB) + 1)[None, :, None] / self.SUB
        out = np.empty((NB, Hh, 7))
        for t in range(Hh):
            p = S[:, self.o_q + self.qadr]; v = S[:, self.o_v + self.vadr]; a = np.clip(U[:, t], self.lo, self.hi)
            r = self.servo.predict(p, v, hist, a)
            ctrl = ref[:, None] + (r - ref)[:, None] * frac                          # (NB, SUB, 6)
            st, _ = self.pool.rollout(self.m, self.rdata, S, ctrl, nstep=self.SUB)
            S = st[:, -1]; ref = r; hist = np.concatenate([hist[:, 1:], a[:, None]], 1)
            out[:, t] = S[:, self.o_q + self.cq:self.o_q + self.cq + 7]
        return out


# ---------------------------------------------------------------------------------------------------------- CEM-MPC
class CubeCEM:
    def __init__(self, world: CubeWorld, H=40, nb=32, iters=3, elite=4, seed=0, uniform=0.5):
        self.w, self.H, self.nb, self.iters, self.elite, self.uniform = world, H, nb, iters, elite, uniform
        self.rng = np.random.default_rng(seed); self.mean = None
        lo, hi = world.lo, world.hi; self.lo, self.hi = lo, hi; self.std0 = 0.25 * (hi - lo)
        t = np.arange(H); sp = H / 4; pos = (np.arange(4) + 1) * sp - 1
        W = np.clip(1 - np.abs(t[:, None] - pos[None]) / sp, 0, None); W[: int(pos[0]) + 1, 0] = 1; W[int(pos[-1]):, -1] = 1
        self.Wk = W / W.sum(1, keepdims=True)                                         # (H, 4) knot interpolation (as exp 04)
        self.wt = np.full(H, 1.0 / H); self.wt[-1] += 2.0

    def reset(self):
        self.mean = None

    def cost(self, C, U, goal, prev):
        yw = np.abs(wrap(yaw_of(C[..., 3:7]) - goal)); drop, off = self.w.dropped(C)
        J = (yw * self.wt).sum(-1) + 10.0 * drop.any(-1) + (np.clip(off - 0.02, 0, None) / 0.02 * self.wt).sum(-1)
        dU = np.diff(np.concatenate([np.repeat(prev[None, None], U.shape[0], 0), U], 1), axis=1)
        return J + 1e-3 * np.degrees(dU).__pow__(2).mean((1, 2))

    def plan(self, goal, prev):
        if self.mean is None: self.mean = np.repeat(prev[None], 4, 0)
        mean, std = self.mean.copy(), np.repeat(self.std0[None], 4, 0)
        best = (np.inf, None, None)
        for _ in range(self.iters):
            K = mean[None] + std[None] * self.rng.standard_normal((self.nb, 4, 6))
            nu = int(self.nb * self.uniform)                       # global samples: uniform held targets (reach the cube from far)
            if nu: K[-nu:] = self.lo + self.rng.uniform(0, 1, (nu, 4, 6)) * (self.rng.uniform(0, 1, (nu, 1, 6)) < 0.5) * (self.hi - self.lo)
            K[0] = prev[None]; K[1] = mean; K = np.clip(K, self.lo, self.hi)
            U = np.einsum("tk,nkd->ntd", self.Wk, K)
            C = self.w.rollout(U); J = self.cost(C, U, goal, prev)
            el = np.argsort(J)[: self.elite]; mean = K[el].mean(0); std = np.maximum(K[el].std(0), 0.02)
            if J[el[0]] < best[0]: best = (float(J[el[0]]), K[el[0]].copy(), U[el[0]].copy())
        self.mean = np.concatenate([best[1][1:], best[1][-1:]], 0)
        return best[2], best[0]


# ---------------------------------------------------------------------------------------------------------- episode
def run_episode(world, cem, goal_rel, seconds=10.0, tol=math.radians(5.7), hold_after=1.0, rng=None, on_step=None, replan=3):
    world.reset(rng=rng); cem.reset()
    y0 = float(yaw_of(world.cube()[3:7])); goal = wrap(y0 + goal_rel); world.set_goal_marker(goal)
    prev = np.zeros(6); queue = None; plan_ms = []; reached_t = None; dropped = False; info = {}
    steps = int(seconds / CONTROL_DT); log = []
    for k in range(steps):
        if k % replan == 0:
            t0 = time.perf_counter(); queue, J = cem.plan(goal, prev); plan_ms.append((time.perf_counter() - t0) * 1000)
        a = queue[k % replan]
        c = world.cube(); err = float(wrap(yaw_of(c[3:7]) - goal)); dr, _ = world.dropped(c)
        info = dict(k=k, t=k * CONTROL_DT, goal=goal_rel, yaw_rel=float(wrap(yaw_of(c[3:7]) - y0)), err=err, plan_ms=plan_ms[-1],
                    reached=reached_t is not None, dropped=bool(dr), p=world.p(), cmd=a)
        log.append((k * CONTROL_DT, info["yaw_rel"], err))
        if on_step and on_step(info) is False:
            break
        world.step(a); prev = a
        world.set_goal_marker(goal)
        c = world.cube(); err = abs(float(wrap(yaw_of(c[3:7]) - goal))); dr, _ = world.dropped(c)
        if dr: dropped = True; break
        if err < tol and reached_t is None: reached_t = (k + 1) * CONTROL_DT
        if reached_t is not None and (k + 1) * CONTROL_DT >= reached_t + hold_after: break
    c = world.cube(); fin = abs(float(wrap(yaw_of(c[3:7]) - goal)))
    return dict(goal_deg=math.degrees(goal_rel), success=reached_t is not None and not dropped, t_reach=reached_t, dropped=dropped,
                final_err_deg=math.degrees(fin), plan_ms_median=float(np.median(plan_ms)), log=log)


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=str(DEFAULT_RUN), help="R1 run with ext_fit/fits_ext.pt (the learned model)")
    ap.add_argument("--goals", default="20,-20,30,-30", help="goal yaw changes, deg (cycled)")
    ap.add_argument("--episodes", type=int, default=0, help="0 = run the goal list once (viewer), else this many episodes")
    ap.add_argument("--headless", action="store_true"); ap.add_argument("--record", default="")
    ap.add_argument("--seconds", type=float, default=10.0); ap.add_argument("--nb", type=int, default=32); ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=40); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--loop", action="store_true", help="viewer: repeat the goal list until closed")
    ap.add_argument("--out", default="", help="write results JSON here")
    args = ap.parse_args()
    servo = ServoLayer(args.run)
    world = CubeWorld(servo, nb=args.nb); cem = CubeCEM(world, H=args.horizon, nb=args.nb, iters=args.iters, seed=args.seed)
    goals = [math.radians(float(g)) for g in args.goals.split(",")]
    n = args.episodes or len(goals); rng = np.random.default_rng(args.seed)
    print(f"learned servo model: {args.run} (+delay, {servo.delay_ms:.0f} ms); CEM {args.nb} x {args.iters}, horizon {args.horizon * CONTROL_DT:.1f} s", flush=True)
    results = []

    if args.headless:
        frames = []; rend = None
        if args.record:
            rend = mujoco.Renderer(world.m, 720, 1280); cam = _cam()
        for i in range(n):
            def on_step(info, i=i):
                if rend is not None and info["k"] % 1 == 0:
                    rend.update_scene(world.d, cam); frames.append(_overlay(rend.render(), info, i, n))
            r = run_episode(world, cem, goals[i % len(goals)], args.seconds, rng=rng if args.episodes else None, on_step=on_step)
            results.append(r); _print(i, r)
        if rend is not None:
            _save_video(frames, args.record)
    else:
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(world.m, world.d, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:] = [-0.09, 0.0, 0.51]; v.cam.distance = 0.40; v.cam.azimuth = 205; v.cam.elevation = -32
            v.opt.geomgroup[3] = 0
            i = 0; wall0 = [time.perf_counter()]; t_sim0 = [0.0]
            while v.is_running() and (i < n or args.loop):
                g = goals[i % len(goals)]

                def on_step(info, i=i):
                    if not v.is_running(): return False
                    status = "REACHED" if info["reached"] else ("DROPPED" if info["dropped"] else "turning")
                    v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "Inspire RH56 - cube rotation (MuJoCo)\nPlanner\nHand model\nEpisode\nGoal\nCube yaw\nError\nCEM solve\nStatus",
                                  f"\nCEM-MPC, {args.nb} x {args.iters} MuJoCo rollouts, {args.horizon * CONTROL_DT:.1f} s horizon\n"
                                  f"learned real-hand servo model ({servo.delay_ms:.0f} ms delay)\n"
                                  f"{i + 1}  (t = {info['t']:.1f} s)\n{math.degrees(info['goal']):+.0f} deg\n{math.degrees(info['yaw_rel']):+.1f} deg\n"
                                  f"{math.degrees(abs(info['err'])):.1f} deg\n{info['plan_ms']:.0f} ms\n{status}")])
                    _figure(v, info)
                    v.sync()
                    return True

                def pace(s):                                   # render a few times per control step, roughly real time
                    if s % 8 == 7:
                        with v.lock(): pass
                        v.sync()
                orig = world.step
                world.step = lambda a, on_substep=None: orig(a, pace)
                r = run_episode(world, cem, g, args.seconds, on_step=on_step)
                world.step = orig
                results.append(r); _print(i, r); i += 1
                t_end = time.perf_counter() + 1.5
                while v.is_running() and time.perf_counter() < t_end:
                    v.sync(); time.sleep(0.03)
    ok = [r["success"] for r in results]
    summary = dict(episodes=len(results), success=float(np.mean(ok)) if ok else None, drops=int(sum(r["dropped"] for r in results)),
                   t_reach_median=float(np.median([r["t_reach"] for r in results if r["t_reach"]])) if any(r["t_reach"] for r in results) else None,
                   plan_ms_median=float(np.median([r["plan_ms_median"] for r in results])) if results else None)
    print("SUMMARY", json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(args=vars(args), summary=summary, episodes=[{k: v for k, v in r.items() if k != "log"} for r in results]), open(args.out, "w"), indent=1)


_FIG = {}


def _figure(v, info):
    """Live plot in the viewer: cube yaw (orange) and goal (green) over the episode, bottom-right."""
    try:
        if "fig" not in _FIG or info["k"] == 0:
            f = mujoco.MjvFigure(); mujoco.mjv_defaultFigure(f)
            f.title = "cube yaw vs goal (deg)"; f.xlabel = "time (s)"; f.flg_extend = 1; f.gridsize = [5, 5]
            f.figurergba[:] = [0.08, 0.1, 0.14, 0.85]; f.panergba[:] = [0.08, 0.1, 0.14, 0.85]
            f.linergb[0] = [0.98, 0.55, 0.2]; f.linergb[1] = [0.25, 0.85, 0.5]; f.linewidth = 2.5
            f.linename[0] = "cube"; f.linename[1] = "goal"; f.range[0] = [0, 10]; f.range[1] = [-35, 35]
            _FIG.update(fig=f, t=[], y=[], g=[])
        f = _FIG["fig"]; _FIG["t"].append(info["t"]); _FIG["y"].append(math.degrees(info["yaw_rel"])); _FIG["g"].append(math.degrees(info["goal"]))
        n = min(len(_FIG["t"]), mujoco.mjMAXLINEPNT)
        for li, key in ((0, "y"), (1, "g")):
            f.linepnt[li] = n
            for j in range(n):
                f.linedata[li][2 * j] = _FIG["t"][-n + j]; f.linedata[li][2 * j + 1] = _FIG[key][-n + j]
        W, Hh = v.viewport.width, v.viewport.height
        v.set_figures([(mujoco.MjrRect(W - int(W * 0.34), 0, int(W * 0.34), int(Hh * 0.34)), f)])
    except Exception:
        pass


def _print(i, r):
    print(f"episode {i + 1:2d}: goal {r['goal_deg']:+5.0f} deg  {'SUCCESS' if r['success'] else ('DROPPED' if r['dropped'] else 'not reached')}"
          f"  t={r['t_reach'] if r['t_reach'] is None else round(r['t_reach'], 2)} s  final error {r['final_err_deg']:.1f} deg"
          f"  CEM {r['plan_ms_median']:.0f} ms", flush=True)


def _cam():
    cam = mujoco.MjvCamera(); cam.lookat[:] = [-0.09, 0.0, 0.51]; cam.distance = 0.40; cam.azimuth = 205; cam.elevation = -32
    return cam


def _overlay(img, info, i, n):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    txt = (f"episode {i + 1}/{n}   goal {math.degrees(info['goal']):+.0f} deg   cube {math.degrees(info['yaw_rel']):+.1f} deg   "
           f"error {math.degrees(abs(info['err'])):.1f} deg   t {info['t']:.1f} s" + ("   REACHED" if info["reached"] else ""))
    dr.rectangle([0, 0, im.width, 28], fill=(20, 20, 20)); dr.text((10, 8), txt, fill=(255, 255, 255))
    return np.asarray(im)


def _save_video(frames, path):
    import imageio.v2 as iio
    iio.mimsave(path, frames, fps=20, macro_block_size=1); print("video:", path, flush=True)


if __name__ == "__main__":
    main()
