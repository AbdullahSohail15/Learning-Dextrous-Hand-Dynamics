"""MuJoCo port of GitHub's Inspire experiment 03 (commit 59b3aa9)."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("INSPIRE", "SHADOW")]
from inspire_dynamics import control as C
from inspire_dynamics.torch_kin import InspireKin, PAIRS
from shadow_dynamics.rrt_connect import PathFollower

ASSET = ROOT / "INSPIRE/assets/inspire_hand"
META = json.loads((ASSET / "inspire_hand_right_meta.json").read_text())
ACTUATED = META["actuated"]
CONTROL_DT = 0.05
SUBSTEPS = 25


def build_model(*, position_actuators=False):
    """Compile the benchmark URDF and add constraints for its mimic joints."""
    urdf = ET.parse(ASSET / "inspire_hand_right.urdf").getroot()
    options = ET.SubElement(urdf, "mujoco")
    ET.SubElement(options, "compiler", strippath="false", fusestatic="false", discardvisual="false")
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", str(ASSET / mesh.get("filename")))
    source_model = mujoco.MjModel.from_xml_string(ET.tostring(urdf, encoding="unicode"))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "hand.xml"
        mujoco.mj_saveLastXML(str(path), source_model)
        root = ET.parse(path).getroot()
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(CONTROL_DT / SUBSTEPS))
    option.set("integrator", "implicitfast")
    equality = ET.SubElement(root, "equality")
    for name, coupling in META["coupling"].items():
        ET.SubElement(equality, "joint", joint1=name, joint2=coupling["source"],
                      polycoef=f'{coupling["offset"]} {coupling["multiplier"]} 0 0 0',
                      solref="0.004 1")
    contact = ET.SubElement(root, "contact")
    collision_geoms = {}
    for body in root.findall(".//body"):
        names = []
        for index, geom in enumerate(body.findall("geom")):
            if geom.get("contype", "1") == "0":
                continue
            name = f"{body.get('name')}_collision_{index}"
            geom.set("name", name)
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            names.append(name)
        collision_geoms[body.get("name")] = names
    # Use the benchmark's checked link pairs and skip mechanically adjacent overlaps.
    for first, second in PAIRS:
        for geom1 in collision_geoms.get(first, []):
            for geom2 in collision_geoms.get(second, []):
                ET.SubElement(contact, "pair", geom1=geom1, geom2=geom2)
    if position_actuators:
        actuator = ET.SubElement(root, "actuator")
        for name in ACTUATED:
            ET.SubElement(actuator, "position", joint=name, kp="1", kv="1",
                          forcelimited="true", forcerange="-1 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def true_hand_params(seed=0):
    # Same seeded parameters and draw order as the Isaac benchmark.
    generator = torch.Generator().manual_seed(1000 + seed)

    def uniform(low, high, count=6):
        return low + (high - low) * torch.rand(count, generator=generator)

    speed_scale = torch.cat((uniform(.5, .9, 1), uniform(.7, 1.1, 1), uniform(.7, 1, 4)))
    limits = [META["spec_limits"][name] for name in ACTUATED]
    return (10 * uniform(.6, 1.6), .07 * uniform(.6, 1.6), .0001 * uniform(.5, 2),
            torch.tensor([lim["effort"] for lim in limits]) * uniform(.7, 1.2),
            torch.tensor([lim["velocity"] for lim in limits]) * speed_scale)


class MuJoCoHand:
    def __init__(self, count, *, rate_limit_targets=False):
        self.model = build_model(position_actuators=rate_limit_targets)
        self.names = ACTUATED + list(META["coupling"])
        self.q = [self.model.joint(name).qposadr.item() for name in self.names]
        self.dof = [self.model.joint(name).dofadr.item() for name in ACTUATED]
        ranges = np.array([self.model.joint(name).range for name in ACTUATED])
        self.lo, self.hi = torch.tensor(ranges.T, dtype=torch.float32)
        self.k, self.damping, armature, self.effort, self.speed = (
            value.numpy() for value in true_hand_params()
        )
        self.model.dof_armature[self.dof] = armature
        self.envs = [mujoco.MjData(self.model) for _ in range(count)]
        self.setpoints = np.zeros((count, len(ACTUATED))) if rate_limit_targets else None
        if rate_limit_targets:
            self.model.actuator_gainprm[:, 0] = self.k
            self.model.actuator_biasprm[:, 1] = -self.k
            self.model.actuator_biasprm[:, 2] = -self.damping
            self.model.actuator_forcerange[:, 0] = -self.effort
            self.model.actuator_forcerange[:, 1] = self.effort

    def reset(self, starts):
        for index, (data, angles) in enumerate(zip(self.envs, starts.numpy())):
            mujoco.mj_resetData(self.model, data)
            data.qpos[self.q[:6]] = angles
            for address, coupling in zip(self.q[6:], META["coupling"].values()):
                parent = angles[ACTUATED.index(coupling["source"])]
                data.qpos[address] = parent * coupling["multiplier"] + coupling["offset"]
            if self.setpoints is not None:
                self.setpoints[index] = angles
                data.ctrl[:] = angles
            mujoco.mj_forward(self.model, data)

    def advance(self, targets, *, observe=None):
        targets = targets.clamp(self.lo, self.hi).numpy()
        if self.setpoints is not None:
            max_delta = self.speed * self.model.opt.timestep
            for data, target, setpoint in zip(self.envs, targets, self.setpoints):
                for _ in range(SUBSTEPS):
                    setpoint += np.clip(target - setpoint, -max_delta, max_delta)
                    data.ctrl[:] = setpoint
                    mujoco.mj_step(self.model, data)
                    if observe is not None:
                        observe(data)
            return
        for data, target in zip(self.envs, targets):
            for _ in range(SUBSTEPS):
                velocity = data.qvel[self.dof]
                error = target - data.qpos[self.q[:6]]
                torque = self.k * error - self.damping * velocity
                data.qfrc_applied[self.dof] = np.clip(torque, -self.effort, self.effort)
                mujoco.mj_step(self.model, data)
                data.qvel[self.dof] = np.clip(data.qvel[self.dof], -self.speed, self.speed)
                if observe is not None:
                    observe(data)

    def state(self):
        positions = torch.tensor(np.stack([data.qpos[self.q] for data in self.envs]), dtype=torch.float32)
        return {"q": positions, "qa": positions[:, :6]}


def replay(path, run, seed, task):
    import mujoco.viewer

    with np.load(path) as traces:
        series = traces[f"{run}__{seed}"]
        if not 0 <= task < len(series):
            raise ValueError(f"Task must be between 0 and {len(series) - 1}")
        frames = series[task]
        names = traces["joint_names"]
    model = build_model()
    data = mujoco.MjData(model)
    addresses = [model.joint(str(name)).qposadr.item() for name in names]
    data.qpos[addresses] = frames[0]
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = model.stat.center
            viewer.cam.distance = model.stat.extent * 1.5
        started = time.monotonic()
        while viewer.is_running():
            elapsed = (time.monotonic() - started) % (len(frames) * CONTROL_DT + 1)
            frame = min(len(frames) - 1, int(elapsed / CONTROL_DT))
            with viewer.lock():
                data.qpos[addresses] = frames[frame]
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.02)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", help="Directory for benchmark results and traces")
    mode.add_argument("--replay", type=Path, help="Open a saved traces.npz in the MuJoCo viewer")
    ap.add_argument("--replay-run", default="full")
    ap.add_argument("--replay-seed", type=int, default=0)
    ap.add_argument("--replay-task", type=int, default=0)
    ap.add_argument("--fits", default=str(ROOT / "INSPIRE/artifacts/exp02/explore/fits.pt"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--replan", type=int, default=3)
    ap.add_argument("--runs", default="full")
    ap.add_argument("--lookahead", type=float, default=20.0)
    ap.add_argument("--stall-s", type=float, default=1.0)
    ap.add_argument("--task-set", default="crossing", choices=["standard", "crossing"])
    ap.add_argument("--joint-tol", type=float, default=2.0)
    ap.add_argument("--tip-tol", type=float, default=5.0)
    ap.add_argument("--max-tasks", type=int, choices=range(1, 121), metavar="1-120")
    args = ap.parse_args()
    if args.replay:
        replay(args.replay, args.replay_run, args.replay_seed, args.replay_task)
        return
    torch.set_num_threads(1)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False); dev = "cpu"; HZ = 20
    LIB = json.load(open(ASSET / "gesture_library.json"))["gestures"]; GN = list(LIB)
    F = torch.load(args.fits, map_location="cpu", weights_only=False); TH = dict(CL=F["fits"]["CL"][-1]["theta"][0:1].to(dev), N0=F["th_N0"][None].to(dev), TRUE=F["th_true"][0:1].to(dev))
    kin = InspireKin(dev)
    CROSS = []
    if args.task_set == "crossing":   # every ordered library pair whose straight servo-space line collides (> 0.5 mm, checked every 1 deg)
        for a_ in GN:
            for b_ in GN:
                if a_ == b_: continue
                A0, B0 = torch.tensor(LIB[a_]["a"], device=dev), torch.tensor(LIB[b_]["a"], device=dev)
                n_ = int(max(2, (B0 - A0).abs().max() / 0.0175)); L_ = A0 + torch.linspace(0, 1, n_, device=dev)[:, None] * (B0 - A0)
                if kin.penetration(L_).max() > 5e-4: CROSS.append((a_, b_))
        print("crossing pairs", len(CROSS), CROSS, flush=True)
    E = args.max_tasks or len(GN) * 10
    S = MuJoCoHand(E)
    lo, hi = S.lo, S.hi
    lod, hid = lo / C.D2R, hi / C.D2R; steps = int(args.seconds * HZ); runs = args.runs.split(",")



    def tasks_for(seed):
        if args.task_set == "crossing":   # the colliding library pairs, then random contact-free starts whose straight line to a goal hits > 2 mm
            S0 = [LIB[a_]["a"] for a_, b_ in CROSS]; G0 = [LIB[b_]["a"] for a_, b_ in CROSS]; meta = [(b_, a_) for a_, b_ in CROSS]
            S0, G0, meta = S0[:E], G0[:E], meta[:E]
            rng = np.random.default_rng(500 + seed)
            while len(S0) < E:
                a = torch.tensor(rng.uniform(lo.cpu(), hi.cpu()), dtype=torch.float32, device=dev); gname = GN[int(rng.integers(len(GN)))]; b = torch.tensor(LIB[gname]["a"], device=dev)
                if -kin.depth(a[None]).amax() < 0.002: continue
                L_ = a + torch.linspace(0, 1, 60, device=dev)[:, None] * (b - a)
                if kin.penetration(L_).max() > 2e-3: S0.append(a.tolist()); G0.append(LIB[gname]["a"]); meta.append((gname, "random_crossing"))
            return torch.tensor(S0[:E], dtype=torch.float32, device=dev), torch.tensor(G0[:E], dtype=torch.float32, device=dev), meta[:E]
        rng = np.random.default_rng(100 + seed); S0, G0, meta = [], [], []
        for gi, g in enumerate(GN):
            others = rng.choice([o for o in GN if o != g], 5, replace=False)
            for o in others: S0.append(LIB[o]["a"]); G0.append(LIB[g]["a"]); meta.append((g, str(o)))
            k = 0
            while k < 5:
                a = rng.uniform(lo.cpu(), hi.cpu())
                if -kin.depth(torch.tensor(a, dtype=torch.float32, device=dev)[None]).amax() >= 0.002: S0.append(a.tolist()); G0.append(LIB[g]["a"]); meta.append((g, "random")); k += 1
        return torch.tensor(S0[:E], dtype=torch.float32, device=dev), torch.tensor(G0[:E], dtype=torch.float32, device=dev), meta[:E]


    def run(name, seed, S0, G0):
        mlab = "N0" if name.endswith("_N0") else ("TRUE" if name.endswith("_TRUE") else "CL"); base = name.rsplit("_", 1)[0] if mlab != "CL" else name
        f = C.ModelStep(TH[mlab], lo, hi); glob = base.startswith("rrt") or base == "full"; loc = "ilqr" if ("ilqr" in base or base == "full") else ("cem" if "cem" in base else "direct")
        use_cbf = base in ("cem_cbf", "full"); goal = G0 / C.D2R
        S.reset(S0); x = torch.cat([S0 / C.D2R, torch.zeros_like(S0)], -1); prev = x[:, :6].clone()
        ctl = C.CEM(f, lod, hid, seed=seed) if loc == "cem" else (C.ILQR(f, lod, hid) if loc == "ilqr" else None)
        cbf = C.CBF(kin, f, lod, hid) if use_cbf else None
        tol = torch.tensor(np.maximum(kin.penetration(S0), kin.penetration(G0)) + 0.5e-3, dtype=torch.float32, device=dev)
        info = dict(plan_s=[], cbf_s=[], rrt_s=0.0, rrt_replans=0)
        if glob:
            rr = C.make_rrt(kin, lod.cpu().numpy(), hid.cpu().numpy(), seed=seed); t0 = time.time()
            paths, pinfo = rr.plan(S0.cpu().numpy() / C.D2R, goal.cpu().numpy()); info["rrt_s"] = time.time() - t0
            info.update(rrt_needed=int((~pinfo["straight"]).sum()), rrt_unsolved=int((~pinfo["solved"]).sum()))
            fol = PathFollower(paths, goal.cpu().numpy(), args.lookahead); last_err = np.full(E, np.inf)
        Q = [S.state()["q"].cpu()]; QA = [S0.cpu()]; queue = None
        fallback_by_task = np.zeros(E, dtype=int)
        for k in range(steps):
            p_deg = x[:, :6]
            if glob:
                sr = int(args.stall_s * HZ); err = (p_deg - goal).square().mean(1).sqrt().cpu().numpy()
                fb_now = cbf.last_fallback.cpu().numpy() if (cbf is not None and cbf.last_fallback is not None) else np.zeros(E, bool)
                fallback_by_task += fb_now
                if (k and k % sr == 0) or fb_now.any():
                    st = np.where((last_err - err < 0.5) & (err > args.joint_tol) & (fol.progress() < 0.98))[0] if (k and k % sr == 0) else np.zeros(0, int)
                    st = np.union1d(st, np.where(fb_now)[0]).astype(int); info["fallback_replans"] = info.get("fallback_replans", 0) + int(fb_now.sum())
                    if len(st):
                        t0 = time.time(); newp, _ = rr.plan(p_deg[st].cpu().numpy(), goal[st].cpu().numpy()); info["rrt_s"] += time.time() - t0; info["rrt_replans"] += len(st)
                        for j, i in enumerate(st): fol.set_path(int(i), newp[j], goal[i].cpu().numpy())
                    if k and k % sr == 0: last_err = err
                ref = torch.tensor(fol.reference(p_deg.cpu().numpy()), dtype=torch.float32, device=dev)
            else: ref = goal
            if loc == "direct": cmd = ref
            elif loc == "cem":
                if k % args.replan == 0:
                    t0 = time.time(); queue = ctl.plan(x, prev, ref); info["plan_s"].append(time.time() - t0)
                cmd = queue[:, k % args.replan]
            else:
                if k % args.replan == 0:
                    t0 = time.time(); ctl.plan(x, prev, ref, shift=args.replan if k else 0); info["plan_s"].append(time.time() - t0)
                cmd = ctl.feedback(k % args.replan, x)
            if cbf is not None:
                t0 = time.time(); cmd = cbf.filter(x, cmd, tol); info["cbf_s"].append(time.time() - t0)
            S.advance(cmd * C.D2R); st_ = S.state(); pn = st_["qa"] / C.D2R
            x = torch.cat([pn, (pn - x[:, :6]) / CONTROL_DT], -1); prev = cmd
            Q.append(st_["q"].cpu()); QA.append(st_["qa"].cpu())
        QA = torch.stack(QA, 1); Q = torch.stack(Q, 1)                                                     # (E, T+1, 6), (E, T+1, 12)
        jerr = ((QA - G0.cpu()[:, None]) / C.D2R).square().mean(-1).sqrt()
        tq = kin.tips(QA.reshape(-1, 6).to(dev)).view(E, -1, 5, 3); tg = kin.tips(G0); terr = ((tq - tg[:, None]).norm(dim=-1).mean(-1) * 1000).cpu()
        pen = torch.tensor(kin.penetration(QA.reshape(-1, 6).to(dev)).reshape(E, -1))
        ok = jerr < args.joint_tol; t_tol = torch.where(ok.any(1), ok.float().argmax(1).float() / HZ, torch.full((E,), float("nan")))
        r = dict(final_rmse=jerr[:, -1].numpy(), final_tip_mm=terr[:, -1].numpy(), contact_frac=(pen > 0).float().mean(1).numpy(), deep_frac=(pen > 2e-3).float().mean(1).numpy(),
                 max_pen_mm=(pen.amax(1) * 1000).numpy(), time_to_tol=t_tol.numpy())
        summ = dict(success=float((r["final_rmse"] < args.joint_tol).mean()), success_tip=float((r["final_tip_mm"] < args.tip_tol).mean()),
                    rmse_mean=float(r["final_rmse"].mean()), contact_frac=float(r["contact_frac"].mean()), deep_frac=float(r["deep_frac"].mean()), time_to_tol_median=float(np.nanmedian(r["time_to_tol"])) if np.isfinite(r["time_to_tol"]).any() else None,
                    plan_ms_median=float(np.median(info["plan_s"]) * 1000) if info["plan_s"] else 0.0, cbf_ms_median=float(np.median(info["cbf_s"]) * 1000) if info["cbf_s"] else 0.0,
                    rrt_s=info["rrt_s"], rrt_replans=info["rrt_replans"], rrt_needed=info.get("rrt_needed", 0), rrt_unsolved=info.get("rrt_unsolved", 0))
        if cbf is not None:
            summ["cbf"] = dict(cbf.stats)
            summ["fallback_replans"] = info.get("fallback_replans", 0)
            had_fallback = fallback_by_task > 0
            summ["tasks_with_fallback"] = int(had_fallback.sum())
            summ["tasks_with_fallback_that_reached_goal"] = int(
                (had_fallback & (r["final_rmse"] < args.joint_tol)).sum()
            )
            r["fallback_replans"] = fallback_by_task
        return summ, r, Q.numpy().astype(np.float32)


    results, traces = {}, {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        S0, G0, meta = tasks_for(seed)
        for name in runs:
            t0 = time.time(); summ, r, Q = run(name, seed, S0, G0); summ["seconds"] = time.time() - t0
            results[f"{name}|{seed}"] = dict(summ, per_task={k: np.where(np.isfinite(v), v, -1.0).tolist() for k, v in r.items()}, meta=meta)
            traces[f"{name}|{seed}"] = Q
            print(f"RUN {name:12s} seed {seed}: success {summ['success']:.3f} tip {summ['success_tip']:.3f} rmse {summ['rmse_mean']:.2f} contact {summ['contact_frac']:.3f} "
                  f"plan {summ['plan_ms_median']:.1f} ms cbf {summ['cbf_ms_median']:.1f} ms rrt {summ['rrt_s']:.1f} s [{summ['seconds']:.0f} s]", flush=True)
            json.dump(dict(args=vars(args), gestures=GN, runs=results), open(out / "results.json", "w"), indent=1, allow_nan=False)

    np.savez_compressed(out / "traces.npz", **{k.replace("|", "__"): v for k, v in traces.items()}, joint_names=np.array(S.names))


if __name__ == "__main__":
    main()
