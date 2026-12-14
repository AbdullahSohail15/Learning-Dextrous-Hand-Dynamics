"""Demo: move the hand (real or simulated) to one gesture with one controller and measure it (shared by the GUI and the headless bench).

Metrics per run: success (final 6-servo RMSE < 2 deg), time to 2 deg RMSE, final RMSE, peak tared force, path length in servo space,
minimum thumb-finger hull clearance along the measured motion, planning time per solve (median / max), stack extras (RRT time and
waypoints, CBF corrections and fallbacks).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import control as C, servo_model_ext as se
from .real_hand import HandFaultError, CONTROL_DT


def run_to(H, ctl, G, goal, max_s=15.0, abort_g=350.0, on_step=None, should_stop=None, name=""):
    p = H.p.copy() if H.p is not None else H.read_p()
    ctl.reset_stats(); t_start = time.monotonic()
    wps = ctl.start(p, goal)
    res = dict(controller=ctl.name, gesture=name, start=np.degrees(p).round(1).tolist(), success=False, contact=False, stopped=False)
    if wps is None:
        res.update(error="no collision-free path"); return res, p
    wps = list(wps); res["waypoints"] = len(wps)
    pd = torch.tensor(p / C.D2R, dtype=torch.float32); hist = [pd.clone() for _ in range(se.KD)]
    x = torch.cat([pd, torch.zeros(6)] + hist)[None]; prev = pd[None].clone()
    P, F_, k = [p.copy()], [], 0; wp_t0 = time.monotonic(); t2 = None; gd = torch.tensor(goal / C.D2R, dtype=torch.float32)[None]
    while wps:
        if should_stop and should_stop():
            res["stopped"] = True; break
        ref = torch.tensor(wps[0] / C.D2R, dtype=torch.float32)[None]
        cmd = ctl.command(k, x, prev, ref)
        a = (cmd[0] * C.D2R).numpy(); k += 1
        p, f = H.advance(a)
        P.append(p.copy()); F_.append(np.abs(f).max())
        rmse = float(np.degrees(np.sqrt(((p - goal) ** 2).mean()))); t = time.monotonic() - t_start
        if t2 is None and rmse < 2.0: t2 = t
        if on_step: on_step(dict(t=t, p=p, goal=goal, ref=wps[0], cmd=a, rmse=rmse, force=float(np.abs(f).max()),
                                 plan_ms=ctl.plan_ms[-1] if ctl.plan_ms else 0.0))
        if np.abs(f).max() > abort_g:
            res.update(contact=True, force_g=float(np.abs(f).max())); p, _ = H.retreat(); break
        pn = torch.tensor(p / C.D2R, dtype=torch.float32)
        hist.append(cmd[0].clone()); x = torch.cat([pn, (pn - x[0, :6]) / CONTROL_DT] + hist[-se.KD:])[None]; prev = cmd
        err = float(np.degrees(np.abs(p - wps[0]).max())); final = len(wps) == 1
        if err < (2.0 if final else 4.0) or time.monotonic() - wp_t0 > (10.0 if final else 4.0):
            wps.pop(0); wp_t0 = time.monotonic()
        if time.monotonic() - t_start > max_s: break
    for _ in range(4):                                       # settle 0.2 s on the goal, then measure
        if res["contact"] or res["stopped"]: break
        p, f = H.advance(goal); P.append(p.copy()); F_.append(np.abs(f).max())
    P = np.array(P); fin = float(np.degrees(np.sqrt(((P[-1] - goal) ** 2).mean())))
    clear = min(G.thumb_clear(q) for q in P[:: max(1, len(P) // 40)])
    res.update(success=bool(fin < 2.0 and not res["contact"]), final_rmse_deg=fin, time_to_2deg_s=t2, duration_s=time.monotonic() - t_start,
               peak_force_g=float(max(F_) if F_ else 0.0), path_deg=float(np.degrees(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())),
               min_thumb_clear_mm=float(clear * 1000), plan_ms_median=float(np.median(ctl.plan_ms)) if ctl.plan_ms else 0.0,
               plan_ms_max=float(np.max(ctl.plan_ms)) if ctl.plan_ms else 0.0, steps=k)
    ex = dict(ctl.extra)
    if "cbf_ms" in ex: ex["cbf_ms_median"] = float(np.median(ex.pop("cbf_ms")))
    res.update(ex)
    return res, p
