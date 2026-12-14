"""The learned Inspire RH56E2 model written out as explicit closed-form equations with its numbers -> model_equations.jpg.

  1. continuous-time servo dynamics   M p'' + D p' + K p + G(p) = K u(t - T_d)        M, D, K: 6x6 diagonal (learned), G(p): gravity
  2. exact 20 Hz update (between saturations): the solver's implicit Euler substep is linear in (p, v, u), so 6 substeps compose to
       x_{k+1} = A_d x_k + B_d u_{k-d} + c_k(p),  x = (p, v) per servo,  A_d = A_s^6, B_d = sum_j A_s^j b_s       (2x2, 2x1 per servo)
  3. saturations: torque cap, speed limit, joint range
  4. linkage: the 12 URDF joint angles q = C p, C (12x6) from the coupling law
  5. kinematics: the rotation of every servo-driven joint as a closed-form function of its servo angle, R_j(p) = R_rpy,j R_axis(p)
     (URDF), and the index fingertip position as an explicit function of the index servo angle.

Usage: python INSPIRE/scripts/demo/model_equations.py --run INSPIRE/artifacts/exp05/r1_explore/<run> [--out <dir>]
(make_model_report.py calls it as well.)
"""
import argparse, json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspire_dynamics import servo_model as sm, servo_model_ext as se

SERVOS = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]
ASSET = ROOT / "assets/inspire_hand"
H = 0.05 / 6
INK, MUTED, ACC = "#111827", "#6b7280", "#1d4ed8"


def learned(run):
    run = Path(run)
    if (run / "ext_fit/fits_ext.pt").exists():
        X = torch.load(run / "ext_fit/fits_ext.pt", weights_only=False)["+delay"]; u = se.unpack(X["theta"])
        return dict(K=u["K"][0].numpy(), D=u["D"][0].numpy(), m=u["m"][0].numpy(), umax=u["umax"][0].numpy(), g1=u["g1"][0].numpy(),
                    g2=u["g2"][0].numpy(), vmax=u["vclose"][0].numpy(), delay=float(X["delay"][0]), label="learned + delay")
    F = torch.load(run / "fits.pt", weights_only=False); u = sm.unpack(F["fits"]["REG"][-1]["theta"])
    return dict(K=u["K"][0].numpy(), D=u["D"][0].numpy(), m=u["m"][0].numpy(), umax=u["umax"][0].numpy(), g1=u["g1"][0].numpy(),
                g2=u["g2"][0].numpy(), vmax=u["vmax"][0].numpy(), delay=0.0, label="learned (no delay term)")


def discrete(P):
    """Exact 20 Hz map of the unsaturated substep: x' = A_s x + b_s u + e_s g  (implicit spring-damper, servo_model.substep)."""
    out = []
    for i in range(6):
        K, D, m = P["K"][i], P["D"][i], P["m"][i]; den = m + H * D + H * H * K
        A = np.array([[1 - H * H * K / den, H * m / den], [-H * K / den, m / den]]); b = np.array([H * H * K / den, H * K / den])
        Ad = np.linalg.matrix_power(A, 6); Bd = sum(np.linalg.matrix_power(A, j) @ b for j in range(6))
        out.append((Ad, Bd))
    return out


def rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def urdf_joints():
    u = ET.parse(ASSET / "inspire_hand_right.urdf").getroot(); J = {}
    for j in u.findall("joint"):
        o = j.find("origin"); ax = j.find("axis")
        J[j.get("name")] = dict(xyz=np.array([float(x) for x in o.get("xyz").split()]), R=rpy_R(*[float(x) for x in o.get("rpy").split()]),
                                axis=np.array([float(x) for x in ax.get("xyz").split()]) if ax is not None else None)
    return J


def term(a, s, tol=5e-4):
    if abs(a) < tol: return ""
    v = f"{abs(a):.3f}{s}"; return (" + " if a > 0 else " − ") + v


def lin(c0, cc, cs, arg="p"):
    """c0 + cc cos(arg) + cs sin(arg) as text."""
    t = (term(c0, "") + term(cc, f" cos {arg}") + term(cs, f" sin {arg}")).strip() or "0"
    return t[2:] if t.startswith("+ ") else ("−" + t[2:] if t.startswith("− ") else t)


def rot_entries(Rf, axis, arg="p"):
    """Rf @ R_axis(theta) entries as  c0 + cc cos theta + cs sin theta  (axis = +-z)."""
    sgn = 1.0 if axis[2] > 0 else -1.0                               # R_z(sgn*theta)
    Cc = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]]); Cs = sgn * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]]); C0 = np.diag([0, 0, 1.0])
    return [[lin((Rf @ C0)[i, j], (Rf @ Cc)[i, j], (Rf @ Cs)[i, j], arg) for j in range(3)] for i in range(3)]


def draw_matrix(ax, x, y, rows, cw, ch, fs=10, color=INK, mono=True):
    """Matrix with square brackets at axes coords (x, y top-left); rows: list of lists of strings. Returns the width."""
    n, m = len(rows), len(rows[0]); w = cw * m; h = ch * n
    for k, sx in ((0, x), (1, x + w)):
        d = 0.006 if k == 0 else -0.006
        ax.plot([sx + d, sx, sx, sx + d], [y, y, y - h, y - h], color=color, lw=1.4, transform=ax.transAxes, clip_on=False)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            ax.text(x + cw * (j + 0.5), y - ch * (i + 0.5), v, ha="center", va="center", fontsize=fs, family="monospace" if mono else None,
                    color=MUTED if v in ("0", "0.000") else color, transform=ax.transAxes)
    return w


def figure(run, out):
    P = learned(run); dd = discrete(P); J = urdf_joints()
    meta = json.load(open(ASSET / "inspire_hand_right_meta.json")); act = meta["actuated"]; link = list(meta["coupling"])
    fig = plt.figure(figsize=(18, 25), dpi=100); ax = fig.add_axes([0.02, 0.0, 0.96, 1.0]); ax.axis("off")
    T = lambda x, y, s, **k: ax.text(x, y, s, transform=ax.transAxes, va="top", **{"fontsize": 12, "color": INK, **k})
    y = 0.99
    T(0.5, y, "Learned model of the Inspire RH56E2 — closed-form equations with the identified numbers", ha="center", fontsize=19, weight="bold")
    T(0.5, y - 0.013, f"run {Path(run).name}   ·   {P['label']}   ·   servo state p (rad, 6 servos), v = p' (rad/s), command u (rad)",
      ha="center", fontsize=11.5, color=MUTED)
    # ---- 1 continuous dynamics
    y = 0.955
    T(0, y, "1  Servo dynamics (continuous time)", fontsize=15, weight="bold", color=ACC)
    T(0.0, y - 0.018, r"$M\,\ddot{p} + D\,\dot{p} + K\,p + G(p) = K\,u(t-T_d),\qquad G(p)=\Gamma_1\cos p+\Gamma_2\sin p,\qquad T_d=%.1f\ \mathrm{ms}$" % (P["delay"] * 1000), fontsize=17)
    T(0.0, y - 0.045, "inertia M (kg·m²·1e-3)", fontsize=11, color=MUTED); T(0.345, y - 0.045, "damping D (N·m·s/rad)", fontsize=11, color=MUTED)
    T(0.69, y - 0.045, "stiffness K (N·m/rad)", fontsize=11, color=MUTED)
    diag = lambda v, f: [[(f % v[i]) if i == j else "0" for j in range(6)] for i in range(6)]
    draw_matrix(ax, 0.0, y - 0.06, diag(P["m"] * 1e3, "%.2f"), 0.05, 0.0105, fs=9.5)
    draw_matrix(ax, 0.345, y - 0.06, diag(P["D"], "%.4f"), 0.05, 0.0105, fs=9.5)
    draw_matrix(ax, 0.69, y - 0.06, diag(P["K"], "%.3f"), 0.05, 0.0105, fs=9.5)
    y2 = y - 0.135
    T(0.0, y2, "gravity coefficients Γ₁, Γ₂ (diagonal, 1e-3 N·m), torque cap u_max (N·m), speed limit v_max (°/s), order: " + ", ".join(SERVOS), fontsize=11, color=MUTED)
    rows = [["Γ₁"] + [f"{x * 1e3:.2f}" for x in P["g1"]], ["Γ₂"] + [f"{x * 1e3:.2f}" for x in P["g2"]], ["u_max"] + [f"{x:.3f}" for x in P["umax"]],
            ["v_max"] + [f"{math.degrees(x):.1f}" for x in P["vmax"]]]
    draw_matrix(ax, 0.0, y2 - 0.014, rows, 0.075, 0.0105, fs=10)
    # ---- 2 discrete closed form
    y = y2 - 0.075
    T(0, y, "2  Exact 20 Hz update between saturations (6 implicit substeps of h = 8.33 ms composed)", fontsize=15, weight="bold", color=ACC)
    T(0.0, y - 0.017, r"$x_{k+1} = A_d\,x_k + B_d\,u(t_k - T_d) + c_k(p),\qquad x=(p,\ v),\qquad A_d = A_s^{\,6},\quad B_d=\sum_{j=0}^{5}A_s^{\,j}\,b_s,\qquad A_s=\frac{1}{m+hD+h^2K}\,(\,m+hD,\ hm\ ;\ -hK,\ m\,),\quad b_s=\frac{(h^2K,\ hK)}{m+hD+h^2K}$", fontsize=13)
    for i in range(6):
        cx = (i % 3) * 0.34; cy = y - 0.05 - (i // 3) * 0.062
        T(cx, cy, SERVOS[i], fontsize=12, weight="bold")
        Ad, Bd = dd[i]
        T(cx, cy - 0.016, "A_d =", fontsize=11, family="monospace")
        draw_matrix(ax, cx + 0.05, cy - 0.012, [[f"{Ad[0, 0]:.4f}", f"{Ad[0, 1]:.5f}"], [f"{Ad[1, 0]:.3f}", f"{Ad[1, 1]:.4f}"]], 0.07, 0.0115, fs=10)
        T(cx + 0.205, cy - 0.016, "B_d =", fontsize=11, family="monospace")
        draw_matrix(ax, cx + 0.255, cy - 0.012, [[f"{Bd[0]:.4f}"], [f"{Bd[1]:.3f}"]], 0.065, 0.0115, fs=10)
    y = y - 0.185
    T(0.0, y, "c_k(p) = gravity term (−h²/(m+hD+h²K), −h/(m+hD+h²K))·G(p) summed over the substeps.   Saturations (where the closed form stops):", fontsize=11.5, color=MUTED)
    T(0.0, y - 0.02, r"$|\tau|=\left|\frac{m}{h}(\tilde v - v) + G(p)\right| \leq u_{\max}\ \Rightarrow\ \tilde v = v + \frac{h}{m}\,(\pm u_{\max}-G(p)),\qquad |v|\leq v_{\max},\qquad p\in[p_{\min},\,p_{\max}]\ (v=0\ \mathrm{at\ the\ bound})$", fontsize=14)
    # ---- 4 linkage
    y = y - 0.065
    T(0, y, "3  Linkage: the 12 URDF joint angles from the 6 servo angles,  q = C p", fontsize=15, weight="bold", color=ACC)
    names = act + link; C = np.zeros((12, 6))
    for i, n in enumerate(act): C[i, i] = 1
    for i, n in enumerate(link): C[6 + i, act.index(meta["coupling"][n]["source"])] = meta["coupling"][n]["multiplier"]
    rowsC = [[("1" if C[i, j] == 1 else (f"{C[i, j]:.3f}" if C[i, j] else "0")) for j in range(6)] for i in range(12)]
    for i, n in enumerate(names): T(0.0, y - 0.022 - 0.0105 * i, n.replace("_joint", ""), fontsize=9.5, family="monospace", color=MUTED)
    draw_matrix(ax, 0.2, y - 0.018, rowsC, 0.045, 0.0105, fs=9.5)
    T(0.2, y - 0.018 - 0.0105 * 12 - 0.004, "columns: " + ", ".join(SERVOS), fontsize=9.5, color=MUTED)
    T(0.5, y - 0.03, "Effective inertia seen by servo i (what M holds):", fontsize=12, weight="bold")
    T(0.5, y - 0.05, r"$m_i = \left[\,J_c^{\mathrm{T}}\,M_{\mathrm{links}}(q)\,J_c\,\right]_{ii} + I_{\mathrm{rotor},i},\qquad J_c=\partial q/\partial p = C$", fontsize=14)
    T(0.5, y - 0.08, "Joint torques from the servo torques:", fontsize=12, weight="bold")
    T(0.5, y - 0.1, r"$\tau_{\mathrm{joints}} = C\,\tau_{\mathrm{servo}}$ (virtual work, rigid linkage)", fontsize=14)
    # ---- 5 rotations
    y = y - 0.175
    T(0, y, "4  Rotation of every servo-driven joint as a closed-form function of its servo angle  R_j(p) = R_rpy,j · R_axis(p)   (URDF frames)", fontsize=15, weight="bold", color=ACC)
    for i, n in enumerate(act):
        cx = (i % 2) * 0.5; cy = y - 0.025 - (i // 2) * 0.058
        j = J[n]; T(cx, cy, f"{SERVOS[i]}  (p = p{i + 1})", fontsize=11.5, weight="bold")
        draw_matrix(ax, cx + 0.115, cy + 0.003, rot_entries(j["R"], j["axis"], f"p{i + 1}"), 0.125, 0.0125, fs=9)
    y = y - 0.205
    # index fingertip closed form
    a, b = J["index_proximal_joint"], J["index_intermediate_joint"]; t = J["index_tip_joint"]["xyz"]; k = meta["coupling"]["index_intermediate_joint"]["multiplier"]
    # tip = o1 + Rf1 Rz(p) [ o2 + Rz(k p) t ]  ->  constant + terms in cos/sin(p) and cos/sin((1+k)p)
    Cc = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]]); Cs = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]]); C0 = np.diag([0, 0, 1.0]); R1 = a["R"]
    c_const = a["xyz"] + R1 @ C0 @ (b["xyz"] + C0 @ t)
    c_p = (R1 @ Cc @ b["xyz"] + R1 @ C0 @ Cc @ t, R1 @ Cs @ b["xyz"] + R1 @ C0 @ Cs @ t)
    # Rz(p) Rz(kp) = Rz((1+k)p) on the xy block
    c_pk = (R1 @ Cc @ t, R1 @ Cs @ t)
    T(0, y, f"5  Index fingertip position (m) in the hand frame, closed form in the index servo angle p (q_PIP = {k:.3f} p):", fontsize=15, weight="bold", color=ACC)
    for r_, nm in enumerate("xyz"):
        s = (f"{nm}(p) = {c_const[r_]:.4f}" + term(c_p[0][r_], " cos p") + term(c_p[1][r_], " sin p") + term(c_pk[0][r_], f" cos {1 + k:.3f}p")
             + term(c_pk[1][r_], f" sin {1 + k:.3f}p"))
        T(0.02, y - 0.022 - 0.016 * r_, s, fontsize=12.5, family="monospace")
    T(0.0, y - 0.075, "Same construction for every finger (chain of fixed URDF transforms and R_z of the servo angle times its linkage multiplier); "
                      "the thumb chain adds R(p_yaw) before the pitch joint.  Sources: inspire_dynamics/servo_model(_ext).py (dynamics), "
                      "assets/inspire_hand/inspire_hand_right.urdf + _meta.json (kinematics, linkage).", fontsize=10.5, color=MUTED, wrap=True)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "model_equations.jpg", dpi=100, pil_kwargs=dict(quality=92), facecolor="white"); plt.close(fig)
    print("saved", out / "model_equations.jpg")
    return out / "model_equations.jpg"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252")); ap.add_argument("--out", default="")
    a = ap.parse_args(); figure(a.run, a.out or Path(a.run) / "report")
