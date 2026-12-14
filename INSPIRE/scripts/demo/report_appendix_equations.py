"""Report appendix: the learned models of both hands as closed-form LaTeX equations, rotation matrices included.

Writes two files for the project report (\\input from the appendix):
  inspire_equations.tex   left RH56E2, learned + delay (R1): M, D, K, Gamma, T_d with the numbers; exact 20 Hz state-space update
                          (A_d, B_d per servo); saturations; linkage matrix C; the rotation of every servo-driven joint as a function
                          of its servo angle (from the URDF); the index fingertip position in closed form.
  shadow_equations.tex    Shadow Hand tendon model (Li et al. form, SHADOW/shadow_dynamics/tendon_hand_model.py): rigid-body terms,
                          joint elasticity/damping/friction, actuator and passive tendons, the regressor form; the identified passive-tendon
                          numbers; joint rotations R(a, q) (Rodrigues) with the axes of the public Shadow model (MuJoCo Menagerie,
                          shadow_hand/right_hand.xml, Apache-2.0) and the first-finger fingertip in closed form.

Usage: python INSPIRE/scripts/demo/report_appendix_equations.py --out <report>/appendix [--menagerie right_hand.xml]
"""
import argparse, json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; REPO = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import model_equations as me

SERV = ["thumb yaw", "thumb pitch", "index", "middle", "ring", "little"]


def n(x, d=3):
    s = f"{x:.{d}f}"
    return "0" if float(s) == 0 else s


def bmat(rows):
    return "\\begin{bmatrix}" + " \\\\ ".join(" & ".join(r) for r in rows) + "\\end{bmatrix}"


def trig(c0, cc, cs, arg, tol=5e-4):
    t = []
    for a, s in ((c0, ""), (cc, f"\\cos {arg}"), (cs, f"\\sin {arg}")):
        if abs(a) < tol: continue
        mag = "" if (s and abs(abs(a) - 1) < tol) else f"{abs(a):.3f}"
        t.append(("-" if a < 0 else "+") + mag + (" " + s if s else ""))
    if not t: return "0"
    out = " ".join(t)
    return out[1:] if out.startswith("+") else out


def rot_rows(Rf, axis, arg):
    """Rf @ R(axis, theta) entries as c0 + cc cos + cs sin (Rodrigues: R = cos I + sin [a]x + (1 - cos) a a^T)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis); A = np.outer(a, a)
    S = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    C0, Cc, Cs = Rf @ A, Rf @ (np.eye(3) - A), Rf @ S
    return [[trig(C0[i, j], Cc[i, j], Cs[i, j], arg) for j in range(3)] for i in range(3)]


# ------------------------------------------------------------------------------------------------ Inspire
def inspire(run):
    P = me.learned(run); dd = me.discrete(P); J = me.urdf_joints()
    meta = json.load(open(me.ASSET / "inspire_hand_right_meta.json")); act = meta["actuated"]; link = list(meta["coupling"])
    L = []
    L.append(r"""\section{Closed-Form Learned Model of the Inspire RH56E2}
\label{app:inspire_equations}

The model learned on the left RH56E2 by closed-loop self-exploration (Section~\ref{sec:left_hand}; the fit with the command delay,
used by both controller stacks) written out with its numbers. The servo state is $p\in\mathbb{R}^6$ (rad; order: thumb yaw, thumb
pitch, index, middle, ring, little), $v=\dot p$, and $u$ is the commanded position.

\paragraph{Continuous-time dynamics}
\begin{equation}
    M\,\ddot p + D\,\dot p + K\,p + G(p) = K\,u(t-T_d),\qquad G(p)=\Gamma_1\cos p+\Gamma_2\sin p,
    \label{eq:inspire_ct}
\end{equation}
with diagonal (servo-wise independent) matrices""")
    diag = lambda v, d: "\\mathrm{diag}(" + ",\\ ".join(n(x, d) for x in v) + ")"
    L.append(r"""\begin{align*}
M &= %s\times 10^{-3}\ \mathrm{kg\,m^2},\\
D &= %s\ \mathrm{N\,m\,s/rad},\\
K &= %s\ \mathrm{N\,m/rad},\\
\Gamma_1 &= %s\times 10^{-3}\ \mathrm{N\,m},\\
\Gamma_2 &= %s\times 10^{-3}\ \mathrm{N\,m},\qquad T_d = %.1f\ \mathrm{ms}.
\end{align*}""" % (diag(P["m"] * 1e3, 3), diag(P["D"], 4), diag(P["K"], 3), diag(P["g1"] * 1e3, 2), diag(P["g2"] * 1e3, 2), P["delay"] * 1e3))
    L.append(r"""\paragraph{Saturations} Each servo's torque, speed and position are bounded,
\begin{equation*}
|\tau_i|\le u_{\max,i},\quad |\dot p_i|\le v_{\max,i},\quad p_i\in[p_{\min,i},p_{\max,i}],
\end{equation*}
with $u_{\max}=(%s)$~N\,m and $v_{\max}=(%s)$~$^\circ$/s.""" % (", ".join(n(x, 3) for x in P["umax"]), ", ".join(n(math.degrees(x), 1) for x in P["vmax"])))
    L.append(r"""\paragraph{Exact 20~Hz update} The model integrates (\ref{eq:inspire_ct}) with six implicit substeps of $h=8.33$~ms. Between
saturations every substep is linear, $x' = A_s x + b_s u + e_s G(p)$ with $x=(p_i, v_i)$ and
\begin{equation*}
A_s=\frac{1}{m+hD+h^2K}\begin{bmatrix} m+hD & hm\\ -hK & m\end{bmatrix},\qquad b_s=\frac{1}{m+hD+h^2K}\begin{bmatrix}h^2K\\ hK\end{bmatrix},
\end{equation*}
so one 20~Hz control step is
\begin{equation}
x_{k+1}=A_d\,x_k+B_d\,u(t_k-T_d)+c_k(p),\qquad A_d=A_s^{6},\quad B_d=\sum_{j=0}^{5}A_s^{\,j}\,b_s .
\label{eq:inspire_dt}
\end{equation}
Table~\ref{tab:inspire_ad} lists $A_d$ and $B_d$ for every servo. Equation~(\ref{eq:inspire_dt}) reproduces the model's own step
exactly when no limit is active.""")
    rows = []
    for i in range(6):
        Ad, Bd = dd[i]
        rows.append(f"{SERV[i]} & ${bmat([[n(Ad[0,0],4), n(Ad[0,1],5)], [n(Ad[1,0],3), n(Ad[1,1],4)]])}$ & ${bmat([[n(Bd[0],4)], [n(Bd[1],3)]])}$ \\\\[4pt]")
    L.append(r"""\begin{table}[h]
\centering\footnotesize
\caption{Exact 20~Hz state-space matrices of the learned Inspire model, $x=(p,\,v)$ in rad and rad/s.}
\label{tab:inspire_ad}
\begin{tabular}{lcc}
\hline
Servo & $A_d$ & $B_d$ \\
\hline
""" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}")
    C = np.zeros((12, 6))
    for i in range(6): C[i, i] = 1
    for i, nm in enumerate(link): C[6 + i, act.index(meta["coupling"][nm]["source"])] = meta["coupling"][nm]["multiplier"]
    Crows = [[("1" if C[i, j] == 1 else (n(C[i, j], 3) if C[i, j] else "0")) for j in range(6)] for i in range(12)]
    L.append(r"""\paragraph{Linkage} The twelve URDF joint angles follow the six servo angles through a constant matrix,
\begin{equation}
q = C\,p,\qquad C=%s ,
\label{eq:inspire_linkage}
\end{equation}
with the rows in the order of the six servo-driven joints followed by the thumb intermediate and distal joints and the four finger
intermediate joints. $C$ also maps the inertia and the torques: the effective inertia of servo $i$ is
$m_i=[C^{\mathsf T}M_{\mathrm{links}}(q)\,C]_{ii}+I_{\mathrm{rotor},i}$ and $\tau_{\mathrm{joints}}=C\,\tau_{\mathrm{servo}}$.""" % bmat(Crows))
    L.append(r"""\paragraph{Rotation matrices} Each servo-driven joint $j$ rotates its link by $R_j(p_j)=R^{\mathrm{rpy}}_j\,R_{\hat a_j}(p_j)$,
the fixed URDF frame rotation times a rotation about the joint axis $\hat a_j$ ($\pm\hat z$). In closed form:""")
    L.append("\\begin{align*}")
    for i, nm in enumerate(act):
        j = J[nm]; sname = SERV[i].replace(" ", "\\ "); M_ = bmat(rot_rows(j["R"], j["axis"], "p_%d" % (i + 1))); end = " \\\\" if i < 5 else ""
        L.append("R_{\\mathrm{%s}}(p_%d) &= %s%s" % (sname, i + 1, M_, end))
    L.append("\\end{align*}")
    a, b = J["index_proximal_joint"], J["index_intermediate_joint"]; t = J["index_tip_joint"]["xyz"]; k = meta["coupling"]["index_intermediate_joint"]["multiplier"]
    Cc = np.diag([1, 1, 0.0]); Cs = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.0]]); C0 = np.diag([0, 0, 1.0]); R1 = a["R"]
    const = a["xyz"] + R1 @ C0 @ (b["xyz"] + t); cp = (R1 @ Cc @ b["xyz"], R1 @ Cs @ b["xyz"]); ck = (R1 @ Cc @ t, R1 @ Cs @ t)
    def pos(r):
        s = f"{const[r]:.4f}"
        for v, f in ((cp[0][r], "\\cos p_3"), (cp[1][r], "\\sin p_3"), (ck[0][r], f"\\cos({1 + k:.3f}\\,p_3)"), (ck[1][r], f"\\sin({1 + k:.3f}\\,p_3)")):
            if abs(v) >= 5e-4: s += f" {'-' if v < 0 else '+'} {abs(v):.4f}\\,{f}"
        return s
    L.append(r"""\paragraph{Index fingertip} Composing the proximal rotation, the linkage ($q_{\mathrm{PIP}}=%.3f\,p_3$) and the fixed URDF offsets
gives the fingertip position in the hand frame (m) as an explicit function of the index servo angle:
\begin{align*}
x(p_3) &= %s,\\ y(p_3) &= %s,\\ z(p_3) &= %s .
\end{align*}
It matches direct forward kinematics exactly; the other fingers follow the same construction.""" % (k, pos(0), pos(1), pos(2)))
    return "\n\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ Shadow
def shadow(menagerie):
    model = json.load(open(REPO / "SHADOW/artifacts/exp49/ladder/A/f4/model.json"))["identified"]
    L = [r"""\section{Closed-Form Learned Model of the Shadow Hand}
\label{app:shadow_equations}

The Shadow Hand model identified by self-exploration (Section~\ref{sec:shadow}) has the tendon-driven form of Li et
al.~\cite{li2024tendon} over the 24 joint angles $q$:
\begin{equation}
M(q)\ddot q+N(q,\dot q)+G(q)+\tau_k(q)+\tau_d(\dot q)+\tau_f(\dot q)=C^{\mathsf T}\bigl(f_t-f_f\bigr)+\tau_{\mathrm{passive}}(q,\dot q).
\label{eq:shadow_full}
\end{equation}

\paragraph{Rigid-body terms} With $J_{v,b}(q)$ and $J_{\omega,b}(q)$ the linear and angular Jacobians of body $b$ (from the
kinematics below), its mass $m_b$, rotation $R_b(q)$ and inertia $I_b$ about the centre of mass:
\begin{align*}
M(q) &= \sum_{b}\Bigl(m_b\,J_{v,b}^{\mathsf T}J_{v,b}+J_{\omega,b}^{\mathsf T}R_b\,I_b\,R_b^{\mathsf T}J_{\omega,b}\Bigr)+\mathrm{diag}(I_a),\\
N(q,\dot q) &= \dot M\dot q-\tfrac12\,\frac{\partial}{\partial q}\bigl(\dot q^{\mathsf T}M\dot q\bigr),\qquad G(q)=-\sum_b m_b\,J_{v,b}^{\mathsf T}\,g .
\end{align*}
Each body's ten inertial parameters are kept physically consistent through its pseudo-inertia
$\mathcal{J}_b=\begin{bmatrix}\Sigma_b & m_b c_b\\ m_b c_b^{\mathsf T} & m_b\end{bmatrix}=U_bU_b^{\mathsf T}$ ($U_b$ upper triangular).

\paragraph{Joint terms} Per joint: $\tau_k=k_0+k_1q+k_2q^2$, $\tau_d=d\,\dot q$, $\tau_f=F_c\tanh(\dot q/0.02)$.

\paragraph{Tendons} Actuator tendon lengths are $l=C\,q$. The actuated tendons pull with
\begin{equation*}
f_t=\mathrm{clip}\bigl(K(a-l)-D\,\dot l,\ -u_{\max},\ u_{\max}\bigr),\qquad f_f=(\mu_0+\mu_1|f_t|)\tanh(\dot l/0.02),
\end{equation*}
and the four passive tendons that couple the distal joints of the fingers (length $L=c_p^{\mathsf T}q$) apply
$f_p=-k_p(L-L_0)-k_{\lim}\bigl(L-\mathrm{clip}(L,L_{\mathrm{lo}},L_{\mathrm{hi}})\bigr)-d_p\dot L$, so
$\tau_{\mathrm{passive}}=\sum_p c_p f_p$. Identified values: """]
    pk, pd, pL0 = model["passive_k"], model["passive_d"], model["passive_L0"]
    L[-1] += "$k_p=(" + ", ".join(n(x, 4) for x in pk) + ")$~N\\,m/rad, $d_p=(" + ", ".join(n(x * 1e3, 3) for x in pd) + ")\\times10^{-3}$~N\\,m\\,s/rad, $L_0=(" + ", ".join(n(x * 1e3, 2) for x in pL0) + ")\\times10^{-3}$~rad. The actuator gains $K$, $D$, $u_{\\max}$, the joint terms and the link masses are in Tables~\\ref{tab:shadow_tendons}--\\ref{tab:shadow_bodies}."
    L.append(r"""\paragraph{Regressor form} Equation~(\ref{eq:shadow_full}) is linear in the 388 plant parameters $\pi$,
$\tau=Y(q,\dot q,\ddot q)\,\pi$, so the unconstrained optimum is $\pi^\star=(Y^{\mathsf T}Y)^{-1}Y^{\mathsf T}\tau$; the fit minimises
$\lVert Y\pi-\tau\rVert^2$ with Adam to keep the pseudo-inertias positive definite.""")
    # kinematics from the public Shadow model
    x = ET.parse(menagerie).getroot(); cls = {}
    for d in x.iter("default"):
        j = d.find("joint")
        if j is not None and j.get("axis"): cls[d.get("class")] = j.get("axis")
    rows = []; axes = {}
    def walk(b, parent_pos="0 0 0"):
        for c in b.findall("body"):
            j = c.find("joint")
            if j is not None and j.get("name"):
                ax = j.get("axis") or cls.get(j.get("class"), "1 0 0")
                ax = [float(v) for v in ax.split()]; axes[tuple(np.round(ax, 6))] = ax
                rows.append((j.get("name").replace("rh_", ""), c.get("pos", "0 0 0"), c.get("quat", "1 0 0 0"), ax))
            walk(c)
    walk(x.find("worldbody"))
    L.append(r"""\paragraph{Kinematics and rotation matrices} Every joint rotates its body about a fixed unit axis $\hat a$ in the body
frame, $R_j(q_j)=R^{0}_j\,R(\hat a_j,q_j)$, with Rodrigues' formula
\begin{equation*}
R(\hat a,\theta)=\cos\theta\,I+\sin\theta\,[\hat a]_\times+(1-\cos\theta)\,\hat a\hat a^{\mathsf T}.
\end{equation*}
The Shadow Hand uses five distinct axes; their rotation matrices in closed form are""")
    L.append("\\begin{align*}")
    names = {(1, 0, 0): "R_x", (0, 1, 0): "R_y", (0, -1, 0): "R_{-y}", (0, 0, -1): "R_{-z}"}
    items = list(axes.values())
    for i, ax in enumerate(items):
        key = tuple(int(v) if abs(v - round(v)) < 1e-9 else v for v in ax)
        nm = names.get(key, "R_{\\mathrm{mc}}")
        L.append("%s(\\theta) &= %s%s" % (nm, bmat(rot_rows(np.eye(3), ax, "\\theta")), " \\\\" if i < len(items) - 1 else ""))
    L.append("\\end{align*}")
    L.append(r"""where $R_{\mathrm{mc}}$ is the little-finger metacarpal axis $\hat a=(0.574,\,0,\,0.819)$. Table~\ref{tab:shadow_kin}
lists every joint's axis and the offset of its body from the parent body (m), from the public Shadow Hand model (MuJoCo
Menagerie, \texttt{shadow\_hand/right\_hand.xml}); its joint names count $J4\ldots J1$ where the Isaac asset of our experiments
counts $J3\ldots J0$ (FFJ4 here is FFJ3 in Table~\ref{tab:shadow_joints}).""")
    trows = [f"{nm} & ({', '.join(pos.split())}) & ({', '.join(n(v, 3) for v in ax)}) \\\\" for nm, pos, q, ax in rows]
    half = (len(trows) + 1) // 2
    L.append(r"""\begin{table}[h]
\centering\scriptsize
\caption{Shadow Hand joint axes and body offsets (public model).}
\label{tab:shadow_kin}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lll}
\hline
Joint & offset (m) & axis $\hat a$ \\
\hline
""" + "\n".join(trows) + "\n\\hline\n\\end{tabular}\n\\end{table}")
    L.append(r"""\paragraph{First-finger fingertip} With the knuckle at $o_{\mathrm{FF}}=(0.033,\,0,\,0.095)$~m in the palm frame, abduction $q_4$
about $-\hat y$, flexions $q_3,q_2,q_1$ about $\hat x$ and link lengths $\ell_1=0.045$, $\ell_2=0.025$~m and $\ell_3\approx0.026$~m
(distal pad), the rotations about the same axis add and the fingertip position in the palm frame is
\begin{equation*}
p_{\mathrm{tip}}=o_{\mathrm{FF}}+R_{-y}(q_4)\begin{bmatrix}0\\ -\bigl(\ell_1\sin q_3+\ell_2\sin(q_3+q_2)+\ell_3\sin(q_3+q_2+q_1)\bigr)\\
\ell_1\cos q_3+\ell_2\cos(q_3+q_2)+\ell_3\cos(q_3+q_2+q_1)\end{bmatrix},
\end{equation*}
and the palm itself is rotated by the wrist, $R_{\mathrm{palm}}=R_y(q_{\mathrm{WRJ2}})\,R_x(q_{\mathrm{WRJ1}})$.""")
    return "\n\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=str(ROOT / "artifacts/exp05/r1_explore/20261128_155252")); ap.add_argument("--menagerie", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import re
    tidy = lambda t: re.sub(r"\\begin\{align\*\}.*?\\end\{align\*\}", lambda m: re.sub(r"\n\s*\n", "\n", m.group(0)), t, flags=re.S)
    (out / "inspire_equations.tex").write_text(tidy(inspire(a.run))); (out / "shadow_equations.tex").write_text(tidy(shadow(a.menagerie)))
    print("wrote", out / "inspire_equations.tex", out / "shadow_equations.tex")
