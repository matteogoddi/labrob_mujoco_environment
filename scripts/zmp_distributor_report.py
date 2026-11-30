"""Report on the ZMPDistributor foot-wrench strategy: method (geometry, equations,
QP term) + balance / tracking performance vs weight_wrench_tracking.

Usage:
    python3 scripts/zmp_distributor_report.py <out.pdf> <label>=<logs_dir> [...]

The first run is the distributor-OFF baseline; the others are ON runs labelled
by weight_wrench_tracking (e.g. 1e-4=/path/to/robot_logs).
Metrics on the walking window (first single support - 1 s ... last + 1 s):
    balance  = ZMP of the WBC contact wrenches - ef_zmp (estimated ZMP)
    tracking = ZMP of the WBC contact wrenches - stabilizer ZMP
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch, Arc

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
})
A4 = (8.27, 11.69)
FOOT_L, FOOT_W = 0.17, 0.05
C_BAL, C_TRK = "#2a6fb0", "#e07b28"
RED = "#d62839"
REF = ("[1] S. Kajita et al., \"Biped Walking Stabilization Based on Linear Inverted Pendulum Tracking\",\n"
       "     IEEE/RSJ IROS 2010.")


# ─────────────────────────────── metrics ────────────────────────────────────
def load(d, k):
    x = np.loadtxt(os.path.join(d, k + ".txt"))
    return x.reshape(len(x), -1) if x.ndim == 1 else x


def metrics(d):
    s, ef = load(d, "stab_zmp_position"), load(d, "ef_zmp_position")
    wl, wr = load(d, "wbc_force_lsole"), load(d, "wbc_force_rsole")
    pl, pr = load(d, "p_lsole"), load(d, "p_rsole")
    com, cd, c = load(d, "com_position"), load(d, "des_com_position"), load(d, "contact_flags")
    arrs = [s, ef, wl, wr, pl, pr, com, cd, c]
    N = min(map(len, arrs))
    s, ef, wl, wr, pl, pr, com, cd, c = [a[:N] for a in arrs]
    f = wl[:, :3] + wr[:, :3]
    m = wl[:, 3:] + np.cross(pl, wl[:, :3]) + wr[:, 3:] + np.cross(pr, wr[:, :3])
    h = s[:, 2]
    fz = np.where(np.abs(f[:, 2]) > 1e-6, f[:, 2], np.nan)
    zw = np.c_[(h * f[:, 0] - m[:, 1]) / fz, (m[:, 0] + h * f[:, 1]) / fz]
    ss = np.flatnonzero(c.sum(1) < 1.5)
    W = np.zeros(N, bool); W[max(ss[0] - 500, 0):ss[-1] + 500] = True
    rms = lambda e: 1e3 * np.sqrt(np.nanmean(e ** 2))
    bal, trk, ec = (zw - ef[:, :2])[W], (zw - s[:, :2])[W], (cd - com)[W]
    return {
        "bal": rms(np.linalg.norm(bal, axis=1)), "bal_x": rms(bal[:, 0]), "bal_y": rms(bal[:, 1]),
        "trk": rms(np.linalg.norm(trk, axis=1)), "trk_x": rms(trk[:, 0]), "trk_y": rms(trk[:, 1]),
        "com": rms(np.linalg.norm(ec, axis=1)),
    }


# ─────────────────────────────── geometry ───────────────────────────────────
def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def sole(p, yaw, chamfer=0.012):
    """Sole outline (l x w rectangle with chamfered corners), world 2-D."""
    l, w, k = FOOT_L / 2, FOOT_W / 2, chamfer
    loc = np.array([[l - k, w], [-l + k, w], [-l, w - k], [-l, -w + k], [-l + k, -w], [l - k, -w], [l, -w + k], [l, w - k]])
    return p + loc @ Rz(yaw).T


def project_on_line(p0, v, q):
    """p0 + P (q - p0), P = v (v^T v)^-1 v^T."""
    v = v.reshape(2, 1)
    P = v @ np.linalg.inv(v.T @ v) @ v.T
    return p0 + P @ (q - p0)


def inner_edge(p, yaw, is_left):
    """Same rule as ZMPDistributor: y = -w/2 (left sole), +w/2 (right sole), sole frame."""
    R = Rz(yaw)
    y_e = -FOOT_W / 2 if is_left else FOOT_W / 2
    return p + R @ np.array([0.0, y_e]), R @ np.array([1.0, 0.0])   # point on edge, direction


def arrow(ax, a, b, color="k", lw=1.2, style="-|>", ms=10, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls))


def right_angle(ax, corner, u, v, s=0.008, **kw):
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    pts = np.array([corner + s * u, corner + s * (u + v), corner + s * v])
    ax.plot(pts[:, 0], pts[:, 1], c="k", lw=0.7, **kw)


# ─────────────────────────────── text helpers ───────────────────────────────
def page_text(fig, items, x0=0.08, y0=0.93):
    y = y0
    for dy, txt, kw in items:
        kw = dict(kw)
        y -= dy
        fig.text(x0 + kw.pop("dx", 0.0), y, txt, va="top", **kw)
    return y


def cases(fig, x, y, lhs, rows, fs=12):
    """lhs = { row0 ; row1 } with a large curly brace (mathtext has no cases env)."""
    fig.text(x, y, lhs, fontsize=fs, va="center")
    xb = x + 0.012 * len(lhs.replace("\\", "").replace("{", "").replace("}", "").replace("$", "")) * fs / 12 * 0.62
    fig.text(xb, y, "{", fontsize=fs * 2.6, va="center", family="DejaVu Sans", weight="ultralight")
    for k, (val, cond) in enumerate(rows):
        yy = y + (0.011 if k == 0 else -0.013)
        fig.text(xb + 0.025, yy, val, fontsize=fs, va="center")
        fig.text(xb + 0.115, yy, cond, fontsize=fs - 1, va="center")


# ─────────────────────────────── pages ──────────────────────────────────────
def page_overview(pdf):
    fig = plt.figure(figsize=A4)
    fig.text(0.5, 0.955, "ZMP Distributor: foot-wrench references for the WBC",
             ha="center", fontsize=15, weight="bold")
    page_text(fig, [
        (0.03, "1. Overview", dict(fontsize=12, weight="bold")),
        (0.028, "The desired ZMP produced by the stabilizer (saturated in the IS-MPC moving box) and the desired", {}),
        (0.018, "total contact force are mapped onto one reference wrench per foot, following the ZMP distributor of [1].",
         {}),
        (0.018, "The WBC is not forced to reproduce them exactly: they enter the QP as a soft tracking term, and the", {}),
        (0.018, "split of each foot wrench among the 4 sole corners is left to the QP.", {}),
    ])
    ax = fig.add_axes([0.04, 0.55, 0.92, 0.25]); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")

    def box(x, y, w, h, txt, fc="#eef3fa"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k", lw=1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.5)
    box(0.1, 2.0, 1.9, 0.9, "IS-MPC\n+ Stabilizer\n(DCM, saturation)")
    box(0.1, 0.3, 1.9, 0.9, "desired CoM acc. $\\ddot{c}^{des}$\nhand forces $\\hat f_{h}$")
    box(3.2, 1.1, 2.3, 1.1, "ZMP Distributor\n(DS / SS)", fc="#fdf0e2")
    box(6.7, 1.1, 1.6, 1.1, "WBC (QP)", fc="#e8f4e8")
    box(9.0, 1.25, 0.9, 0.8, "$\\tau$")
    arrow(ax, (2.05, 2.45), (3.15, 1.85)); ax.text(2.35, 2.35, "$p_z^{des}$", fontsize=11)
    arrow(ax, (2.05, 0.75), (3.15, 1.4)); ax.text(2.2, 0.5, "$F_{tot}$", fontsize=11)
    arrow(ax, (5.55, 1.65), (6.65, 1.65)); ax.text(5.65, 1.85, "$w_L^{des},\\,w_R^{des}$", fontsize=11)
    arrow(ax, (8.35, 1.65), (8.95, 1.65))
    ax.text(7.5, 0.7, "variables: $\\ddot q,\\ f_L,\\ f_R$", ha="center", fontsize=9)

    page_text(fig, [
        (0.0, "Total force to distribute (com.acc already contains $-g$; in PLIP mode the estimated hand forces are", {}),
        (0.018, "subtracted):", {}),
        (0.035, "$F_{tot} \\;=\\; m\\,(\\ddot{c}^{des} + g\\,e_z) \\;-\\; (\\hat f_{h,L} + \\hat f_{h,R})$",
         dict(fontsize=13, dx=0.18)),
        (0.05, "Conventions (same as the WBC)", dict(fontsize=12, weight="bold")),
        (0.028, "•  wrench of foot $j\\in\\{L,R\\}$:  $w_j = [\\,F_j\\,;\\,M_j\\,]$, world axes, moment about the sole origin "
                "$p_j$;", {}),
        (0.022, "•  sole modelled as an $l \\times w$ rectangle ($l = 0.17$ m, $w = 0.05$ m) with corners "
                "$r_{1..4} = (\\pm l/2,\\ \\pm w/2,\\ 0)$;", {}),
        (0.022, "•  no yaw moment is ever requested:  $M_{j,z} = 0$;", {}),
        (0.022, "•  ZMP condition: the total horizontal moment about $p_z^{des}$ must vanish,", {}),
        (0.035, "$\\left[\\ \\sum_j \\; M_j + (p_j - p_z^{des}) \\times F_j \\ \\right]_{x,y} = 0 .$",
         dict(fontsize=13, dx=0.22)),
        (0.05, "The next pages describe the rule in single and double support, how the result enters the QP, why the",
         {}),
        (0.018, "previous corner-weight version was abandoned, and the performance as a function of the weight $w_{wr}$.",
         {}),
    ], y0=0.53)
    fig.text(0.08, 0.04, REF, fontsize=8, color="#444")
    pdf.savefig(fig); plt.close(fig)


def page_single_support(pdf):
    fig = plt.figure(figsize=A4)
    page_text(fig, [(0.0, "2. Single support", dict(fontsize=13, weight="bold"))], y0=0.955)

    ax = fig.add_axes([0.15, 0.58, 0.70, 0.33]); ax.set_aspect("equal"); ax.axis("off")
    p, yaw = np.array([0.0, 0.0]), np.deg2rad(8)
    ax.add_patch(Polygon(sole(p, yaw, 0.0), closed=True, fc="#7fa7d9", ec="k", lw=1.0, alpha=0.35))
    ax.plot(*p, "k+", ms=10); ax.annotate("$p_{st}$", p, xytext=(-18, -14), textcoords="offset points", fontsize=12)
    l, w = FOOT_L / 2, FOOT_W / 2
    for k, c in zip([1, 2, 3, 4], [(l, w), (l, -w), (-l, w), (-l, -w)]):
        q = p + Rz(yaw) @ np.array(c)
        ax.plot(*q, "ko", ms=4)
        ax.annotate(f"$r_{k}$", q, xytext=(5, 4 if c[1] > 0 else -12), textcoords="offset points", fontsize=11)
    pz = p + Rz(yaw) @ np.array([0.045, 0.012])
    ax.plot(*pz, "o", c=RED, ms=8)
    ax.annotate("$p_z^{des}$", pz, xytext=(8, 6), textcoords="offset points", color=RED, fontsize=13)
    arrow(ax, pz, p, color="#555", lw=1)
    ax.text(0.005, 0.016, "$p_{st}-p_z^{des}$", fontsize=11, color="#555")
    R = Rz(yaw)
    o = np.array([-0.12, -0.055])
    arrow(ax, o, o + np.array([0.03, 0])); arrow(ax, o, o + np.array([0, 0.03]))
    ax.text(*(o + [0.032, -0.004]), "$x$"); ax.text(*(o + [-0.008, 0.033]), "$y$")
    ax.set_xlim(-0.14, 0.14); ax.set_ylim(-0.07, 0.07)
    ax.set_title("top view: stance sole", fontsize=10)

    page_text(fig, [
        (0.0, "The whole force goes to the stance foot. Its moment about the sole origin is the one the force would", {}),
        (0.018, "produce if applied at the desired ZMP (eq. (6) of [1] with $\\alpha \\in \\{0, 1\\}$). "
                "The swing foot gets a zero wrench:", {}),
        (0.05, "$F_{st} = F_{tot}, \\qquad M_{st} = -\\,(p_{st} - p_z^{des}) \\times F_{tot}, \\qquad M_{st,z} = 0$",
         dict(fontsize=13, dx=0.06)),
        (0.045, "$F_{sw} = 0, \\qquad M_{sw} = 0$", dict(fontsize=13, dx=0.06)),
        (0.05, "Neither $\\alpha$ nor the local frame are needed here: $p_z^{des}$ is already inside the stance sole "
               "thanks", {}),
        (0.018, "to the moving-box saturation performed by the stabilizer.", {}),
    ], y0=0.55)
    pdf.savefig(fig); plt.close(fig)


def page_ds_force(pdf):
    fig = plt.figure(figsize=A4)
    page_text(fig, [
        (0.0, "3. Double support: force split", dict(fontsize=13, weight="bold")),
        (0.03, "Same construction as [1] (Fig. 5): the closest points to $p_z^{des}$ on the inner edges of the soles "
               "and the", {}),
        (0.018, "projection $p_\\alpha$ of $p_z^{des}$ on the segment joining them.", {}),
    ], y0=0.955)

    # world geometry, plotted with forward (x) pointing up: screen = (-y, x)
    pL, yL = np.array([0.0, 0.11]), np.deg2rad(-14)
    pR, yR = np.array([0.0, -0.11]), np.deg2rad(14)
    pz = np.array([-0.06, 0.004])
    eL, vL = inner_edge(pL, yL, True); eR, vR = inner_edge(pR, yR, False)
    sL = project_on_line(eL, vL, pz); sR = project_on_line(eR, vR, pz)
    d = sR - sL
    pa = project_on_line(sL, d, pz)
    S = lambda q: np.array([-q[..., 1], q[..., 0]]).T if q.ndim > 1 else np.array([-q[1], q[0]])

    ax = fig.add_axes([0.08, 0.53, 0.84, 0.35]); ax.set_aspect("equal"); ax.axis("off")
    for p, yw, lbl, xt in [(pL, yL, "Left foot polygon", -0.04), (pR, yR, "Right foot polygon", 0.04)]:
        ax.add_patch(Polygon(S(sole(p, yw)), closed=True, fc="white", ec="k", lw=1.2))
        ax.text(*(S(p) + [0, 0.11]), lbl, ha="center", fontsize=10)
    ax.plot(*np.c_[S(sL), S(sR)], c="k", ls=":", lw=1)
    ax.plot(*np.c_[S(pz), S(sL)], c="k", ls="--", lw=0.8)
    ax.plot(*np.c_[S(pz), S(sR)], c="k", ls="--", lw=0.8)
    ax.plot(*np.c_[S(pz), S(pa)], c=RED, lw=1.3)
    right_angle(ax, S(sL), S(pz) - S(sL), S(sL + vL * 0.05) - S(sL))
    right_angle(ax, S(sR), S(pz) - S(sR), S(sR - vR * 0.05) - S(sR))
    right_angle(ax, S(pa), S(pz) - S(pa), S(sR) - S(pa), s=0.006)
    ax.plot(*S(pz), "o", c=RED, ms=5)
    for q, t, off in [(sL, "$p_L^{\\#}$", (-32, -2)), (sR, "$p_R^{\\#}$", (8, -2)), (pa, "$p_\\alpha$", (-4, 8)),
                      (pz, "$p_z^{des}$", (-14, -20))]:
        ax.annotate(t, S(q), xytext=off, textcoords="offset points", fontsize=12, color=RED if q is pz else "k")
    ax.set_xlim(-0.2, 0.2); ax.set_ylim(-0.12, 0.13)

    page_text(fig, [
        (0.0, "(a) Closest point on the inner edge.  In the sole frame ($x$ forward, $y$ left) the inner edge is the "
              "long side", {}),
        (0.018, "$y = -w/2$ of the left sole and $y = +w/2$ of the right sole. With $p_{e,j}$ a point of that edge "
                "and $v_j$ its", {}),
        (0.018, "direction, the closest point is the orthogonal projection of $p_z^{des}$ on the edge:", {}),
        (0.045, "$p_{e,L} = p_L + R_L\\,[\\,0,\\ -\\frac{w}{2},\\ 0\\,]^T, \\qquad "
                "p_{e,R} = p_R + R_R\\,[\\,0,\\ +\\frac{w}{2},\\ 0\\,]^T, \\qquad v_j = R_j\\, e_x$",
         dict(fontsize=12, dx=0.02)),
        (0.045, "$p_j^{\\#} = p_{e,j} + P_j\\,(p_z^{des} - p_{e,j}), \\qquad P_j = v_j\\,(v_j^T v_j)^{-1}\\,v_j^T$",
         dict(fontsize=13, dx=0.12)),
        (0.05, "(b) Force split.  $p_\\alpha$ is the projection of $p_z^{des}$ on the line $p_L^{\\#} \\to p_R^{\\#}$, "
               "and $\\alpha$ follows eq. (7) of [1]:", {}),
        (0.045, "$d = p_R^{\\#} - p_L^{\\#}, \\qquad p_\\alpha = p_L^{\\#} + P_d\\,(p_z^{des} - p_L^{\\#}), \\qquad "
                "P_d = d\\,(d^T d)^{-1} d^T$", dict(fontsize=12, dx=0.05)),
        (0.05, "$\\alpha = \\frac{\\|p_\\alpha - p_L^{\\#}\\|}{\\|p_L^{\\#} - p_R^{\\#}\\|}, \\qquad "
               "F_R = \\alpha\\, F_{tot}, \\qquad F_L = (1-\\alpha)\\, F_{tot}$", dict(fontsize=13, dx=0.1)),
        (0.055, "The projections are computed on the horizontal plane. In the implementation the points are also kept "
                "on the", dict(fontsize=9, color="#444")),
        (0.015, "edge / segment ends (only relevant when $p_z^{des}$ lies beyond the toe or heel line).",
         dict(fontsize=9, color="#444")),
    ], y0=0.50)
    fig.text(0.08, 0.035, "Figure adapted from [1], Fig. 5.\n" + REF, fontsize=8, color="#444")
    pdf.savefig(fig); plt.close(fig)


def page_ds_moment(pdf):
    fig = plt.figure(figsize=A4)
    page_text(fig, [
        (0.0, "4. Double support: moment split", dict(fontsize=13, weight="bold")),
        (0.03, "Applied at the sole origins, $F_R$ and $F_L$ do not produce a zero moment about $p_z^{des}$: the feet "
               "must add", {}),
        (0.018, "the residual moment $M_0$ (eqs. (8)-(9) of [1]), which is then split between them (Fig. 6 of [1]).",
         {}),
    ], y0=0.955)

    # oblique view of the two feet (world x forward, y left, z up)
    def P(x, y, z=0.0):
        return np.array([-y + 0.55 * x, 0.32 * x + z])
    ax = fig.add_axes([0.10, 0.55, 0.80, 0.33]); ax.set_aspect("equal"); ax.axis("off")
    pR, pL = np.array([0.0, -0.13]), np.array([0.10, 0.13])
    pz = np.array([0.04, -0.01])
    for p, c in [(pR, "#f1e3d3"), (pL, "#dbe6f3")]:
        pts = np.array([P(*q) for q in sole(p, 0.0)])
        ax.add_patch(Polygon(pts, closed=True, fc=c, ec="k", lw=1))
        ax.plot(*P(*p), "o", mfc="white", mec="k", ms=5)
    hR, hL = 0.17, 0.12
    arrow(ax, P(*pR), P(*pR, hR), color=RED, lw=2.2, ms=14)
    arrow(ax, P(*pL), P(*pL, hL), color=RED, lw=2.2, ms=14)
    arrow(ax, P(*pz), P(*pz, hR + hL), color=RED, lw=2.2, ms=14, ls="--")
    ax.plot(*P(*pz), "o", c="k", ms=3)
    for p, h in [(pR, 0.09), (pL, 0.065)]:
        c = P(*p, h)
        ax.add_patch(Arc(c, 0.07, 0.025, theta1=200, theta2=520, color=RED, lw=1.6))
        arrow(ax, c + [0.034, 0.002], c + [0.035, 0.006], color=RED, ms=10)
    for p, t, off in [(pR, "$p_R$", (-6, -16)), (pL, "$p_L$", (6, -12)), (pz, "$p_z^{des}$", (-8, -18))]:
        ax.annotate(t, P(*p), xytext=off, textcoords="offset points", fontsize=12)
    ax.text(*(P(*pR, hR) + [-0.03, 0.01]), "$F_R$", color=RED, fontsize=12)
    ax.text(*(P(*pL, hL) + [0.01, 0.0]), "$F_L$", color=RED, fontsize=12)
    ax.text(*(P(*pz, hR + hL) + [0.01, 0.0]), "$F_R+F_L$", color=RED, fontsize=12)
    ax.text(*(P(*pR, 0.09) + [0.045, -0.006]), "$M_R$", color=RED, fontsize=12)
    ax.text(*(P(*pL, 0.065) + [-0.09, -0.006]), "$M_L$", color=RED, fontsize=12)
    o = P(-0.06, 0.26)
    arrow(ax, o, P(-0.06 + 0.07, 0.26), ms=9); arrow(ax, o, P(-0.06, 0.26 + 0.07), ms=9)
    ax.text(*(P(-0.06 + 0.075, 0.26) + [0.004, -0.01]), "$x_{loc}$", fontsize=11)
    ax.text(*(P(-0.06, 0.26 + 0.075) + [-0.03, 0.0]), "$y_{loc}$", fontsize=11)
    ax.set_xlim(-0.38, 0.22); ax.set_ylim(-0.08, 0.36)

    y = page_text(fig, [
        (0.0, "$M_0 \\;=\\; M_R + M_L \\;=\\; -(p_R - p_z^{des}) \\times F_R \\;-\\; (p_L - p_z^{des}) \\times F_L, "
              "\\qquad M_{0,z} = 0$", dict(fontsize=13, dx=0.02)),
        (0.045, "Local frame.  [1] defines $x'y'$ with $y'$ pointing from the right to the left ankle. We use instead the "
                "frame", {}),
        (0.018, "$R_{loc} = R_z(\\bar\\psi)$, $\\bar\\psi = (\\psi_L + \\psi_R)/2$ the mean yaw of the soles: $x_{loc}$ "
                "along the mean foot direction,", {}),
        (0.018, "$y_{loc} = e_z \\times x_{loc}$ (the orientation of the double-support ground frame of [1], "
                "Sec. IV-A, Fig. 8b).", {}),
        (0.018, "The two frames coincide when the feet are side by side; ours does not rotate when one foot", {}),
        (0.018, "is ahead of the other.", {}),
        (0.04, "$M_0^{loc} = R_{loc}^T M_0$", dict(fontsize=13, dx=0.36)),
        (0.035, "Distribution rule (eqs. (10)-(13) of [1]):", {}),
    ], y0=0.53)
    y -= 0.045
    fig.text(0.16, y, "$M_{R,y}^{loc} = \\alpha\\, M_{0,y}^{loc}, \\qquad M_{L,y}^{loc} = (1-\\alpha)\\, M_{0,y}^{loc}$",
             fontsize=13, va="center")
    y -= 0.06
    cases(fig, 0.12, y, "$M_{R,x}^{loc} =$", [("$M_{0,x}^{loc}$", "if  $M_{0,x}^{loc} < 0$"),
                                              ("$0$", "otherwise")], fs=13)
    cases(fig, 0.52, y, "$M_{L,x}^{loc} =$", [("$0$", "if  $M_{0,x}^{loc} < 0$"),
                                              ("$M_{0,x}^{loc}$", "otherwise")], fs=13)
    y -= 0.06
    fig.text(0.23, y, "$M_j = R_{loc}\\, M_j^{loc}, \\qquad w_j^{des} = [\\,F_j\\,;\\ M_j\\,], \\qquad j \\in \\{L, R\\}$",
             fontsize=13, va="center")
    page_text(fig, [
        (0.0, "The roll component goes entirely to the foot on the side towards which the CoP must move "
              "($M_{0,x}^{loc} > 0$:", {}),
        (0.018, "towards $+y_{loc}$, left foot); the pitch component is split like the force. By construction "
                "$w_L^{des}$ and $w_R^{des}$", {}),
        (0.018, "satisfy the ZMP condition.", {}),
    ], y0=y - 0.035)
    fig.text(0.08, 0.035, "Figure adapted from [1], Fig. 6.\n" + REF, fontsize=8, color="#444")
    pdf.savefig(fig); plt.close(fig)


def page_qp(pdf, corner_stats):
    fig = plt.figure(figsize=A4)
    off, cw = corner_stats
    pct = lambda a, b: 100 * (a - b) / b
    page_text(fig, [
        (0.0, "5. Tracking term in the WBC QP", dict(fontsize=13, weight="bold")),
        (0.035, "Decision variables: accelerations and the forces at the 4 sole corners of each foot (world axes):", {}),
        (0.04, "$x = [\\,\\ddot q\\,;\\ f_L\\,;\\ f_R\\,], \\qquad f_j = [\\,f_{j,1};\\ f_{j,2};\\ f_{j,3};\\ f_{j,4}\\,]$",
         dict(fontsize=13, dx=0.12)),
        (0.045, "Grasp matrix of foot $j$ (corners rotated with the sole orientation, $\\rho_{j,i} = R_j\\, r_i$), "
                "already used by the WBC", {}),
        (0.018, "to map the corner forces onto the foot wrench:", {}),
        (0.045, "$T_j = [\\ T_{j,1}\\ \\ T_{j,2}\\ \\ T_{j,3}\\ \\ T_{j,4}\\ ], \\qquad "
                "T_{j,i} = [\\ I_3\\ ;\\ [\\rho_{j,i}]_\\times\\ ], \\qquad T_j f_j = [\\,F_j\\,;\\ M_j\\,]$",
         dict(fontsize=13, dx=0.02)),
        (0.055, "New cost term (active when the distributor is enabled), added to the existing task costs:", {}),
        (0.045, "$J_{wr} = w_{wr} \\sum_{j\\in\\{L,R\\}} \\|\\, T_j f_j - w_j^{des} \\,\\|^2$",
         dict(fontsize=15, dx=0.22)),
        (0.06, "Only the 6 components of each foot wrench are referenced: how each wrench is split among the 4 "
               "corners", {}),
        (0.018, "is left to the QP, subject to the unchanged constraints (floating-base dynamics, friction pyramids, "
                "zero", {}),
        (0.018, "forces on the swing foot). The term is soft and competes with the motion tasks (CoM, feet, torso, "
                "wrists).", {}),

        (0.06, "Why the corner-weight distribution was abandoned", dict(fontsize=12, weight="bold")),
        (0.03, "The previous version went one step further: each foot force was split among the corners with "
               "geometric", {}),
        (0.018, "weights, and the WBC tracked all 24 corner-force components:", {}),
        (0.045, "$f_{j,i}^{des} = \\omega_{j,i} F_j, \\qquad \\omega_{j,i} = \\frac{\\sum_{k \\neq i} d_k}{3 \\sum_k d_k}, "
                "\\qquad d_k = \\|c - p_{j,k}\\|, \\qquad J_f = w_f\\, \\| f - f^{des} \\|^2$",
         dict(fontsize=12, dx=0.02)),
        (0.05, "($p_{j,k}$: corner positions; $c = p_\\alpha$ in double support, $c = p_z^{des}$ in single support). This was dropped because:", {}),
        (0.028, "•  the weights set each foot CoP heuristically and ignore the moments $M_j$ of the distribution rule, "
                "so the", {}),
        (0.018, "   corner-force reference did not realize $p_z^{des}$ exactly;", {}),
        (0.022, "•  it also prescribed the internal force distribution of each foot (12 components instead of 6), "
                "which is", {}),
        (0.018, "   arbitrary and generally inconsistent with the motion tasks: the QP compensated it by changing the", {}),
        (0.018, "   accelerations, mostly with asymmetric arm motions and lateral CoM deviations;", {}),
        (0.022, f"•  it performed worse than OFF at every weight. At $w_f = 10^{{-4}}$: balance {cw['bal']:.2f} vs "
                f"{off['bal']:.2f} mm ({pct(cw['bal'], off['bal']):+.0f}%),", {}),
        (0.018, f"   tracking {cw['trk']:.2f} vs {off['trk']:.2f} mm ({pct(cw['trk'], off['trk']):+.0f}%), CoM "
                f"{cw['com']:.2f} vs {off['com']:.2f} mm ({pct(cw['com'], off['com']):+.0f}%), and the weight could "
                "not be raised", {}),
        (0.018, "   much further (the simulation diverged already in standing at $w_f = 5\\cdot 10^{-4}$).", {}),
        (0.03, "Referencing only the foot wrenches keeps what the ZMP depends on and leaves the internal", {}),
        (0.018, "distribution free.", {}),
    ], y0=0.955)
    pdf.savefig(fig); plt.close(fig)


def page_results(pdf, runs, fallen_label):
    M = [metrics(d) for _, d in runs]
    labels = ["OFF"] + [lbl for lbl, _ in runs[1:]]
    fig = plt.figure(figsize=A4)
    page_text(fig, [
        (0.0, "6. Performance vs weight $w_{wr}$", dict(fontsize=13, weight="bold")),
        (0.03, "MuJoCo simulation, forward walk with external hand forces (3 N per hand along x, 8–30 s), 50 s.",
         dict(fontsize=9.5)),
        (0.017, "RMS over the walking window (first single support − 1 s … last single support + 1 s).",
         dict(fontsize=9.5)),
        (0.017, "$p_z^{WBC}$: ZMP of the contact wrenches of the QP solution.", dict(fontsize=9.5)),
        (0.017, "Balance $= p_z^{WBC} - p_z^{est}$ (ZMP from the estimated foot forces),   "
                "Tracking $= p_z^{WBC} - p_z^{stab}$ (stabilizer ZMP).", dict(fontsize=9.5)),
    ], y0=0.955)

    n = len(labels) + (1 if fallen_label else 0)
    x = np.arange(n)
    ax = fig.add_axes([0.10, 0.50, 0.85, 0.32])
    bw = 0.38
    bal = [m["bal"] for m in M]; trk = [m["trk"] for m in M]
    b1 = ax.bar(x[:len(M)] - bw / 2, bal, bw, color=C_BAL, label="Balance  $\\|p_z^{WBC}-p_z^{est}\\|$")
    b2 = ax.bar(x[:len(M)] + bw / 2, trk, bw, color=C_TRK, label="Tracking  $\\|p_z^{WBC}-p_z^{stab}\\|$")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.08, f"{r.get_height():.2f}",
                    ha="center", fontsize=7.5)
    ax.axhline(bal[0], c=C_BAL, ls="--", lw=0.8); ax.axhline(trk[0], c=C_TRK, ls="--", lw=0.8)
    xl = labels[:]
    if fallen_label:
        ax.text(x[-1], 0.5, "fall", rotation=90, ha="center", va="bottom", fontsize=10, color=RED)
        ax.axvspan(x[-1] - 0.45, x[-1] + 0.45, color=RED, alpha=0.08)
        xl.append(fallen_label)
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_xlabel("$w_{wr}$  (OFF = distributor disabled)")
    ax.set_ylabel("RMS $\\|e\\|$ [mm]"); ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(0, 1.3 * max(trk)); ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.set_title("ZMP error: balance and tracking", fontsize=11)

    for k, (key, title, col) in enumerate([("bal", "Balance", C_BAL), ("trk", "Tracking", C_TRK)]):
        a = fig.add_axes([0.10 + 0.45 * k, 0.27, 0.40, 0.15])
        a.bar(x[:len(M)] - 0.2, [m[key + "_x"] for m in M], 0.4, color=col, alpha=0.95, label="x")
        a.bar(x[:len(M)] + 0.2, [m[key + "_y"] for m in M], 0.4, color=col, alpha=0.45, hatch="//", label="y")
        a.set_xticks(x[:len(M)]); a.set_xticklabels(labels, fontsize=7, rotation=45)
        a.set_title(f"{title}: components", fontsize=10); a.grid(alpha=0.3, axis="y"); a.legend(fontsize=8)
        a.set_ylabel("RMS [mm]", fontsize=9)

    # improvement w.r.t. OFF (positive = better)
    ax3 = fig.add_axes([0.24, 0.035, 0.72, 0.16]); ax3.axis("off")
    rows = [("Balance ‖e‖", "bal"), ("Balance x", "bal_x"), ("Balance y", "bal_y"),
            ("Tracking ‖e‖", "trk"), ("Tracking x", "trk_x"), ("Tracking y", "trk_y"), ("CoM ‖e‖", "com")]
    imp = [[100 * (M[0][k] - m[k]) / M[0][k] for m in M[1:]] for _, k in rows]
    cells = [[f"{v:+.1f}%" for v in r] for r in imp]
    tb = ax3.table(cellText=cells, rowLabels=[r for r, _ in rows], colLabels=labels[1:], loc="center",
                   cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.25)
    for (i, j), cell in tb.get_celld().items():
        if i >= 1 and j >= 0:
            v = imp[i - 1][j]
            cell.set_facecolor((0.85, 0.95, 0.85) if v > 0.5 else (0.98, 0.86, 0.86) if v < -0.5 else "white")
    fig.text(0.08, 0.205, "Improvement w.r.t. OFF, $(e_{OFF} - e)/e_{OFF}$ (positive = better):", fontsize=9.5)
    pdf.savefig(fig); plt.close(fig)


def main():
    out = sys.argv[1]
    runs, corner = [], None
    for arg in sys.argv[2:]:
        lbl, d = arg.split("=", 1)
        if lbl == "corner1e-4":
            corner = d
        else:
            runs.append((lbl, d))
    off = metrics(runs[0][1])
    cw = metrics(corner)
    with PdfPages(out) as pdf:
        page_overview(pdf)
        page_single_support(pdf)
        page_ds_force(pdf)
        page_ds_moment(pdf)
        page_qp(pdf, (off, cw))
        page_results(pdf, runs, fallen_label="1e-2")
    print("written", out)


if __name__ == "__main__":
    main()
