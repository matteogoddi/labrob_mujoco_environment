"""Compare simulation runs: ZMPDistributor disabled vs enabled with several
force-tracking weights.

Usage:
    python3 scripts/compare_zmp_distributor.py <out.pdf> <label>=<logs_dir> [<label>=<logs_dir> ...]

The FIRST run is the distributor-OFF baseline; the others are distributor-ON runs
(label = weight_force_tracking, e.g. 1e-4=/path/to/logs). Each logs dir is a copy of
/tmp/robot_logs written by WalkingManager::saveLogs().

ZMP performance metric (as agreed):
    OFF : stab_zmp_position          - ef_zmp_position
    ON  : ZMP of the WBC contact forces - ef_zmp_position
All metrics are computed on the walking window (first single support - 1 s ...
last single support + 1 s).
"""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DT = 0.002  # controller period (500 Hz), one log row per WalkingManager::update()
C_OFF = "#d62728"
GROUPS = {"L leg": range(0, 6), "R leg": range(6, 12), "waist": range(12, 15),
          "L arm": range(15, 22), "R arm": range(22, 29)}


def load(folder, name):
    d = np.loadtxt(os.path.join(folder, name + ".txt"))
    return d.reshape(len(d), -1) if d.ndim == 1 else d


def wbc_zmp(folder, h):
    """ZMP (on the plane z = h) of the foot wrenches [f; m] commanded by the WBC,
    moments about the sole origins, world-aligned axes."""
    wl, wr = load(folder, "wbc_force_lsole"), load(folder, "wbc_force_rsole")
    pl, pr = load(folder, "p_lsole"), load(folder, "p_rsole")
    n = min(len(wl), len(pl))
    wl, wr, pl, pr, h = wl[:n], wr[:n], pl[:n], pr[:n], h[:n]
    f = wl[:, :3] + wr[:, :3]
    m = wl[:, 3:] + np.cross(pl, wl[:, :3]) + wr[:, 3:] + np.cross(pr, wr[:, :3])
    fz = np.where(np.abs(f[:, 2]) > 1e-6, f[:, 2], np.nan)
    return np.column_stack([(h * f[:, 0] - m[:, 1]) / fz, (m[:, 0] + h * f[:, 1]) / fz])


def load_run(label, folder, is_on):
    r = {"label": label, "on": is_on}
    r["stab"] = load(folder, "stab_zmp_position")
    r["ef"] = load(folder, "ef_zmp_position")
    r["com"] = load(folder, "com_position")
    r["com_des"] = load(folder, "des_com_position")
    r["tau"] = load(folder, "input_torque")
    r["contact"] = load(folder, "contact_flags")
    r["lw"], r["rw"] = load(folder, "p_lwrist"), load(folder, "p_rwrist")
    r["lw_des"], r["rw_des"] = load(folder, "p_lwrist_des"), load(folder, "p_rwrist_des")
    r["wbc_zmp"] = wbc_zmp(folder, r["stab"][:, 2])
    n = min(len(v) for k, v in r.items() if isinstance(v, np.ndarray))
    for k in list(r):
        if isinstance(r[k], np.ndarray):
            r[k] = r[k][:n]
    r["t"] = np.arange(n) * DT
    with open(os.path.join(folder, "joint_names.txt")) as fh:
        r["joints"] = [l.strip() for l in fh if l.strip()]

    # Errors
    r["e_stab_ef"] = r["stab"][:, :2] - r["ef"][:, :2]
    r["e_wbc_ef"] = r["wbc_zmp"] - r["ef"][:, :2]
    r["e_stab_wbc"] = r["stab"][:, :2] - r["wbc_zmp"]
    r["e_zmp"] = r["e_wbc_ef"] if is_on else r["e_stab_ef"]  # agreed performance metric
    r["e_com"] = r["com_des"] - r["com"]
    r["e_lw"], r["e_rw"] = r["lw_des"] - r["lw"], r["rw_des"] - r["rw"]

    # Support phases: 1 = left single support, -1 = right single support, 0 = DS
    c = r["contact"]
    r["ss"] = np.where((c[:, 0] > 0.5) & (c[:, 1] < 0.5), 1, np.where((c[:, 1] > 0.5) & (c[:, 0] < 0.5), -1, 0))
    ss = np.flatnonzero(r["ss"] != 0)
    r["m"] = (r["t"] >= r["t"][ss[0]] - 1.0) & (r["t"] <= r["t"][ss[-1]] + 1.0) if len(ss) else r["t"] >= 2.0
    return r


def rms(x, axis=0):
    return np.sqrt(np.nanmean(x ** 2, axis=axis))


def nrm(e):
    return np.linalg.norm(e, axis=1)


def shade_ss(ax, r):
    t, ss = r["t"], r["ss"]
    for val, col in [(1, "#e6f0ff"), (-1, "#ffe9e6")]:
        on = (ss == val).astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=col, lw=0, zorder=0)


def wrist_support_side(r):
    """Mean z tracking error (des - actual, >0 = hand lower than desired) of the hand on the
    support-foot side and of the hand on the swing-foot side, over single support."""
    m = r["m"]
    sup = np.r_[r["e_lw"][m & (r["ss"] == 1), 2], r["e_rw"][m & (r["ss"] == -1), 2]]
    swi = np.r_[r["e_rw"][m & (r["ss"] == 1), 2], r["e_lw"][m & (r["ss"] == -1), 2]]
    return sup.mean(), swi.mean()


def metrics(r):
    m = r["m"]
    tau = r["tau"][m]
    sup, swi = wrist_support_side(r)
    return {
        "ZMP metric RMS |e| [mm]": rms(nrm(r["e_zmp"][m])) * 1e3,
        "ZMP metric RMS x [mm]": rms(r["e_zmp"][m, 0]) * 1e3,
        "ZMP metric RMS y [mm]": rms(r["e_zmp"][m, 1]) * 1e3,
        "ZMP metric max |e| [mm]": np.nanmax(nrm(r["e_zmp"][m])) * 1e3,
        "stab−ef RMS |e| [mm]": rms(nrm(r["e_stab_ef"][m])) * 1e3,
        "stab−WBC RMS |e| [mm]": rms(nrm(r["e_stab_wbc"][m])) * 1e3,
        "CoM RMS x [mm]": rms(r["e_com"][m, 0]) * 1e3,
        "CoM RMS y [mm]": rms(r["e_com"][m, 1]) * 1e3,
        "CoM RMS z [mm]": rms(r["e_com"][m, 2]) * 1e3,
        "CoM max |e| [mm]": np.max(nrm(r["e_com"][m])) * 1e3,
        "wrist RMS |e| L [mm]": rms(nrm(r["e_lw"][m])) * 1e3,
        "wrist RMS |e| R [mm]": rms(nrm(r["e_rw"][m])) * 1e3,
        "SS: support-side hand drop [mm]": sup * 1e3,
        "SS: swing-side hand drop [mm]": swi * 1e3,
        "Σ_j RMS τ_j [Nm]": rms(tau).sum(),
        "legs Σ RMS τ [Nm]": rms(tau)[:12].sum(),
        "waist Σ RMS τ [Nm]": rms(tau)[12:15].sum(),
        "arms Σ RMS τ [Nm]": rms(tau)[15:].sum(),
        "mean ‖Δτ‖/dt [Nm/s]": np.mean(nrm(np.diff(tau, axis=0))) / DT,
    }


def main():
    out = sys.argv[1]
    runs = []
    for i, arg in enumerate(sys.argv[2:]):
        label, folder = arg.split("=", 1)
        runs.append(load_run(label, folder, is_on=(i > 0)))
    off, ons = runs[0], runs[1:]
    blues = plt.cm.Blues(np.linspace(0.4, 0.95, len(ons)))
    for r, c in zip(ons, blues):
        r["c"] = c
        r["name"] = f"ON w={r['label']}"
    off["c"], off["name"] = C_OFF, "OFF"
    ref_on = ons[-1]  # nominal configuration (largest weight) for the time-series pages
    joints = off["joints"]
    short = [j.replace("_joint", "").replace("left_", "L_").replace("right_", "R_") for j in joints]
    M = {r["name"]: metrics(r) for r in runs}

    with PdfPages(out) as pdf:
        # ── 1. ZMP performance metric over time ────────────────────────────
        fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for r in [off, ref_on]:
            m = r["m"]
            lbl = "OFF: stab − ef" if not r["on"] else f"{r['name']}: ZMP_WBC − ef"
            axs[0].plot(r["t"][m], r["e_zmp"][m, 0] * 1e3, c=r["c"], lw=0.7, label=lbl)
            axs[1].plot(r["t"][m], r["e_zmp"][m, 1] * 1e3, c=r["c"], lw=0.7, label=lbl)
            axs[2].plot(r["t"][m], nrm(r["e_zmp"][m]) * 1e3, c=r["c"], lw=0.7, label=lbl)
        shade_ss(axs[2], off)
        for a, y in zip(axs, ["e_x [mm]", "e_y [mm]", "|e| [mm]"]):
            a.set_ylabel(y); a.grid(alpha=0.3); a.legend(loc="upper right", fontsize=8)
        axs[0].set_title("ZMP tracking error (OFF: stabilizer − ef_zmp; ON: WBC contact-force ZMP − ef_zmp)")
        axs[-1].set_xlabel("t [s]   (blue band: left SS, red band: right SS — OFF run)")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 2. ZMP trajectories ────────────────────────────────────────────
        fig, axs = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        for j, r in enumerate([off, ref_on]):
            m = r["m"]
            for i, an in enumerate("xy"):
                a = axs[i, j]
                a.plot(r["t"][m], r["stab"][m, i], c="k", lw=1.0, label="stabilizer ZMP")
                a.plot(r["t"][m], r["wbc_zmp"][m, i], c="tab:green", lw=0.7, alpha=0.8, label="WBC contact-force ZMP")
                a.plot(r["t"][m], r["ef"][m, i], c=r["c"], lw=0.8, label="ef_zmp (estimated)")
                a.set_ylabel(f"{an} [m]"); a.grid(alpha=0.3); a.set_title(r["name"])
                a.legend(loc="upper left", fontsize=8)
        for a in axs[1]:
            a.set_xlabel("t [s]")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 3. Sweep: metrics vs weight ────────────────────────────────────
        w = np.array([float(r["label"]) for r in ons])
        keys = [["ZMP metric RMS |e| [mm]", "stab−ef RMS |e| [mm]", "stab−WBC RMS |e| [mm]"],
                ["CoM RMS x [mm]", "CoM RMS y [mm]", "CoM max |e| [mm]"],
                ["wrist RMS |e| L [mm]", "wrist RMS |e| R [mm]",
                 "SS: support-side hand drop [mm]", "SS: swing-side hand drop [mm]"],
                ["Σ_j RMS τ_j [Nm]", "legs Σ RMS τ [Nm]", "arms Σ RMS τ [Nm]", "mean ‖Δτ‖/dt [Nm/s]"]]
        titles = ["ZMP", "CoM", "Wrists", "Effort"]
        fig, axs = plt.subplots(2, 2, figsize=(14, 9))
        for a, ks, tt in zip(axs.flat, keys, titles):
            for k, col in zip(ks, plt.cm.tab10.colors):
                a.semilogx(w, [M[r["name"]][k] for r in ons], "o-", c=col, label=k)
                a.axhline(M["OFF"][k], c=col, ls="--", lw=1)
            a.set_title(f"{tt}  (solid: ON vs weight, dashed: OFF)"); a.set_xlabel("weight_force_tracking")
            a.grid(alpha=0.3, which="both"); a.legend(fontsize=7)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 4. CoM error over time ─────────────────────────────────────────
        fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for r in runs:
            m = r["m"]
            lw, al = (0.9, 1) if r is off or r is ref_on else (0.5, 0.6)
            for i in range(3):
                axs[i].plot(r["t"][m], r["e_com"][m, i] * 1e3, c=r["c"], lw=lw, alpha=al, label=r["name"])
        for a, y in zip(axs, "xyz"):
            a.set_ylabel(f"e_{y} [mm]"); a.grid(alpha=0.3)
        axs[0].legend(loc="upper right", fontsize=8, ncol=3)
        axs[0].set_title("CoM tracking error: desired − actual")
        axs[-1].set_xlabel("t [s]")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 5. Wrists ──────────────────────────────────────────────────────
        fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        for a, r in zip(axs[:2], [off, ref_on]):
            m = r["m"]
            shade_ss(a, r)
            a.plot(r["t"][m], r["e_lw"][m, 2] * 1e3, c="tab:blue", lw=0.8, label="left hand")
            a.plot(r["t"][m], r["e_rw"][m, 2] * 1e3, c="tab:red", lw=0.8, label="right hand")
            a.set_ylabel("z_des − z [mm]"); a.grid(alpha=0.3); a.legend(loc="upper right", fontsize=8)
            a.set_title(f"{r['name']}: wrist height error (>0 = hand lower than desired)  "
                        "— blue band: left SS, red band: right SS")
        for r in runs:
            m = r["m"]
            axs[2].plot(r["t"][m], (r["lw"][m, 2] - r["rw"][m, 2]) * 1e3, c=r["c"], lw=0.7, label=r["name"])
        axs[2].set_ylabel("z_L − z_R [mm]"); axs[2].grid(alpha=0.3); axs[2].legend(fontsize=8, ncol=3)
        axs[2].set_title("Wrist height asymmetry"); axs[2].set_xlabel("t [s]")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 6. Control effort per joint ────────────────────────────────────
        x = np.arange(len(joints))
        bw = 0.8 / len(runs)
        fig, axs = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
        for k, r in enumerate(runs):
            tau = r["tau"][r["m"]]
            axs[0].bar(x - 0.4 + bw * (k + 0.5), rms(tau), bw, color=r["c"], label=r["name"])
            axs[1].bar(x - 0.4 + bw * (k + 0.5), np.abs(tau).max(0), bw, color=r["c"])
        axs[0].set_ylabel("RMS torque [Nm]"); axs[0].legend(ncol=len(runs), fontsize=8)
        axs[0].set_title("Control effort per joint (input_torque), walking window")
        axs[1].set_ylabel("peak |torque| [Nm]")
        for a in axs:
            a.grid(alpha=0.3, axis="y")
        axs[1].set_xticks(x); axs[1].set_xticklabels(short, rotation=75, fontsize=8)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 7. Effort share by group + ΔRMS per joint (nominal ON vs OFF) ──
        fig, axs = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 2]})
        shares = []
        for r in runs:
            e = (r["tau"][r["m"]] ** 2).sum(0)
            shares.append([e[list(g)].sum() / e.sum() * 100 for g in GROUPS.values()])
        shares = np.array(shares)
        bottom = np.zeros(len(runs))
        for gi, g in enumerate(GROUPS):
            axs[0].bar(range(len(runs)), shares[:, gi], bottom=bottom, label=g, color=plt.cm.Pastel1.colors[gi])
            bottom += shares[:, gi]
        axs[0].set_xticks(range(len(runs))); axs[0].set_xticklabels([r["name"] for r in runs], rotation=30, fontsize=8)
        axs[0].set_ylabel("share of Σ τ² [%]"); axs[0].legend(fontsize=8, loc="lower right")
        rel = (rms(ref_on["tau"][ref_on["m"]]) - rms(off["tau"][off["m"]])) / rms(off["tau"][off["m"]]) * 100
        axs[1].bar(x, rel, color=np.where(rel > 0, "#1f77b4", C_OFF))
        axs[1].axhline(0, c="k", lw=0.8)
        axs[1].set_xticks(x); axs[1].set_xticklabels(short, rotation=75, fontsize=7)
        axs[1].set_ylabel("ΔRMS [%]"); axs[1].grid(alpha=0.3, axis="y")
        axs[1].set_title(f"Relative RMS-torque change, {ref_on['name']} w.r.t. OFF")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 8. Arm + ankle-roll torques over time ──────────────────────────
        sel = [5, 11, 12, 13, 15, 16, 18, 22, 23, 25]
        fig, axs = plt.subplots(5, 2, figsize=(16, 13), sharex=True)
        for k, a in zip(sel, axs.T.flat):
            for r in [off, ref_on]:
                a.plot(r["t"][r["m"]], r["tau"][r["m"], k], c=r["c"], lw=0.6, label=r["name"])
            a.set_title(short[k], fontsize=9); a.grid(alpha=0.3)
        axs[0, 0].legend(fontsize=8)
        fig.suptitle("Selected joint torques [Nm]"); fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ── 9. Summary table ───────────────────────────────────────────────
        names = [r["name"] for r in runs]
        fig, a = plt.subplots(figsize=(14, 8)); a.axis("off")
        cells = [[k] + [f"{M[n][k]:.2f}" for n in names] for k in M["OFF"]]
        tb = a.table(cellText=cells, colLabels=["metric (walking window)"] + names, loc="center",
                     colWidths=[0.3] + [0.7 / len(names)] * len(names))
        tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
        a.set_title("Summary — ZMP metric: OFF = stab − ef, ON = ZMP_WBC − ef")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    names = [r["name"] for r in runs]
    print(f"{'metric':34s}" + "".join(f"{n:>14s}" for n in names))
    for k in M["OFF"]:
        print(f"{k:34s}" + "".join(f"{M[n][k]:14.2f}" for n in names))


if __name__ == "__main__":
    main()
