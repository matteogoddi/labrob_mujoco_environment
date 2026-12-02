"""Run matched physical curved-carry trials and report the observed CRG effect."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HANDS = ("fl", "fr", "ll", "lr")
ROOT = Path(__file__).resolve().parents[1]


def opposing_moment(data):
    # Remove the net moment accelerating the box. Count only the part that
    # actually cancels between carriers, about the same point and world axis.
    left, right = data["follower_box_mz"], data["leader_box_mz"]
    return np.maximum(0., (np.abs(left) + np.abs(right) - np.abs(left + right)) / 2.)


def rms(values):
    return float(np.sqrt(np.mean(values ** 2)))


def course_centerline(data):
    # Average one left/right gait cycle about each timestamp to expose the
    # route of the box through alternating support sway. The raw path is kept.
    t = data["time"]
    lo = np.searchsorted(t, t - 2.1)
    hi = np.searchsorted(t, t + 2.1, side="right")
    def average(values):
        prefix = np.r_[0., np.cumsum(values)]
        return (prefix[hi] - prefix[lo]) / (hi - lo)
    return average(data["box_x"]), average(data["box_y"]), average(np.unwrap(data["box_yaw"]))


def measure(data, duration, exit_code, enabled, course="arc"):
    t = data["time"]
    metrics = {"exit_code": exit_code, "end_s": float(t[-1])}
    failures = []
    if not all(np.isfinite(data[key]).all() for key in data.dtype.names):
        return metrics, ["nonfinite telemetry"]
    if not (np.all(np.diff(t) > 0) and np.all(data["crg_on"] == enabled)):
        return metrics, ["invalid timestamps or CRG mode"]
    if exit_code or t[-1] < duration - 0.02:
        failures.append("incomplete trial")
    walk, turn = data["walk_cmd"] != 0, data["turn_cmd"] != 0
    if not np.any(walk) or np.count_nonzero(turn) < 2:
        return metrics, failures + ["did not reach turn window"]
    # All samples of the commanded turn enter the moment metric, including
    # samples with intermittent contact. The independent grasp gates below
    # prevent losing the payload from being credited as a load reduction.
    mz = opposing_moment(data)
    start = np.flatnonzero(walk)[0]
    carry = slice(start, None)
    waist = np.unwrap(data["follower_waist_yaw"][carry])
    # Average the standing endpoints to suppress the alternating support sway.
    before = (t >= t[start] - .25) & (t <= t[start])
    after = t >= t[-1] - .25
    def displacement(key):
        x = np.unwrap(data[key]) if key.endswith("yaw") else data[key]
        return float(np.mean(x[after]) - np.mean(x[before]))

    swing_counts = {}
    for foot in HANDS:
        z = data[foot + "_foot_z"]
        swinging = ((t >= t[start]) & (data[foot + "_foot_load"] < 5)
                    & (z > np.mean(z[before]) + .006))
        transitions = np.diff(np.r_[False, swinging, False].astype(int))
        begins = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1) - 1
        swing_counts[foot] = int(np.count_nonzero(t[ends] - t[begins] >= .1))
    pinched = np.logical_and.reduce([data[h + "_pinched"] > 0 for h in HANDS])
    slip = np.maximum.reduce([data[h + "_slip"] for h in HANDS])
    metrics.update(
        turn_start_s=float(t[turn][0]),
        opposing_yaw_rms_nm=rms(mz[turn]),
        opposing_yaw_peak_nm=float(np.max(mz[turn])),
        half_difference_rms_nm=rms((data["follower_box_mz"][turn] - data["leader_box_mz"][turn]) / 2),
        box_forward_m=displacement("box_x"),
        box_lateral_m=displacement("box_y"),
        box_turn_deg=float(np.rad2deg(displacement("box_yaw"))),
        follower_waist_range_deg=float(np.rad2deg(np.ptp(waist))),
        follower_crg_peak_deg=float(np.rad2deg(np.max(np.abs(data["follower_crg_yaw_ref"][turn])))),
        four_hand_pinch_fraction=float(np.mean(pinched[carry])),
        max_handle_drift_m=float(np.max(slip[carry])),
        min_foot_advance_m=min(displacement(h + "_foot_x") for h in HANDS),
        measured_swings_by_foot=swing_counts,
        feet_center_lateral_m=float(np.mean([displacement(h + "_foot_y") for h in HANDS])),
        follower_heading_change_deg=float(np.rad2deg(displacement("follower_yaw"))),
        leader_heading_change_deg=float(np.rad2deg(displacement("leader_yaw"))),
        final_stand_s=float(t[-1] - t[walk][-1]),
        final_box_motion_m=float(np.hypot(np.ptp(data["box_x"][after]), np.ptp(data["box_y"][after]))),
        final_min_foot_load_n=float(min(np.mean(data[h + "_foot_load"][after]) for h in HANDS)),
        wbc_failed_samples=int(np.count_nonzero((data["follower_qp"] != 0) | (data["leader_qp"] != 0))),
        box_floor_samples=int(np.count_nonzero(data["box_floor_contact"])),
        min_pelvis_up=float(min(np.min(data[role + "_up"]) for role in ("leader", "follower"))),
    )
    if "fl_min_jaw_normal" in data.dtype.names:
        weakest = np.minimum.reduce([data[h + "_min_jaw_normal"] for h in HANDS])
        utilization = np.maximum.reduce([data[h + "_max_jaw_friction_fraction"] for h in HANDS])
        metrics["weakest_jaw_normal_p05_n"] = float(np.percentile(weakest[carry], 5))
        metrics["friction_utilization_p95"] = float(np.percentile(utilization[carry], 95))
    if "box_inertial_mz" in data.dtype.names:
        balance = data["follower_box_mz"] + data["leader_box_mz"] - data["box_inertial_mz"]
        metrics["yaw_moment_balance_max_nm"] = float(np.max(np.abs(balance[carry])))
        if metrics["yaw_moment_balance_max_nm"] > 1e-5:
            failures.append("contact yaw moments disagree with payload angular dynamics")
    for role, hand in (("follower", "f"), ("leader", "l")):
        metrics[role + "_mean_vertical_load_n"] = float(-np.mean(
            data[hand + "l_fz"][carry] + data[hand + "r_fz"][carry]))
    if course == "s":
        _, y, heading = course_centerline(data)
        t0, t1 = np.flatnonzero(walk)[[0,-1]]
        heading = np.rad2deg(heading[t0:t1+1])
        y = y[t0:t1+1]
        # Measure actual changes in each direction without relying on the
        # sign of the final yaw (an S can end on its original heading).
        for key, series in (("yaw", heading), ("lateral", y)):
            metrics[key + "_rise"] = float(np.max(series - np.minimum.accumulate(series)))
            metrics[key + "_fall"] = float(np.max(np.maximum.accumulate(series) - series))
        if not (np.any(data["turn_cmd"] < 0) and np.any(data["turn_cmd"] > 0)
                and min(metrics["yaw_rise"], metrics["yaw_fall"]) >= 5
                and min(metrics["lateral_rise"], metrics["lateral_fall"]) >= .01):
            failures.append("S course needs both measured headings and lateral travel in opposite directions")
    elif metrics["box_turn_deg"] < 2:
        failures.append("insufficient positive box yaw")
    for test, reason in [
        (metrics["box_forward_m"] >= .03, "insufficient forward transport"),
        (metrics["min_foot_advance_m"] > .01, "feet did not all advance"),
        (min(swing_counts.values()) > 0, "missing measured swing on one or more feet"),
        (metrics["final_stand_s"] >= 1., "trial ended before terminal hold"),
        (metrics["final_box_motion_m"] < .01 and metrics["final_min_foot_load_n"] > 5.,
         "terminal pose has not settled on both feet"),
        (metrics["four_hand_pinch_fraction"] >= .95, "intermittent or missing four-hand grasp"),
        (metrics["max_handle_drift_m"] <= .02, "handle drift exceeds 20 mm"),
        (metrics["box_floor_samples"] == 0, "box touched floor"),
        (metrics["wbc_failed_samples"] / len(t) <= .01, "more than 1% failed WBC samples"),
        (metrics["min_pelvis_up"] >= .85, "excessive pelvis tilt"),
    ]:
        if not test:
            failures.append(reason)
    return metrics, failures


def draw(trials, output, course="arc"):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7))
    path, waist, moment, cargo, heading, grip = axes.ravel()
    for mode, data in trials.items():
        t = data["time"]
        label = "Follower CRG " + mode
        # The box sways at every change of support. The feet centroid shows
        # the direction of the carrier formation through that sway.
        center = [np.mean([data[h + "_foot_" + axis] for h in HANDS], axis=0)
                  for axis in ("x", "y")]
        line, = path.plot(center[0] * 100, center[1] * 100, label=label)
        cargo.plot(data["box_x"] * 100, data["box_y"] * 100, linewidth=.9,
                   color=line.get_color(), alpha=.25 if course == "s" else 1.)
        if course == "s":
            x, y, _ = course_centerline(data)
            cargo.plot(x * 100, y * 100, color=line.get_color(), linewidth=2)
        heading.plot(t, np.rad2deg(np.unwrap(data["box_yaw"])))
        path.plot(center[0][-1] * 100, center[1][-1] * 100, "o", ms=4, color=line.get_color())
        moment.plot(t, opposing_moment(data), label=label, linewidth=.9)
        waist.plot(t, np.rad2deg(data["follower_waist_yaw"]), label=label)
        drift = np.maximum.reduce([data[h + "_slip"] for h in HANDS])
        grip.plot(t, 1000 * drift, label=label)
    path.set(xlabel="World x (cm)", ylabel="World y (cm)",
             title="Centre of the four feet", aspect="equal", adjustable="datalim")
    cargo.set(xlabel="World x (cm)", ylabel="World y (cm)", title="Payload path and gait sway", aspect="equal")
    heading.set(xlabel="Time (s)", ylabel="World heading (deg)", title="Measured payload yaw")
    moment.set(xlabel="Time (s)", ylabel="Opposing moment (N m)", title="Yaw load shared in opposition")
    waist.set(xlabel="Time (s)", ylabel="Joint angle (deg)", title="Measured follower waist yaw")
    grip.set(xlabel="Time (s)", ylabel="Relative drift (mm)", title="Worst of four grasps")
    for ax in axes.ravel():
        ax.grid(alpha=.22)
    moment.legend(fontsize=8)
    if "on" in trials:
        data = trials["on"]
        when = data["turn_cmd"] != 0
        if np.any(when):
            for ax in (moment, waist, heading, grip):
                ax.axvspan(data["time"][when][0], data["time"][when][-1], color="grey", alpha=.09)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def summarize(output, duration, exit_codes, course="arc"):
    trials, summary, failures = {}, {}, {}
    for mode, code in exit_codes.items():
        csv = output / (mode + ".csv")
        if not csv.exists() or csv.stat().st_size == 0:
            summary[mode], failures[mode] = {"exit_code": code}, ["missing telemetry"]
            continue
        data = np.atleast_1d(np.genfromtxt(str(csv), names=True, delimiter=","))
        if not len(data):
            summary[mode], failures[mode] = {"exit_code": code}, ["empty telemetry"]
            continue
        trials[mode] = data
        summary[mode], failures[mode] = measure(data, duration, code, mode == "on", course)
    if trials:
        draw(trials, output / "comparison.png", course)
    reduction = None
    if not any(failures.values()):
        baseline = summary["off"]["opposing_yaw_rms_nm"]
        if baseline > .02:
            reduction = 100 * (1 - summary["on"]["opposing_yaw_rms_nm"] / baseline)
        for key in ("time", "walk_cmd", "turn_cmd", "follower_turn_cmd"):
            if not np.array_equal(trials["on"][key], trials["off"][key]):
                failures["on"].append("unmatched " + key)
        if not failures["on"]:
            before = trials["on"]["crg_active"] == 0
            for key in ("box_x", "box_y", "box_z", "follower_waist_yaw", "follower_box_mz"):
                if not np.allclose(trials["on"][key][before], trials["off"][key][before], atol=1e-8, rtol=0):
                    failures["on"].append("unmatched preactivation " + key)
        if summary["on"]["box_forward_m"] < .8 * summary["off"]["box_forward_m"]:
            failures["on"].append("less than 80% of baseline forward progress")
        for metric in (("yaw_rise", "yaw_fall") if course == "s" else ("box_turn_deg",)):
            if summary["on"][metric] < .8 * summary["off"][metric]:
                failures["on"].append("less than 80% of baseline " + metric)
    supported = not any(failures.values()) and reduction is not None and reduction >= 5 and summary["on"]["follower_crg_peak_deg"] > .01
    report = dict(course=course, trials=summary, unmet=failures, opposing_rms_reduction_percent=reduction,
                  observed_benefit=bool(supported))
    message = json.dumps(report, indent=2, allow_nan=False)
    (output / "summary.json").write_text(message + "\n")
    print(message)
    return 0 if supported else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/dual_transport")
    parser.add_argument("--scene", type=Path, help="Override the shared MuJoCo scene for both trials")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--course", choices=("s", "arc"), default="s")
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    duration = args.duration if args.duration is not None else (55.0 if args.course == "s" else 18.0)
    args.output.mkdir(parents=True, exist_ok=True)
    exit_codes = {}
    for mode in ("off", "on"):
        csv = (args.output / (mode + ".csv")).resolve()
        cmd = [str(args.binary.resolve()), "--course", args.course, "--crg", mode,
               "--duration", str(duration), "--output", str(csv)]
        if args.scene:
            cmd.extend(["--scene", str(args.scene.resolve())])
        cmd.extend(["--poses", str((args.output / (mode + "_poses.csv")).resolve())])
        # A failed startup must never be measured against an earlier CSV.
        csv.write_text("")
        with (args.output / (mode + ".log")).open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=args.output,
                                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_THREAD_LIMIT="1"))
        exit_codes[mode] = result.returncode
    return summarize(args.output, duration, exit_codes, args.course)


if __name__ == "__main__":
    raise SystemExit(main())
