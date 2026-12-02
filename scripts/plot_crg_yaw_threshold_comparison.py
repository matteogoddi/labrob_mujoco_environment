#!/usr/bin/env python3
"""Plot the rho=0.5 low/high bimanual yaw-moment gait experiments.

The comparison holds the common forward force at 5 N/hand:

* low moment:  left/right Fx = 4.5/5.5 N, below the gait-yaw threshold;
* high moment: left/right Fx = 4.0/6.0 N, above the threshold.

Each run is rendered as an independent figure with identical axes. This keeps
the low-moment CRG-only response and the high-moment CRG-plus-gait response
readable without overlaying two dense 40 s traces. A matched 5-by-2 figure is
also exported for direct side-by-side comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_crg_gait_evidence import (
    BLUE,
    GOLD,
    GREY,
    INK,
    LIGHT_GREY,
    ORANGE,
    NamedLog,
    _load_metadata,
    _load_named_log,
)


PURPLE = "#7A3E9D"
GREEN = "#009E73"
PALE_BLUE = "#DCEEF8"
PALE_GOLD = "#F7EED6"

FILES = {
    "force": "applied_external_wrist_force.txt",
    "crg": "crg_gait_input.txt",
    "state": "interaction_gait_state.txt",
    "progress": "interaction_gait_progress.txt",
    "torso": "compliance_torso_state.txt",
    "wbc_torso": "wbc_torso_orientation_tracking.txt",
    "solver": "wbc_solver_quality.txt",
    "metadata": "compliance_test_metadata.txt",
}

MATCHED_METADATA_KEYS = (
    "crg_rho",
    "crg_admittance_scale",
    "crg_arm_ma_translation_kg",
    "crg_arm_da_translation_n_s_per_m",
    "crg_arm_ka_translation_n_per_m",
    "crg_admittance_translation_limit_m",
    "torso_compliance_wbc_test",
    "wbc_use_interaction_wrench",
    "gait_from_crg",
    "gait_thresholded_yaw",
    "gait_common_deadband_m",
    "gait_common_kp_per_sec",
    "gait_activation_dwell_msec",
    "gait_maximum_continuous_translation_steps",
    "gait_maximum_step_length_change_m",
    "gait_maximum_step_length_m",
    "gait_maximum_forward_velocity_mps",
    "gait_yaw_moment_enter_nm",
    "gait_yaw_moment_exit_nm",
    "gait_yaw_error_deadband_rad",
    "gait_yaw_kp_per_sec",
    "gait_yaw_rate_limit_radps",
    "gait_yaw_step_limit_rad",
    "gait_yaw_step_slew_rad",
    "gait_yaw_total_limit_rad",
    "gait_starting_duration_msec",
    "gait_single_support_duration_msec",
    "gait_double_support_duration_msec",
    "gait_stopping_duration_msec",
    "external_force_start_sec",
    "external_force_duration_sec",
    "external_force_ramp_sec",
    "expected_stop_sec",
)


@dataclass
class YawRun:
    label: str
    source: Path
    logs: Dict[str, NamedLog]
    metadata: Dict[str, str]


def load_run(label: str, source: Path) -> YawRun:
    if not source.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {source}")
    logs = {
        key: _load_named_log(source / filename)
        for key, filename in FILES.items()
        if key != "metadata"
    }
    metadata = _load_metadata(source / FILES["metadata"])
    return YawRun(label=label, source=source, logs=logs, metadata=metadata)


def metadata_float(metadata: Mapping[str, str], key: str) -> float:
    if key not in metadata:
        raise KeyError(f"Metadata is missing '{key}'")
    value = float(metadata[key])
    if not math.isfinite(value):
        raise ValueError(f"Metadata '{key}' is not finite")
    return value


def seconds(log: NamedLog) -> np.ndarray:
    if "time_msec" in log.index:
        return 1.0e-3 * log.column("time_msec")
    return log.column("time")


def mask(time: np.ndarray, start: float, end: float) -> np.ndarray:
    return (time >= start - 1.0e-12) & (time < end - 1.0e-12)


def relative_angle(angle_rad: np.ndarray) -> np.ndarray:
    unwrapped = np.unwrap(np.asarray(angle_rad, dtype=float))
    return unwrapped - unwrapped[0]


def wrapped_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.arctan2(
        np.sin(first - second),
        np.cos(first - second),
    )


def downsample_indices(length: int, maximum_points: int = 5000) -> np.ndarray:
    stride = max(1, int(math.ceil(length / maximum_points)))
    indices = np.arange(0, length, stride, dtype=int)
    if indices[-1] != length - 1:
        indices = np.r_[indices, length - 1]
    return indices


def landing_rows(run: YawRun) -> List[Dict[str, float]]:
    state = run.logs["state"]
    progress = run.logs["progress"]
    state_time = seconds(state)
    progress_time = seconds(progress)
    completed = state.column("completed_steps")
    landings = np.flatnonzero(
        np.r_[False, np.diff(completed) > 0.5]
    )
    plan_relative = relative_angle(progress.column("plan_mean_yaw"))
    actual_relative = relative_angle(progress.column("actual_mean_yaw"))
    rows: List[Dict[str, float]] = []
    for index in landings:
        progress_index = int(
            np.argmin(np.abs(progress_time - state_time[index]))
        )
        rows.append(
            {
                "step": int(round(completed[index])),
                "time_s": float(state_time[index]),
                "desired_step_yaw_deg": float(
                    np.degrees(state.column("desired_yaw_step")[index])
                ),
                "applied_step_yaw_deg": float(
                    np.degrees(state.column("applied_yaw_step")[index])
                ),
                "cumulative_yaw_deg": float(
                    np.degrees(state.column("cumulative_yaw")[index])
                ),
                "planned_heading_deg": float(
                    np.degrees(plan_relative[progress_index])
                ),
                "actual_heading_deg": float(
                    np.degrees(actual_relative[progress_index])
                ),
            }
        )
    return rows


def reconstruct_pair_moment(force: NamedLog) -> np.ndarray:
    midpoint_x = 0.5 * (
        force.column("l_px") + force.column("r_px")
    )
    midpoint_y = 0.5 * (
        force.column("l_py") + force.column("r_py")
    )
    return (
        (force.column("l_px") - midpoint_x) * force.column("l_fy")
        - (force.column("l_py") - midpoint_y) * force.column("l_fx")
        + (force.column("r_px") - midpoint_x) * force.column("r_fy")
        - (force.column("r_py") - midpoint_y) * force.column("r_fx")
    )


def analyze_run(run: YawRun) -> Dict[str, object]:
    force = run.logs["force"]
    crg = run.logs["crg"]
    state = run.logs["state"]
    progress = run.logs["progress"]
    torso = run.logs["torso"]
    wbc_torso = run.logs["wbc_torso"]
    solver = run.logs["solver"]

    force.require(
        (
            "l_px",
            "l_py",
            "l_fx",
            "l_fy",
            "r_px",
            "r_py",
            "r_fx",
            "r_fy",
        )
    )
    crg.require(("l_dxf0", "r_dxf0"))
    state.require(
        (
            "pair_yaw_moment",
            "yaw_gate_active",
            "yaw_gate_activated",
            "yaw_gate_deactivated",
            "yaw_error",
            "command_wz",
            "desired_yaw_step",
            "applied_yaw_step",
            "cumulative_yaw",
            "completed_steps",
            "rejected",
        )
    )
    progress.require(
        (
            "actual_mean_yaw",
            "plan_mean_yaw",
            "sim_base_z",
        )
    )
    torso.require(
        (
            "xbfinal5",
            "l_arm0",
            "r_arm0",
            "qp_solved",
        )
    )
    wbc_torso.require(
        (
            "nom_yaw",
            "des_yaw",
            "cur_yaw",
            "err_rotvec_z",
        )
    )
    solver.require(
        (
            "status",
            "equality_residual_inf",
            "inequality_violation_inf",
        )
    )

    start = metadata_float(run.metadata, "external_force_start_sec")
    duration = metadata_float(
        run.metadata, "external_force_duration_sec"
    )
    ramp = metadata_float(run.metadata, "external_force_ramp_sec")
    core_start = start + ramp
    core_end = start + duration - ramp
    pre_start, pre_end = core_start, core_start + 1.0
    late_start, late_end = core_end - 2.0, core_end
    recovery_start = min(
        metadata_float(run.metadata, "expected_stop_sec") - 8.0,
        start + duration + 4.0,
    )
    recovery_end = metadata_float(run.metadata, "expected_stop_sec") - 1.0

    force_time = seconds(force)
    crg_time = seconds(crg)
    state_time = seconds(state)
    progress_time = seconds(progress)
    torso_time = seconds(torso)
    wbc_time = seconds(wbc_torso)
    solver_time = seconds(solver)
    force_core = mask(force_time, core_start, core_end)
    state_core = mask(state_time, core_start, core_end)
    torso_pre = mask(torso_time, pre_start, pre_end)
    torso_late = mask(torso_time, late_start, late_end)
    progress_late = mask(progress_time, late_start, late_end)
    progress_recovery = mask(
        progress_time, recovery_start, recovery_end
    )
    wbc_core = mask(wbc_time, core_start, core_end)
    solver_active = mask(solver_time, start, start + duration)

    left_force = force.column("l_fx")
    right_force = force.column("r_fx")
    common_force = 0.5 * (left_force + right_force)
    pair_moment_from_force = reconstruct_pair_moment(force)
    # WalkingManager consumes the CRG/gait input from the preceding 2 ms
    # controller sample. The logged state therefore matches force[t-0.002].
    reconstructed_at_state = np.interp(
        state_time - 0.002,
        force_time,
        pair_moment_from_force,
    )
    moment_reconstruction_error = (
        reconstructed_at_state - state.column("pair_yaw_moment")
    )

    actual_heading = relative_angle(
        progress.column("actual_mean_yaw")
    )
    planned_heading = relative_angle(
        progress.column("plan_mean_yaw")
    )
    pre_crg_yaw = float(
        np.mean(np.abs(torso.column("xbfinal5")[torso_pre]))
    )
    late_crg_yaw = float(
        np.mean(np.abs(torso.column("xbfinal5")[torso_late]))
    )
    crg_relief_fraction = (
        (pre_crg_yaw - late_crg_yaw) / pre_crg_yaw
        if pre_crg_yaw > 1.0e-12
        else 0.0
    )
    late_gait_yaw = float(
        np.mean(np.abs(actual_heading[progress_late]))
    )
    late_gait_share = (
        late_gait_yaw / (late_gait_yaw + late_crg_yaw)
        if late_gait_yaw + late_crg_yaw > 1.0e-12
        else 0.0
    )

    nominal_to_desired = wrapped_difference(
        wbc_torso.column("des_yaw"),
        wbc_torso.column("nom_yaw"),
    )
    nominal_to_current = wrapped_difference(
        wbc_torso.column("cur_yaw"),
        wbc_torso.column("nom_yaw"),
    )

    return {
        "label": run.label,
        "source": str(run.source),
        "rho": metadata_float(run.metadata, "crg_rho"),
        "force_start_s": start,
        "force_end_s": start + duration,
        "core_start_s": core_start,
        "core_end_s": core_end,
        "mean_left_fx_n": float(np.mean(left_force[force_core])),
        "mean_right_fx_n": float(np.mean(right_force[force_core])),
        "mean_common_fx_n": float(np.mean(common_force[force_core])),
        "common_force_impulse_ns": float(
            np.trapz(common_force, force_time)
        ),
        "mean_pair_yaw_moment_nm": float(
            np.mean(state.column("pair_yaw_moment")[state_core])
        ),
        "max_abs_pair_yaw_moment_nm": float(
            np.max(np.abs(state.column("pair_yaw_moment")[state_core]))
        ),
        "moment_reconstruction_max_error_nm": float(
            np.max(np.abs(moment_reconstruction_error))
        ),
        "mean_yaw_error_deg": float(
            np.degrees(np.mean(state.column("yaw_error")[state_core]))
        ),
        "gate_activation_count": int(
            round(np.sum(state.column("yaw_gate_activated")))
        ),
        "gate_deactivation_count": int(
            round(np.sum(state.column("yaw_gate_deactivated")))
        ),
        "gate_active_fraction_core": float(
            np.mean(state.column("yaw_gate_active")[state_core])
        ),
        "max_abs_command_wz_radps": float(
            np.max(np.abs(state.column("command_wz")))
        ),
        "max_abs_applied_step_yaw_deg": float(
            np.degrees(
                np.max(np.abs(state.column("applied_yaw_step")))
            )
        ),
        "maximum_cumulative_yaw_deg": float(
            np.degrees(
                np.max(np.abs(state.column("cumulative_yaw")))
            )
        ),
        "planned_final_yaw_deg": float(
            np.degrees(np.mean(planned_heading[progress_recovery]))
        ),
        "actual_final_yaw_deg": float(
            np.degrees(np.mean(actual_heading[progress_recovery]))
        ),
        "final_yaw_tracking_error_deg": float(
            np.degrees(
                np.mean(
                    actual_heading[progress_recovery]
                    - planned_heading[progress_recovery]
                )
            )
        ),
        "completed_steps": int(
            round(np.max(state.column("completed_steps")))
        ),
        "command_rejection_count": int(
            round(np.sum(state.column("rejected")))
        ),
        "plan_submission_count": int(
            round(np.sum(state.column("submitted")))
        ),
        "plan_replan_count": int(
            round(np.sum(state.column("replanned")))
        ),
        "stop_plan_count": int(
            round(np.sum(state.column("stopping")))
        ),
        "minimum_base_z_m": float(
            np.min(progress.column("sim_base_z"))
        ),
        "crg_qp_solved_fraction": float(
            np.mean(torso.column("qp_solved") > 0.5)
        ),
        "wbc_nonzero_status_fraction_active": float(
            np.mean(solver.column("status")[solver_active] != 0.0)
        ),
        "wbc_max_equality_residual": float(
            np.max(solver.column("equality_residual_inf"))
        ),
        "wbc_max_inequality_violation": float(
            np.max(solver.column("inequality_violation_inf"))
        ),
        "wbc_torso_offset_tracking_rmse_deg": float(
            np.degrees(
                np.sqrt(
                    np.mean(
                        (
                            nominal_to_current[wbc_core]
                            - nominal_to_desired[wbc_core]
                        )
                        ** 2
                    )
                )
            )
        ),
        "wbc_torso_rotvec_error_rmse_deg": float(
            np.degrees(
                np.sqrt(
                    np.mean(
                        wbc_torso.column("err_rotvec_z")[wbc_core]
                        ** 2
                    )
                )
            )
        ),
        "pre_rotation_crg_yaw_deg": float(
            np.degrees(pre_crg_yaw)
        ),
        "late_crg_yaw_deg": float(
            np.degrees(late_crg_yaw)
        ),
        "crg_yaw_relief_percent": float(
            100.0 * crg_relief_fraction
        ),
        "late_actual_gait_yaw_deg": float(
            np.degrees(late_gait_yaw)
        ),
        "late_gait_share_percent": float(
            100.0 * late_gait_share
        ),
        "late_left_arm_x_mm": float(
            1000.0 * np.mean(torso.column("l_arm0")[torso_late])
        ),
        "late_right_arm_x_mm": float(
            1000.0 * np.mean(torso.column("r_arm0")[torso_late])
        ),
        "landings": landing_rows(run),
        "_common_force": common_force,
        "_force_time": force_time,
        "_actual_heading": actual_heading,
        "_planned_heading": planned_heading,
    }


def shared_limits(
    runs: Sequence[YawRun],
    analyses: Sequence[Mapping[str, object]],
) -> Dict[str, Tuple[float, float]]:
    maximum_force = 0.0
    maximum_moment = 0.0
    crg_values: List[np.ndarray] = []
    yaw_errors: List[np.ndarray] = []
    decomposition: List[np.ndarray] = []
    yaw_rates: List[np.ndarray] = []
    yaw_steps: List[np.ndarray] = []
    headings: List[np.ndarray] = []
    for run, analysis in zip(runs, analyses):
        force = run.logs["force"]
        crg = run.logs["crg"]
        state = run.logs["state"]
        torso = run.logs["torso"]
        maximum_force = max(
            maximum_force,
            float(np.max(force.column("l_fx"))),
            float(np.max(force.column("r_fx"))),
        )
        maximum_moment = max(
            maximum_moment,
            float(np.max(np.abs(state.column("pair_yaw_moment")))),
        )
        left_mm = 1000.0 * crg.column("l_dxf0")
        right_mm = 1000.0 * crg.column("r_dxf0")
        crg_values.extend(
            (left_mm, right_mm, 0.5 * (left_mm - right_mm))
        )
        yaw_errors.append(np.degrees(state.column("yaw_error")))
        planned_deg = np.degrees(analysis["_planned_heading"])
        offset_deg = np.degrees(torso.column("xbfinal5"))
        decomposition.extend((planned_deg, offset_deg))
        yaw_rates.append(1000.0 * state.column("command_wz"))
        yaw_steps.extend(
            (
                np.degrees(state.column("desired_yaw_step")),
                np.degrees(state.column("applied_yaw_step")),
            )
        )
        headings.extend(
            (
                np.degrees(analysis["_actual_heading"]),
                planned_deg,
            )
        )

    def padded(values: Iterable[np.ndarray], minimum_padding: float) -> Tuple[float, float]:
        concatenated = np.concatenate(tuple(values))
        low = float(np.min(concatenated))
        high = float(np.max(concatenated))
        padding = max(minimum_padding, 0.08 * max(high - low, 1.0e-9))
        return low - padding, high + padding

    return {
        "force": (-0.2, maximum_force + 0.5),
        "moment": (-0.03, max(0.40, 1.12 * maximum_moment)),
        "crg": padded(crg_values, 0.5),
        "yaw_error": padded(yaw_errors, 0.03),
        "decomposition": padded(decomposition, 0.12),
        "yaw_rate": padded(yaw_rates, 0.15),
        "yaw_step": padded(yaw_steps, 0.025),
        "heading": padded(headings, 0.15),
    }


def add_force_window(
    axis: plt.Axes,
    start: float,
    end: float,
) -> None:
    axis.axvspan(
        start,
        end,
        color=PALE_BLUE,
        alpha=0.35,
        linewidth=0.0,
        zorder=0,
    )


def add_landing_lines(
    axes: Sequence[plt.Axes],
    landings: Sequence[Mapping[str, float]],
) -> None:
    for landing in landings:
        time_s = float(landing["time_s"])
        for axis in axes:
            axis.axvline(
                time_s,
                color=LIGHT_GREY,
                linewidth=0.65,
                zorder=0,
            )


def plot_run(
    run: YawRun,
    analysis: Mapping[str, object],
    limits: Mapping[str, Tuple[float, float]],
    output_path: Optional[Path],
    *,
    axes: Optional[Sequence[plt.Axes]] = None,
    show_legends: bool = True,
    show_row_titles: bool = True,
    show_primary_ylabels: bool = True,
    show_secondary_ylabels: bool = True,
) -> None:
    force = run.logs["force"]
    crg = run.logs["crg"]
    state = run.logs["state"]
    progress = run.logs["progress"]
    torso = run.logs["torso"]
    wbc_torso = run.logs["wbc_torso"]

    force_time = seconds(force)
    crg_time = seconds(crg)
    state_time = seconds(state)
    progress_time = seconds(progress)
    torso_time = seconds(torso)
    wbc_time = seconds(wbc_torso)
    indices = {
        "force": downsample_indices(len(force_time)),
        "crg": downsample_indices(len(crg_time)),
        "state": downsample_indices(len(state_time)),
        "progress": downsample_indices(len(progress_time)),
        "torso": downsample_indices(len(torso_time)),
        "wbc": downsample_indices(len(wbc_time)),
    }
    start = float(analysis["force_start_s"])
    end = float(analysis["force_end_s"])
    enter = metadata_float(
        run.metadata, "gait_yaw_moment_enter_nm"
    )
    exit_value = metadata_float(
        run.metadata, "gait_yaw_moment_exit_nm"
    )

    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.color": "#E7E9EC",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.9,
        }
    )
    if axes is None:
        fig, created_axes = plt.subplots(
            5,
            1,
            figsize=(11.0, 13.2),
            sharex=True,
            constrained_layout=True,
        )
        axes = tuple(created_axes)
    else:
        axes = tuple(axes)
        if len(axes) != 5:
            raise ValueError("plot_run requires exactly five primary axes")
        fig = axes[0].figure
    fig.patch.set_facecolor("white")

    force_index = indices["force"]
    axes[0].plot(
        force_time[force_index],
        force.column("l_fx")[force_index],
        color=BLUE,
        linewidth=1.7,
        label="left Fx",
    )
    axes[0].plot(
        force_time[force_index],
        force.column("r_fx")[force_index],
        color=ORANGE,
        linewidth=1.7,
        label="right Fx",
    )
    moment_axis = axes[0].twinx()
    state_index = indices["state"]
    moment_axis.plot(
        state_time[state_index],
        state.column("pair_yaw_moment")[state_index],
        color=PURPLE,
        linewidth=1.5,
        label="pair yaw moment",
    )
    moment_axis.axhline(
        enter,
        color=INK,
        linewidth=1.0,
        linestyle="--",
        label="enter threshold",
    )
    moment_axis.axhline(
        exit_value,
        color=GREY,
        linewidth=1.0,
        linestyle=":",
        label="exit threshold",
    )
    if show_primary_ylabels:
        axes[0].set_ylabel("Fx [N]")
    else:
        axes[0].tick_params(axis="y", labelleft=False)
    if show_secondary_ylabels:
        moment_axis.set_ylabel("pair moment [N·m]", color=PURPLE)
    else:
        moment_axis.tick_params(
            axis="y", right=False, labelright=False
        )
        moment_axis.spines["right"].set_visible(False)
    axes[0].set_ylim(*limits["force"])
    moment_axis.set_ylim(*limits["moment"])
    if show_row_titles:
        axes[0].set_title(
            "1  Applied bimanual force and physical yaw-moment gate"
        )
    handles, labels = axes[0].get_legend_handles_labels()
    handles2, labels2 = moment_axis.get_legend_handles_labels()
    if show_legends:
        axes[0].legend(
            handles + handles2,
            labels + labels2,
            loc="upper right",
            ncol=3,
            frameon=False,
        )

    crg_index = indices["crg"]
    left_crg_mm = 1000.0 * crg.column("l_dxf0")
    right_crg_mm = 1000.0 * crg.column("r_dxf0")
    differential_mm = 0.5 * (left_crg_mm - right_crg_mm)
    axes[1].plot(
        crg_time[crg_index],
        left_crg_mm[crg_index],
        color=BLUE,
        linewidth=1.45,
        label="left pre-allocation dx",
    )
    axes[1].plot(
        crg_time[crg_index],
        right_crg_mm[crg_index],
        color=ORANGE,
        linewidth=1.45,
        label="right pre-allocation dx",
    )
    axes[1].plot(
        crg_time[crg_index],
        differential_mm[crg_index],
        color=PURPLE,
        linewidth=1.35,
        label="differential ½(L−R)",
    )
    yaw_error_axis = axes[1].twinx()
    yaw_error_axis.plot(
        state_time[state_index],
        np.degrees(state.column("yaw_error")[state_index]),
        color=GOLD,
        linewidth=1.2,
        linestyle="--",
        label="cooperative yaw error",
    )
    if show_primary_ylabels:
        axes[1].set_ylabel("CRG translation [mm]")
    else:
        axes[1].tick_params(axis="y", labelleft=False)
    if show_secondary_ylabels:
        yaw_error_axis.set_ylabel("yaw error [deg]", color=GOLD)
    else:
        yaw_error_axis.tick_params(
            axis="y", right=False, labelright=False
        )
        yaw_error_axis.spines["right"].set_visible(False)
    axes[1].set_ylim(*limits["crg"])
    yaw_error_axis.set_ylim(*limits["yaw_error"])
    if show_row_titles:
        axes[1].set_title(
            "2  CRG hand response and geometry-consistent yaw intent"
        )
    handles, labels = axes[1].get_legend_handles_labels()
    handles2, labels2 = yaw_error_axis.get_legend_handles_labels()
    if show_legends:
        axes[1].legend(
            handles + handles2,
            labels + labels2,
            loc="upper right",
            ncol=2,
            frameon=False,
        )

    torso_index = indices["torso"]
    progress_index = indices["progress"]
    planned_heading_deg = np.degrees(analysis["_planned_heading"])
    crg_offset_deg = np.degrees(torso.column("xbfinal5"))
    planned_at_torso = np.interp(
        torso_time,
        progress_time,
        planned_heading_deg,
    )
    axes[2].plot(
        progress_time[progress_index],
        planned_heading_deg[progress_index],
        color=INK,
        linewidth=1.6,
        linestyle="--",
        label="gait nominal yaw",
    )
    axes[2].plot(
        torso_time[torso_index],
        crg_offset_deg[torso_index],
        color=GOLD,
        linewidth=1.55,
        label="CRG torso yaw offset",
    )
    axes[2].plot(
        torso_time[torso_index],
        (
            planned_at_torso[torso_index]
            + crg_offset_deg[torso_index]
        ),
        color=GREEN,
        linewidth=1.45,
        label="gait + CRG target",
    )
    wbc_index = indices["wbc"]
    wbc_actual_offset = np.degrees(
        wrapped_difference(
            wbc_torso.column("cur_yaw"),
            wbc_torso.column("nom_yaw"),
        )
    )
    axes[2].plot(
        wbc_time[wbc_index],
        wbc_actual_offset[wbc_index],
        color=GREY,
        linewidth=1.0,
        alpha=0.85,
        label="measured torso compliance",
    )
    if show_primary_ylabels:
        axes[2].set_ylabel("yaw contribution [deg]")
    else:
        axes[2].tick_params(axis="y", labelleft=False)
    axes[2].set_ylim(*limits["decomposition"])
    if show_row_titles:
        axes[2].set_title(
            "3  Rotational load sharing: bounded CRG offset + "
            "persistent gait yaw"
        )
    if show_legends:
        axes[2].legend(
            loc="upper left",
            ncol=2,
            frameon=False,
        )

    gate = state.column("yaw_gate_active")
    axes[3].fill_between(
        state_time,
        limits["yaw_rate"][0],
        limits["yaw_rate"][1],
        where=gate > 0.5,
        color=PALE_GOLD,
        alpha=0.75,
        step="post",
        label="yaw gate open",
        zorder=0,
    )
    axes[3].plot(
        state_time[state_index],
        1000.0 * state.column("command_wz")[state_index],
        color=PURPLE,
        linewidth=1.65,
        label="command wz",
    )
    step_axis = axes[3].twinx()
    update_mask = (
        (state.column("plan_updated") > 0.5)
        & (
            np.abs(state.column("desired_yaw_step"))
            + np.abs(state.column("applied_yaw_step"))
            > 1.0e-14
        )
    )
    step_axis.scatter(
        state_time[update_mask],
        np.degrees(state.column("desired_yaw_step")[update_mask]),
        s=23,
        marker="x",
        linewidth=1.2,
        color=GREY,
        label="desired yaw/landing",
        zorder=4,
    )
    step_axis.scatter(
        state_time[update_mask],
        np.degrees(state.column("applied_yaw_step")[update_mask]),
        s=22,
        marker="o",
        linewidth=0.8,
        facecolor="white",
        edgecolor=GREEN,
        label="applied yaw/landing",
        zorder=4,
    )
    if show_primary_ylabels:
        axes[3].set_ylabel("wz [mrad/s]")
    else:
        axes[3].tick_params(axis="y", labelleft=False)
    if show_secondary_ylabels:
        step_axis.set_ylabel("step yaw [deg]", color=GREEN)
    else:
        step_axis.tick_params(
            axis="y", right=False, labelright=False
        )
        step_axis.spines["right"].set_visible(False)
    axes[3].set_ylim(*limits["yaw_rate"])
    step_axis.set_ylim(*limits["yaw_step"])
    if show_row_titles:
        axes[3].set_title(
            "4  Hysteretic gate, yaw-rate command, and DS-only replan"
        )
    handles, labels = axes[3].get_legend_handles_labels()
    handles2, labels2 = step_axis.get_legend_handles_labels()
    if show_legends:
        axes[3].legend(
            handles + handles2,
            labels + labels2,
            loc="upper right",
            ncol=2,
            frameon=False,
        )

    actual_heading_deg = np.degrees(analysis["_actual_heading"])
    axes[4].plot(
        progress_time[progress_index],
        actual_heading_deg[progress_index],
        color=INK,
        linewidth=1.55,
        label="actual foot-mean heading",
    )
    axes[4].plot(
        progress_time[progress_index],
        planned_heading_deg[progress_index],
        color=GREEN,
        linewidth=1.55,
        linestyle="--",
        label="planned foot-mean heading",
    )
    step_count_axis = axes[4].twinx()
    step_count_axis.step(
        state_time[state_index],
        state.column("completed_steps")[state_index],
        where="post",
        color=GREY,
        linewidth=1.1,
        label="completed steps",
    )
    if show_primary_ylabels:
        axes[4].set_ylabel("heading from initial [deg]")
    else:
        axes[4].tick_params(axis="y", labelleft=False)
    if show_secondary_ylabels:
        step_count_axis.set_ylabel("completed steps")
    else:
        step_count_axis.tick_params(
            axis="y", right=False, labelright=False
        )
        step_count_axis.spines["right"].set_visible(False)
    axes[4].set_ylim(*limits["heading"])
    step_count_axis.set_ylim(-0.3, 8.7)
    if show_row_titles:
        axes[4].set_title(
            "5  Executed rotation and eight confirmed landings"
        )
    handles, labels = axes[4].get_legend_handles_labels()
    handles2, labels2 = step_count_axis.get_legend_handles_labels()
    if show_legends:
        axes[4].legend(
            handles + handles2,
            labels + labels2,
            loc="upper left",
            frameon=False,
        )

    landings = analysis["landings"]
    add_landing_lines(axes, landings)
    for landing in landings:
        axes[4].annotate(
            f"S{int(landing['step'])}",
            xy=(float(landing["time_s"]), limits["heading"][1]),
            xytext=(0, -3),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.0,
            color=GREY,
        )
    for axis in axes:
        add_force_window(axis, start, end)
        axis.set_xlim(0.0, metadata_float(run.metadata, "expected_stop_sec"))
    axes[-1].set_xlabel("simulation time [s]")

    if output_path is None:
        return

    threshold_relation = (
        "below threshold: CRG absorbs yaw, gait locked"
        if float(analysis["max_abs_pair_yaw_moment_nm"]) < enter
        else "above threshold: gait yaw released, CRG share reduced"
    )
    fig.suptitle(
        f"{run.label}  |  rho=0.5  |  {threshold_relation}\n"
        f"mean moment={analysis['mean_pair_yaw_moment_nm']:.3f} N·m, "
        f"steps={analysis['completed_steps']}, "
        f"final actual/planned yaw="
        f"{analysis['actual_final_yaw_deg']:.3f}/"
        f"{analysis['planned_final_yaw_deg']:.3f}°",
        fontsize=13.0,
        fontweight="semibold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path.with_suffix(".png"),
        dpi=220,
        bbox_inches="tight",
    )
    fig.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_combined(
    low: YawRun,
    high: YawRun,
    low_analysis: Mapping[str, object],
    high_analysis: Mapping[str, object],
    limits: Mapping[str, Tuple[float, float]],
    output_path: Path,
) -> None:
    """Render the two controlled trials as matched side-by-side columns."""
    figure, axes = plt.subplots(
        5,
        2,
        figsize=(20.0, 13.8),
        sharex="col",
        sharey="row",
        constrained_layout=True,
    )
    figure.patch.set_facecolor("white")

    plot_run(
        low,
        low_analysis,
        limits,
        None,
        axes=axes[:, 0],
        show_legends=False,
        show_row_titles=True,
        show_primary_ylabels=True,
        show_secondary_ylabels=False,
    )
    plot_run(
        high,
        high_analysis,
        limits,
        None,
        axes=axes[:, 1],
        show_legends=True,
        show_row_titles=False,
        show_primary_ylabels=False,
        show_secondary_ylabels=True,
    )

    axes[0, 0].text(
        0.5,
        1.18,
        "Below threshold · CRG-only yaw accommodation",
        transform=axes[0, 0].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.2,
        fontweight="semibold",
        color=INK,
    )
    axes[0, 1].text(
        0.5,
        1.18,
        "Above threshold · gait yaw released",
        transform=axes[0, 1].transAxes,
        ha="center",
        va="bottom",
        fontsize=11.2,
        fontweight="semibold",
        color=INK,
    )
    enter = metadata_float(
        low.metadata, "gait_yaw_moment_enter_nm"
    )
    exit_value = metadata_float(
        low.metadata, "gait_yaw_moment_exit_nm"
    )
    figure.suptitle(
        "CRG yaw-threshold comparison at rho=0.5\n"
        "Matched common forward force = 5 N/hand; "
        f"moment enter/exit = {enter:.2f}/{exit_value:.2f} N·m; "
        "both trials completed 8 steps",
        fontsize=14.0,
        fontweight="semibold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path.with_suffix(".png"),
        dpi=220,
        bbox_inches="tight",
    )
    figure.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(figure)


def compare_metadata(low: YawRun, high: YawRun) -> List[str]:
    mismatches: List[str] = []
    for key in MATCHED_METADATA_KEYS:
        if key not in low.metadata or key not in high.metadata:
            mismatches.append(f"{key}: missing")
        elif low.metadata[key] != high.metadata[key]:
            mismatches.append(
                f"{key}: low={low.metadata[key]}, high={high.metadata[key]}"
            )
    return mismatches


def build_qa(
    low: YawRun,
    high: YawRun,
    low_analysis: Mapping[str, object],
    high_analysis: Mapping[str, object],
) -> Tuple[List[Tuple[str, bool, str]], Dict[str, object]]:
    enter = metadata_float(low.metadata, "gait_yaw_moment_enter_nm")
    total_limit_deg = np.degrees(
        metadata_float(low.metadata, "gait_yaw_total_limit_rad")
    )
    metadata_mismatches = compare_metadata(low, high)
    low_force = low_analysis["_common_force"]
    high_force = high_analysis["_common_force"]
    low_time = low_analysis["_force_time"]
    high_time = high_analysis["_force_time"]
    high_at_low = np.interp(low_time, high_time, high_force)
    common_trace_error = float(np.max(np.abs(low_force - high_at_low)))

    checks = [
        (
            "matched_configuration",
            not metadata_mismatches,
            "all CRG/gait/WBC/timing metadata match",
        ),
        (
            "rho_half",
            abs(float(low_analysis["rho"]) - 0.5) < 1.0e-12
            and abs(float(high_analysis["rho"]) - 0.5) < 1.0e-12,
            "rho is exactly 0.5 in both runs",
        ),
        (
            "matched_common_force",
            common_trace_error < 1.0e-12
            and abs(
                float(low_analysis["common_force_impulse_ns"])
                - float(high_analysis["common_force_impulse_ns"])
            )
            < 1.0e-9,
            f"max common-force trace error={common_trace_error:.3e} N",
        ),
        (
            "low_below_threshold",
            float(low_analysis["max_abs_pair_yaw_moment_nm"]) < enter,
            f"low peak={low_analysis['max_abs_pair_yaw_moment_nm']:.6f} "
            f"< enter={enter:.6f} N·m",
        ),
        (
            "low_yaw_locked",
            int(low_analysis["gate_activation_count"]) == 0
            and float(low_analysis["max_abs_command_wz_radps"]) < 1.0e-12
            and abs(float(low_analysis["planned_final_yaw_deg"])) < 1.0e-9,
            "low gate, wz, and planned yaw remain exactly zero",
        ),
        (
            "high_above_threshold",
            float(high_analysis["mean_pair_yaw_moment_nm"]) > enter,
            f"high mean={high_analysis['mean_pair_yaw_moment_nm']:.6f} "
            f"> enter={enter:.6f} N·m",
        ),
        (
            "high_hysteresis_single_transition",
            int(high_analysis["gate_activation_count"]) == 1
            and int(high_analysis["gate_deactivation_count"]) == 1,
            "high run has one activation and one unload deactivation",
        ),
        (
            "physical_moment_reconstruction",
            float(low_analysis["moment_reconstruction_max_error_nm"]) < 1.0e-9
            and float(high_analysis["moment_reconstruction_max_error_nm"]) < 1.0e-9,
            "logged gate moment independently reconstructs from force geometry",
        ),
        (
            "eight_step_contract",
            int(low_analysis["completed_steps"]) == 8
            and int(high_analysis["completed_steps"]) == 8
            and int(low_analysis["command_rejection_count"]) == 0
            and int(high_analysis["command_rejection_count"]) == 0,
            "both runs complete exactly eight steps with no command rejection",
        ),
        (
            "high_bounded_rotation",
            0.5 < float(high_analysis["planned_final_yaw_deg"])
            <= total_limit_deg + 1.0e-9
            and abs(float(high_analysis["final_yaw_tracking_error_deg"])) < 0.10,
            f"high planned={high_analysis['planned_final_yaw_deg']:.4f}°, "
            f"actual={high_analysis['actual_final_yaw_deg']:.4f}°",
        ),
        (
            "crg_qp_solved",
            float(low_analysis["crg_qp_solved_fraction"]) == 1.0
            and float(high_analysis["crg_qp_solved_fraction"]) == 1.0,
            "CRG allocation QP solved for every sample",
        ),
        (
            "wbc_quality",
            float(low_analysis["wbc_nonzero_status_fraction_active"]) < 0.05
            and float(high_analysis["wbc_nonzero_status_fraction_active"]) < 0.05
            and float(low_analysis["wbc_max_equality_residual"]) < 1.0e-9
            and float(high_analysis["wbc_max_equality_residual"]) < 1.0e-9,
            "WBC nonzero status <5% and equality residual <1e-9",
        ),
        (
            "stable_base_height",
            float(low_analysis["minimum_base_z_m"]) > 0.68
            and float(high_analysis["minimum_base_z_m"]) > 0.68,
            f"minimum base z low/high="
            f"{low_analysis['minimum_base_z_m']:.4f}/"
            f"{high_analysis['minimum_base_z_m']:.4f} m",
        ),
        (
            "crg_yaw_relief",
            float(high_analysis["crg_yaw_relief_percent"]) > 2.0,
            f"high-run absolute CRG yaw offset relief="
            f"{high_analysis['crg_yaw_relief_percent']:.2f}%",
        ),
        (
            "gait_takes_rotational_share",
            float(high_analysis["late_gait_share_percent"]) > 90.0,
            f"late high-run gait share="
            f"{high_analysis['late_gait_share_percent']:.2f}%",
        ),
    ]
    comparison = {
        "matched_metadata_mismatches": metadata_mismatches,
        "common_force_trace_max_error_n": common_trace_error,
        "common_force_impulse_difference_ns": abs(
            float(low_analysis["common_force_impulse_ns"])
            - float(high_analysis["common_force_impulse_ns"])
        ),
        "enter_threshold_nm": enter,
        "exit_threshold_nm": metadata_float(
            low.metadata, "gait_yaw_moment_exit_nm"
        ),
    }
    return checks, comparison


def public_analysis(analysis: Mapping[str, object]) -> Dict[str, object]:
    return {
        key: value
        for key, value in analysis.items()
        if not key.startswith("_")
    }


def write_outputs(
    output_dir: Path,
    low: YawRun,
    high: YawRun,
    low_analysis: Mapping[str, object],
    high_analysis: Mapping[str, object],
    checks: Sequence[Tuple[str, bool, str]],
    comparison: Mapping[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": (
            "rho=0.5 thresholded bimanual yaw-moment gait comparison"
        ),
        "low": public_analysis(low_analysis),
        "high": public_analysis(high_analysis),
        "comparison": dict(comparison),
        "qa_passed": all(passed for _, passed, _ in checks),
    }
    (output_dir / "crg_yaw_threshold_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with (
        output_dir / "crg_yaw_threshold_landings.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        fieldnames = (
            "run",
            "step",
            "time_s",
            "desired_step_yaw_deg",
            "applied_step_yaw_deg",
            "cumulative_yaw_deg",
            "planned_heading_deg",
            "actual_heading_deg",
        )
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for label, analysis in (
            ("low", low_analysis),
            ("high", high_analysis),
        ):
            for landing in analysis["landings"]:
                writer.writerow({"run": label, **landing})

    qa_lines = [
        "CRG yaw-threshold comparison QA",
        f"low_source={low.source}",
        f"high_source={high.source}",
        "",
    ]
    for name, passed, detail in checks:
        qa_lines.append(
            f"{'PASS' if passed else 'FAIL'} {name}: {detail}"
        )
    qa_lines.extend(
        (
            "",
            "Interpretation:",
            (
                "Below threshold, rho=0.5 CRG arm/torso compliance remains "
                "active while executable gait yaw is exactly locked."
            ),
            (
                "Above threshold, gait yaw becomes persistent; the absolute "
                "CRG torso-yaw offset eases modestly and its relative share "
                "of the combined rotational response falls sharply."
            ),
            (
                "The residual arm translation does not vanish because the "
                "unequal external hand forces remain applied; this figure "
                "does not claim otherwise."
            ),
        )
    )
    (output_dir / "crg_yaw_threshold_qa.txt").write_text(
        "\n".join(qa_lines) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--low",
        type=Path,
        default=Path("/tmp/crg_yaw_threshold_low"),
        help="Directory containing the below-threshold run logs.",
    )
    parser.add_argument(
        "--high",
        type=Path,
        default=Path("/tmp/crg_yaw_threshold_high"),
        help="Directory containing the above-threshold run logs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("plots/crg_yaw_threshold_comparison"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    low = load_run("Low moment · L/R Fx 4.5/5.5 N", args.low)
    high = load_run("High moment · L/R Fx 4.0/6.0 N", args.high)
    low_analysis = analyze_run(low)
    high_analysis = analyze_run(high)
    analyses = (low_analysis, high_analysis)
    limits = shared_limits((low, high), analyses)

    plot_run(
        low,
        low_analysis,
        limits,
        args.output_dir / "low_moment_crg_yaw_evidence",
    )
    plot_run(
        high,
        high_analysis,
        limits,
        args.output_dir / "high_moment_crg_yaw_evidence",
    )
    plot_combined(
        low,
        high,
        low_analysis,
        high_analysis,
        limits,
        args.output_dir
        / "crg_yaw_threshold_low_vs_high_comparison",
    )
    checks, comparison = build_qa(
        low,
        high,
        low_analysis,
        high_analysis,
    )
    write_outputs(
        args.output_dir,
        low,
        high,
        low_analysis,
        high_analysis,
        checks,
        comparison,
    )
    failed = [name for name, passed, _ in checks if not passed]
    if failed:
        print("QA failed: " + ", ".join(failed))
        return 1
    print(
        "Wrote two standalone CRG yaw-threshold evidence figures, one "
        "matched low-vs-high comparison figure, and QA to "
        f"{args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
