#!/usr/bin/env python3
"""Plot the evidence chain for the CRG interaction-guided gait module.

The figure links one experiment's measured wrist force to the filtered CRG
displacement, generated gait command, eight confirmed landings, and measured
forward foot progress. An optional baseline run adds a direct stride-size
comparison.

Inputs may be either:

* a directory containing the raw ``/tmp``-style filenames; or
* an archive prefix such as ``/tmp/crg_constant_5n_step_gain_115_dwell250``.

Example:

    python3 scripts/plot_crg_gait_evidence.py \
      --run /tmp/crg_constant_5n_step_gain_115_dwell250 \
      --baseline /tmp/crg_constant_5n_baseline_rerun \
      --output-dir plots/crg_gait_evidence
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARCHIVED_SUFFIXES = {
    "force": "applied_external_wrist_force.txt",
    "crg": "crg_gait_input.txt",
    "state": "interaction_gait_state.txt",
    "progress": "interaction_gait_progress.txt",
    "metadata": "compliance_test_metadata.txt",
    "solver": "wbc_solver_quality.txt",
}

RAW_FILENAMES = dict(ARCHIVED_SUFFIXES)

BLUE = "#0072B2"
ORANGE = "#D55E00"
GOLD = "#E69F00"
INK = "#202124"
GREY = "#7A7F87"
LIGHT_GREY = "#D9DCE1"
PALE_BLUE = "#DCEEF8"


@dataclass
class NamedLog:
    path: Path
    names: Tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        self.index = {name: column for column, name in enumerate(self.names)}

    def column(self, name: str) -> np.ndarray:
        if name not in self.index:
            raise KeyError(f"{self.path.name} has no column '{name}'")
        return self.values[:, self.index[name]]

    def require(self, names: Iterable[str]) -> None:
        missing = [name for name in names if name not in self.index]
        if missing:
            raise ValueError(
                f"{self.path.name} is missing columns: {', '.join(missing)}"
            )


@dataclass
class GaitRun:
    label: str
    source: Path
    logs: Dict[str, NamedLog]
    metadata: Dict[str, str]


def _resolve_path(source: Path, key: str) -> Path:
    if source.is_dir():
        return source / RAW_FILENAMES[key]
    return Path(f"{source}_{ARCHIVED_SUFFIXES[key]}")


def _load_named_log(path: Path) -> NamedLog:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty log: {path}")
    with path.open("r", encoding="utf-8") as stream:
        names = tuple(stream.readline().strip().split())
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Invalid named header in {path}")
    values = np.loadtxt(str(path), skiprows=1)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError(
            f"{path} contains {values.shape[1]} values per row, "
            f"but its header has {len(names)} columns"
        )
    if values.shape[0] == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"{path} has no finite data rows")
    return NamedLog(path=path, names=names, values=values)


def _load_metadata(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing metadata: {path}")
    metadata: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in raw_line:
            continue
        key, value = raw_line.split("=", 1)
        metadata[key.strip()] = value.strip()
    return metadata


def load_run(source_text: str, label: Optional[str] = None) -> GaitRun:
    source = Path(source_text).expanduser().resolve()
    logs = {
        key: _load_named_log(_resolve_path(source, key))
        for key in ("force", "crg", "state", "progress", "solver")
    }
    metadata = _load_metadata(_resolve_path(source, "metadata"))
    run = GaitRun(
        label=label or source.name,
        source=source,
        logs=logs,
        metadata=metadata,
    )
    validate_run(run)
    return run


def _metadata_float(
    metadata: Mapping[str, str],
    key: str,
    default: float = float("nan"),
) -> float:
    try:
        value = float(metadata.get(key, ""))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def _time_seconds(log: NamedLog) -> np.ndarray:
    if "time" in log.index:
        time = log.column("time")
    elif "time_msec" in log.index:
        time = 0.001 * log.column("time_msec")
    else:
        raise ValueError(f"{log.path.name} has no supported time column")
    return time


def validate_run(run: GaitRun) -> None:
    required = {
        "force": (
            "time", "l_fx", "r_fx", "target_l_fx", "target_r_fx",
            "envelope_scale",
        ),
        "crg": ("time", "valid", "l_dxf0", "r_dxf0"),
        "state": (
            "time_msec", "rejected", "plan_updated", "submitted", "replanned",
            "stopping", "completed_steps", "plan_size", "desired_step_length",
            "step_length", "common_x", "differential_x", "differential_y",
            "differential_z", "yaw_error", "command_vx", "command_vy",
            "command_wz",
        ),
        "progress": (
            "time_msec", "walking_state", "actual_foot_mid_forward_m",
            "plan_foot_mid_forward_m", "actual_left_y", "actual_right_y",
            "sim_base_z", "sim_com_z",
        ),
        "solver": (
            "time", "status", "equality_residual_inf",
            "inequality_violation_inf",
        ),
    }
    for key, names in required.items():
        run.logs[key].require(names)
        time = _time_seconds(run.logs[key])
        if time.size < 2 or np.any(np.diff(time) <= 0.0):
            raise ValueError(f"{run.logs[key].path.name} time is not increasing")


def _symmetric_deadband(values: np.ndarray, deadband: float) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - deadband, 0.0)


def _landing_mask(completed_steps: np.ndarray) -> np.ndarray:
    return np.r_[False, np.diff(completed_steps) > 0.5]


def compute_metrics(run: GaitRun) -> Dict[str, object]:
    force = run.logs["force"]
    crg = run.logs["crg"]
    state = run.logs["state"]
    progress = run.logs["progress"]
    solver = run.logs["solver"]

    force_time = _time_seconds(force)
    crg_time = _time_seconds(crg)
    state_time = _time_seconds(state)
    progress_time = _time_seconds(progress)

    left_force = force.column("l_fx")
    right_force = force.column("r_fx")
    common_force = 0.5 * (left_force + right_force)
    force_peak = float(np.max(common_force))
    force_nonzero = np.abs(common_force) > 1.0e-10

    force_start = _metadata_float(
        run.metadata, "external_force_start_sec", float(force_time[0])
    )
    force_duration = _metadata_float(
        run.metadata,
        "external_force_duration_sec",
        float(force_time[-1] - force_time[0]),
    )
    force_ramp = _metadata_float(
        run.metadata, "external_force_ramp_sec", 0.0
    )
    plateau_start = force_start + force_ramp
    plateau_end = force_start + force_duration - force_ramp
    plateau_mask = (
        (force_time >= plateau_start - 1.0e-12)
        & (force_time <= plateau_end + 1.0e-12)
    )

    left_crg_mm = 1000.0 * crg.column("l_dxf0")
    right_crg_mm = 1000.0 * crg.column("r_dxf0")
    common_crg_mm = 0.5 * (left_crg_mm + right_crg_mm)
    crg_force_window = (
        (crg_time >= force_time[force_nonzero][0] - 1.0e-12)
        & (crg_time <= force_time[force_nonzero][-1] + 1.0e-12)
    )

    common_x = state.column("common_x")
    command_vx = state.column("command_vx")
    deadband = _metadata_float(run.metadata, "gait_common_deadband_m")
    gain = _metadata_float(run.metadata, "gait_common_kp_per_sec")
    velocity_limit = _metadata_float(
        run.metadata, "gait_maximum_forward_velocity_mps"
    )
    expected_vx = np.clip(
        gain * _symmetric_deadband(common_x, deadband),
        -velocity_limit,
        velocity_limit,
    )
    mapping_error = command_vx - expected_vx

    completed = state.column("completed_steps")
    landings = _landing_mask(completed)
    landing_times = state_time[landings]
    landing_increments = np.diff(np.r_[0.0, completed[landings]])

    update_mask = (
        (state.column("plan_updated") > 0.5)
        & (state.column("stopping") < 0.5)
    )
    step_period = 0.001 * (
        _metadata_float(run.metadata, "gait_single_support_duration_msec")
        + _metadata_float(run.metadata, "gait_double_support_duration_msec")
    )
    step_limit = _metadata_float(
        run.metadata, "gait_maximum_step_length_m"
    )
    expected_desired_step = np.clip(command_vx * step_period, 0.0, step_limit)
    desired_mapping_error = (
        state.column("desired_step_length")[update_mask]
        - expected_desired_step[update_mask]
    )

    actual_forward_mm = (
        1000.0 * progress.column("actual_foot_mid_forward_m")
    )
    planned_forward_mm = (
        1000.0 * progress.column("plan_foot_mid_forward_m")
    )
    initial_mid_y = 0.5 * (
        progress.column("actual_left_y")[0]
        + progress.column("actual_right_y")[0]
    )
    lateral_mid_mm = 1000.0 * (
        0.5
        * (
            progress.column("actual_left_y")
            + progress.column("actual_right_y")
        )
        - initial_mid_y
    )
    landing_actual_mm = np.interp(
        landing_times, progress_time, actual_forward_mm
    )
    landing_plan_mm = np.interp(
        landing_times, progress_time, planned_forward_mm
    )
    landing_lateral_mm = np.interp(
        landing_times, progress_time, lateral_mid_mm
    )

    straight_lock_max = float(
        np.max(
            np.abs(
                state.values[
                    :,
                    [
                        state.index["command_vy"],
                        state.index["command_wz"],
                        state.index["differential_x"],
                        state.index["differential_y"],
                        state.index["differential_z"],
                        state.index["yaw_error"],
                    ],
                ]
            )
        )
    )
    solver_bad = solver.column("status") != 0.0
    solver_runs, solver_longest = _boolean_run_statistics(solver_bad)

    final_actual = float(actual_forward_mm[-1])
    final_plan = float(planned_forward_mm[-1])
    tracking = 100.0 * final_actual / final_plan
    metrics: Dict[str, object] = {
        "label": run.label,
        "source": str(run.source),
        "samples": {
            key: int(log.values.shape[0]) for key, log in run.logs.items()
        },
        "force_peak_each_hand_N": force_peak,
        "force_plateau_start_s": plateau_start,
        "force_plateau_end_s": plateau_end,
        "force_plateau_mean_each_hand_N": float(
            np.mean(common_force[plateau_mask])
        ),
        "force_left_right_max_difference_N": float(
            np.max(np.abs(left_force - right_force))
        ),
        "force_first_nonzero_s": float(force_time[force_nonzero][0]),
        "force_last_nonzero_s": float(force_time[force_nonzero][-1]),
        "crg_common_steady_mean_mm": float(
            np.mean(
                common_crg_mm[
                    (crg_time >= plateau_start + 1.0)
                    & (crg_time <= plateau_end - 1.0)
                ]
            )
        ),
        "crg_common_peak_mm": float(np.max(common_crg_mm)),
        "crg_valid_percent": float(100.0 * np.mean(crg.column("valid") > 0.5)),
        "crg_valid_force_window_percent": float(
            100.0 * np.mean(crg.column("valid")[crg_force_window] > 0.5)
        ),
        "gait_mapping_max_error_mps": float(np.max(np.abs(mapping_error))),
        "desired_step_mapping_max_error_m": float(
            np.max(np.abs(desired_mapping_error))
        ),
        "plan_submission_time_s": float(
            state_time[state.column("submitted") > 0.5][0]
        ),
        "landing_times_s": [float(value) for value in landing_times],
        "landing_actual_forward_mm": [
            float(value) for value in landing_actual_mm
        ],
        "landing_planned_forward_mm": [
            float(value) for value in landing_plan_mm
        ],
        "landing_lateral_mid_mm": [
            float(value) for value in landing_lateral_mm
        ],
        "completed_steps": int(round(float(completed[-1]))),
        "plan_updates": int(np.count_nonzero(state.column("plan_updated") > 0.5)),
        "rejected_samples": int(np.count_nonzero(state.column("rejected") > 0.5)),
        "final_walking_state": int(
            round(float(progress.column("walking_state")[-1]))
        ),
        "final_plan_size": int(round(float(state.column("plan_size")[-1]))),
        "final_actual_forward_mm": final_actual,
        "final_planned_forward_mm": final_plan,
        "forward_tracking_percent": tracking,
        "final_lateral_mid_mm": float(lateral_mid_mm[-1]),
        "maximum_abs_lateral_mid_mm": float(np.max(np.abs(lateral_mid_mm))),
        "minimum_base_z_m": float(np.min(progress.column("sim_base_z"))),
        "minimum_com_z_m": float(np.min(progress.column("sim_com_z"))),
        "straight_lock_max_abs": straight_lock_max,
        "wbc_solver_nonzero_samples": int(np.count_nonzero(solver_bad)),
        "wbc_solver_nonzero_percent": float(100.0 * np.mean(solver_bad)),
        "wbc_solver_nonzero_runs": solver_runs,
        "wbc_solver_longest_nonzero_run_samples": solver_longest,
        "wbc_solver_longest_nonzero_run_ms": 2.0 * solver_longest,
        "maximum_next_planned_step_mm": float(
            1000.0 * np.max(state.column("step_length"))
        ),
    }

    if landing_times.size != 8 or not np.allclose(landing_increments, 1.0):
        raise ValueError(
            f"{run.label}: expected exactly eight +1 landing events, got "
            f"{landing_times.size}"
        )
    if metrics["rejected_samples"] != 0:
        raise ValueError(f"{run.label}: gait input/command was rejected")
    if metrics["completed_steps"] != 8:
        raise ValueError(f"{run.label}: run did not complete eight steps")
    if metrics["final_walking_state"] != 2 or metrics["final_plan_size"] != 1:
        raise ValueError(f"{run.label}: run did not finish in singleton Standing")
    if straight_lock_max > 1.0e-12:
        raise ValueError(f"{run.label}: lateral/yaw execution lock was violated")
    if metrics["force_left_right_max_difference_N"] > 1.0e-9:
        raise ValueError(f"{run.label}: left/right applied forces differ")
    if metrics["crg_valid_force_window_percent"] < 100.0:
        raise ValueError(f"{run.label}: CRG input was invalid during force")
    if metrics["gait_mapping_max_error_mps"] > 1.0e-12:
        raise ValueError(f"{run.label}: CRG-to-vx mapping is inconsistent")
    if metrics["desired_step_mapping_max_error_m"] > 1.0e-12:
        raise ValueError(f"{run.label}: vx-to-step mapping is inconsistent")
    if not np.all(np.diff(landing_actual_mm) > 0.0):
        raise ValueError(f"{run.label}: landing progress is not strictly forward")
    if final_actual <= 40.0 or tracking < 90.0:
        raise ValueError(f"{run.label}: insufficient executed forward progress")
    return metrics


def _boolean_run_statistics(mask: np.ndarray) -> Tuple[int, int]:
    run_count = 0
    longest = 0
    current = 0
    for value in mask:
        if value:
            if current == 0:
                run_count += 1
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return run_count, longest


def _downsample(
    time: np.ndarray,
    values: np.ndarray,
    maximum_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if maximum_points <= 0 or time.size <= maximum_points:
        return time, values
    indices = np.linspace(0, time.size - 1, maximum_points, dtype=int)
    return time[indices], values[indices]


def _force_window(run: GaitRun) -> Tuple[float, float, float, float]:
    start = _metadata_float(run.metadata, "external_force_start_sec")
    duration = _metadata_float(run.metadata, "external_force_duration_sec")
    ramp = _metadata_float(run.metadata, "external_force_ramp_sec")
    return start, start + ramp, start + duration - ramp, start + duration


def _shade_force_window(axes: Sequence[plt.Axes], run: GaitRun) -> None:
    start, plateau_start, plateau_end, end = _force_window(run)
    for axis in axes:
        axis.axvspan(start, end, color=GOLD, alpha=0.055, linewidth=0)
        axis.axvspan(
            plateau_start, plateau_end, color=GOLD, alpha=0.045, linewidth=0
        )


def _write_landing_csv(
    output_path: Path,
    metrics: Mapping[str, object],
) -> None:
    times = metrics["landing_times_s"]
    actual = metrics["landing_actual_forward_mm"]
    planned = metrics["landing_planned_forward_mm"]
    lateral = metrics["landing_lateral_mid_mm"]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "landing_index",
                "time_s",
                "actual_forward_mm",
                "planned_forward_mm",
                "actual_lateral_mid_mm",
            )
        )
        for index, values in enumerate(
            zip(times, actual, planned, lateral), start=1
        ):
            writer.writerow((index, *values))


def plot_evidence(
    run: GaitRun,
    metrics: Mapping[str, object],
    baseline: Optional[GaitRun],
    baseline_metrics: Optional[Mapping[str, object]],
    output_dir: Path,
    formats: Sequence[str],
    maximum_points: int,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(
        5, 1, figsize=(15.0, 16.5), sharex=True,
        gridspec_kw={"height_ratios": (1.0, 1.15, 1.1, 0.9, 1.25)},
    )
    _shade_force_window(axes, run)

    force = run.logs["force"]
    force_time = _time_seconds(force)
    for name, color, linestyle, label in (
        ("l_fx", BLUE, "-", "Left wrist Fx"),
        ("r_fx", ORANGE, "--", "Right wrist Fx"),
    ):
        time, values = _downsample(
            force_time, force.column(name), maximum_points
        )
        axes[0].plot(
            time, values, color=color, linestyle=linestyle,
            linewidth=1.7, label=label,
        )
    start, plateau_start, plateau_end, end = _force_window(run)
    axes[0].axvline(start, color=GREY, linestyle=":", linewidth=1.0)
    axes[0].axvline(end, color=GREY, linestyle=":", linewidth=1.0)
    axes[0].annotate(
        "load starts",
        xy=(start, 0.0),
        xytext=(start + 0.4, 0.7),
        arrowprops={"arrowstyle": "-", "color": GREY},
        color=GREY,
    )
    axes[0].annotate(
        "5 N plateau",
        xy=(0.5 * (plateau_start + plateau_end), 5.0),
        xytext=(0.5 * (plateau_start + plateau_end), 3.9),
        ha="center",
        arrowprops={"arrowstyle": "-", "color": GREY},
        color=INK,
    )
    axes[0].set_ylabel("Fx [N]")
    axes[0].set_title("Applied forward wrist force")
    axes[0].legend(loc="lower right", ncol=2)

    crg = run.logs["crg"]
    crg_time = _time_seconds(crg)
    left_crg_mm = 1000.0 * crg.column("l_dxf0")
    right_crg_mm = 1000.0 * crg.column("r_dxf0")
    common_crg_mm = 0.5 * (left_crg_mm + right_crg_mm)
    for values, color, linestyle, label, width in (
        (left_crg_mm, BLUE, "-", "Left filtered CRG dx", 1.1),
        (right_crg_mm, ORANGE, "--", "Right filtered CRG dx", 1.1),
        (common_crg_mm, INK, "-", "Common CRG dx", 2.1),
    ):
        time, sampled = _downsample(crg_time, values, maximum_points)
        axes[1].plot(
            time, sampled, color=color, linestyle=linestyle,
            linewidth=width, label=label,
        )
    state = run.logs["state"]
    state_time = _time_seconds(state)
    state_common_time, state_common = _downsample(
        state_time, 1000.0 * state.column("common_x"), maximum_points
    )
    axes[1].plot(
        state_common_time,
        state_common,
        color=GOLD,
        linestyle=(0, (4, 2)),
        linewidth=1.4,
        label="Gait-consumed common dx",
    )
    deadband_mm = 1000.0 * _metadata_float(
        run.metadata, "gait_common_deadband_m"
    )
    stiffness = _metadata_float(
        run.metadata, "crg_arm_ka_translation_n_per_m"
    )
    theoretical_mm = (
        1000.0 * float(metrics["force_peak_each_hand_N"]) / stiffness
    )
    axes[1].axhline(
        deadband_mm, color=GREY, linestyle=":", linewidth=1.1,
        label=f"Deadband ({deadband_mm:.1f} mm)",
    )
    axes[1].axhline(
        theoretical_mm, color=GREY, linestyle="-.", linewidth=1.1,
        label=f"5 N / {stiffness:.0f} N/m ({theoretical_mm:.2f} mm)",
    )
    axes[1].set_ylabel("Forward dx [mm]")
    axes[1].set_title("Filtered CRG displacement and gait-module input")
    axes[1].legend(loc="lower right", ncol=2)

    command_time, command_mm_s = _downsample(
        state_time, 1000.0 * state.column("command_vx"), maximum_points
    )
    axes[2].plot(
        command_time,
        command_mm_s,
        color=BLUE,
        linewidth=1.8,
        label="Generated vx",
    )
    axes[2].set_ylabel("Forward command [mm/s]", color=BLUE)
    axes[2].tick_params(axis="y", colors=BLUE)
    axes[2].set_title("Generated straight command and replanned next stride")
    stride_axis = axes[2].twinx()
    update_mask = (
        (state.column("plan_updated") > 0.5)
        & (state.column("stopping") < 0.5)
    )
    stride_axis.scatter(
        state_time[update_mask],
        1000.0 * state.column("step_length")[update_mask],
        s=42,
        facecolors="white",
        edgecolors=ORANGE,
        linewidths=1.6,
        marker="o",
        label="Next planned stride",
        zorder=5,
    )
    stride_axis.set_ylabel("Next stride [mm]", color=ORANGE)
    stride_axis.tick_params(axis="y", colors=ORANGE)
    handles_left, labels_left = axes[2].get_legend_handles_labels()
    handles_right, labels_right = stride_axis.get_legend_handles_labels()
    axes[2].legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="lower right",
        ncol=2,
    )

    completed = state.column("completed_steps")
    axes[3].step(
        state_time,
        completed,
        where="post",
        color=BLUE,
        linewidth=2.0,
        label="Confirmed completed steps",
    )
    landing_mask = _landing_mask(completed)
    landing_times = state_time[landing_mask]
    landing_counts = completed[landing_mask]
    axes[3].scatter(
        landing_times,
        landing_counts,
        s=34,
        color=ORANGE,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
    )
    for index, (time, count) in enumerate(
        zip(landing_times, landing_counts), start=1
    ):
        axes[3].annotate(
            f"L{index}",
            (time, count),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=8,
        )
    submission_times = state_time[state.column("submitted") > 0.5]
    if submission_times.size:
        axes[3].axvline(
            submission_times[0], color=GREY, linestyle=":", linewidth=1.1,
            label="Plan submitted",
        )
    axes[3].set_ylim(-0.35, 8.8)
    axes[3].set_yticks(range(0, 9))
    axes[3].set_ylabel("Completed steps")
    axes[3].set_title("Eight landings confirmed from completed-step events")
    axes[3].legend(loc="lower right", ncol=2)

    progress = run.logs["progress"]
    progress_time = _time_seconds(progress)
    actual_mm = 1000.0 * progress.column("actual_foot_mid_forward_m")
    plan_mm = 1000.0 * progress.column("plan_foot_mid_forward_m")
    for values, color, linestyle, width, label in (
        (actual_mm, BLUE, "-", 2.0, f"{run.label}: actual"),
        (plan_mm, INK, "--", 1.5, f"{run.label}: planned"),
    ):
        time, sampled = _downsample(progress_time, values, maximum_points)
        axes[4].plot(
            time, sampled, color=color, linestyle=linestyle,
            linewidth=width, label=label,
        )
    axes[4].scatter(
        landing_times,
        np.interp(landing_times, progress_time, actual_mm),
        s=30,
        facecolors=ORANGE,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label="Landing progress",
    )
    if baseline is not None and baseline_metrics is not None:
        baseline_progress = baseline.logs["progress"]
        baseline_time = _time_seconds(baseline_progress)
        baseline_actual = (
            1000.0
            * baseline_progress.column("actual_foot_mid_forward_m")
        )
        time, sampled = _downsample(
            baseline_time, baseline_actual, maximum_points
        )
        axes[4].plot(
            time,
            sampled,
            color=GREY,
            linestyle=":",
            linewidth=1.8,
            label=f"{baseline.label}: actual",
        )
    axes[4].set_ylabel("Foot-mid forward [mm]")
    axes[4].set_xlabel("Simulation time [s]")
    axes[4].set_title("Executed forward progress and planned foot midpoint")
    axes[4].legend(loc="upper left", ncol=2)

    comparison_text = (
        f"8 steps completed\n"
        f"Actual: {metrics['final_actual_forward_mm']:.2f} mm\n"
        f"Plan: {metrics['final_planned_forward_mm']:.2f} mm\n"
        f"Tracking: {metrics['forward_tracking_percent']:.2f}%\n"
        f"Max |lateral|: {metrics['maximum_abs_lateral_mid_mm']:.2f} mm\n"
        f"WBC nonzero status: "
        f"{metrics['wbc_solver_nonzero_percent']:.3f}%"
    )
    if baseline_metrics is not None:
        gain_percent = (
            100.0
            * (
                float(metrics["final_actual_forward_mm"])
                / float(baseline_metrics["final_actual_forward_mm"])
                - 1.0
            )
        )
        comparison_text += (
            f"\nBaseline WBC nonzero: "
            f"{baseline_metrics['wbc_solver_nonzero_percent']:.3f}%"
            f"\nActual gain vs baseline: +{gain_percent:.1f}%"
        )
    axes[4].text(
        0.985,
        0.06,
        comparison_text,
        transform=axes[4].transAxes,
        ha="right",
        va="bottom",
        color=INK,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": LIGHT_GREY,
            "alpha": 0.95,
        },
    )

    for axis in axes:
        axis.grid(axis="y", color=LIGHT_GREY, linewidth=0.7, alpha=0.8)
        axis.spines["top"].set_visible(False)
        axis.set_xlim(
            min(0.0, float(progress_time[0])),
            float(progress_time[-1]),
        )

    title = "CRG interaction-guided gait evidence"
    subtitle = (
        f"{metrics['force_peak_each_hand_N']:.1f} N/hand → "
        f"{metrics['crg_common_steady_mean_mm']:.2f} mm CRG → "
        f"{metrics['maximum_next_planned_step_mm']:.2f} mm next stride → "
        f"8 landings → {metrics['final_actual_forward_mm']:.2f} mm actual advance"
    )
    figure.suptitle(title, x=0.075, y=0.988, ha="left", fontsize=16, color=INK)
    figure.text(0.075, 0.965, subtitle, ha="left", fontsize=10.5, color=GREY)
    figure.text(
        0.075,
        0.012,
        "Gold shading: external-force window (darker center: constant plateau). "
        "Source: MuJoCo structured experiment logs.",
        ha="left",
        fontsize=8.5,
        color=GREY,
    )
    figure.tight_layout(rect=(0.035, 0.028, 0.985, 0.95))

    output_dir.mkdir(parents=True, exist_ok=True)
    for output_format in formats:
        figure.savefig(
            output_dir / f"crg_gait_module_evidence.{output_format}",
            dpi=220 if output_format == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def _parse_formats(value: str) -> Tuple[str, ...]:
    formats = tuple(
        item.strip().lower().lstrip(".")
        for item in value.split(",")
        if item.strip()
    )
    supported = {"png", "pdf", "svg"}
    if not formats or any(item not in supported for item in formats):
        raise argparse.ArgumentTypeError(
            "formats must be a comma-separated subset of png,pdf,svg"
        )
    return tuple(dict.fromkeys(formats))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot and validate the CRG gait-module evidence chain."
    )
    parser.add_argument(
        "--run",
        default="/tmp",
        help="Raw log directory or archived run prefix (default: /tmp).",
    )
    parser.add_argument(
        "--baseline",
        help="Optional raw directory or archived prefix for comparison.",
    )
    parser.add_argument("--label", default="Enlarged stride")
    parser.add_argument("--baseline-label", default="Original stride")
    parser.add_argument(
        "--output-dir",
        default="plots/crg_gait_evidence",
        help="Directory for image and evidence-table outputs.",
    )
    parser.add_argument(
        "--formats",
        type=_parse_formats,
        default=("png", "pdf"),
        help="Comma-separated image formats (default: png,pdf).",
    )
    parser.add_argument(
        "--maximum-points",
        type=int,
        default=5000,
        help="Maximum plotted points per continuous line; QA uses all rows.",
    )
    args = parser.parse_args()

    run = load_run(args.run, args.label)
    metrics = compute_metrics(run)
    baseline = (
        load_run(args.baseline, args.baseline_label)
        if args.baseline
        else None
    )
    baseline_metrics = compute_metrics(baseline) if baseline else None
    if baseline_metrics is not None:
        actual_gain_percent = (
            100.0
            * (
                float(metrics["final_actual_forward_mm"])
                / float(baseline_metrics["final_actual_forward_mm"])
                - 1.0
            )
        )
        planned_gain_percent = (
            100.0
            * (
                float(metrics["final_planned_forward_mm"])
                / float(baseline_metrics["final_planned_forward_mm"])
                - 1.0
            )
        )
        metrics["comparison"] = {
            "baseline_label": baseline.label,
            "baseline_final_actual_forward_mm": baseline_metrics[
                "final_actual_forward_mm"
            ],
            "baseline_final_planned_forward_mm": baseline_metrics[
                "final_planned_forward_mm"
            ],
            "actual_forward_gain_percent": actual_gain_percent,
            "planned_forward_gain_percent": planned_gain_percent,
            "baseline_wbc_solver_nonzero_percent": baseline_metrics[
                "wbc_solver_nonzero_percent"
            ],
        }
        if actual_gain_percent < 10.0:
            raise ValueError(
                "Enlarged run does not improve actual forward progress by 10%"
            )

    output_dir = Path(args.output_dir).expanduser().resolve()
    plot_evidence(
        run,
        metrics,
        baseline,
        baseline_metrics,
        output_dir,
        args.formats,
        args.maximum_points,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "crg_gait_evidence_summary.json"
    summary_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_landing_csv(
        output_dir / "crg_gait_landing_evidence.csv",
        metrics,
    )

    print(f"Wrote evidence figure(s) to {output_dir}")
    print(
        "Validated: "
        f"{metrics['completed_steps']} steps, "
        f"{metrics['final_actual_forward_mm']:.3f} mm actual, "
        f"{metrics['forward_tracking_percent']:.3f}% tracking."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
