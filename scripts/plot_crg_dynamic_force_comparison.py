#!/usr/bin/env python3
"""Compare constant and dynamic collaborative-force CRG gait experiments.

The two runs are written to separate figures with identical axes and are
required to use the same CRG, gait, WBC, timing, and simulation parameters.
The intended controlled comparison changes only the forward-force profile:

* constant: 5 N per hand;
* dynamic: symmetric C2-continuous 4.5--5.5 N lead/correction phases.

Example:

    python3 scripts/plot_crg_dynamic_force_comparison.py \
      --constant /tmp/crg_constant_5n_step_gain_115_dwell250 \
      --dynamic /tmp/crg_dynamic_range1 \
      --output-dir plots/crg_dynamic_force_comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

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
    GaitRun,
    _boolean_run_statistics,
    _downsample,
    _landing_mask,
    _metadata_float,
    _symmetric_deadband,
    _time_seconds,
    load_run,
)


PALE_GOLD = "#F7EED6"
PALE_BLUE = "#DCEEF8"
PHASE_LABELS = {
    0: "nominal",
    1: "lead ↑",
    2: "high",
    3: "correction ↓",
    4: "low",
    5: "recover",
    6: "nominal",
}

MATCHED_METADATA_KEYS = (
    "crg_rho",
    "crg_admittance_scale",
    "crg_arm_ma_translation_kg",
    "crg_arm_da_translation_n_s_per_m",
    "crg_arm_ka_translation_n_per_m",
    "crg_admittance_translation_limit_enabled",
    "crg_admittance_translation_limit_m",
    "torso_compliance_wbc_test",
    "wbc_use_interaction_wrench",
    "gait_from_crg",
    "gait_common_deadband_m",
    "gait_common_kp_per_sec",
    "gait_activation_dwell_msec",
    "gait_maximum_continuous_translation_steps",
    "gait_maximum_step_length_change_m",
    "gait_maximum_step_length_m",
    "gait_maximum_forward_velocity_mps",
    "gait_starting_duration_msec",
    "gait_single_support_duration_msec",
    "gait_double_support_duration_msec",
    "gait_stopping_duration_msec",
    "external_force_start_sec",
    "external_force_duration_sec",
    "external_force_ramp_sec",
    "expected_stop_sec",
)


def _json_numbers(values: np.ndarray) -> List[float]:
    return [float(value) for value in values]


def _force_window(run: GaitRun) -> Tuple[float, float, float, float]:
    start = _metadata_float(run.metadata, "external_force_start_sec")
    duration = _metadata_float(run.metadata, "external_force_duration_sec")
    ramp = _metadata_float(run.metadata, "external_force_ramp_sec")
    return start, start + ramp, start + duration - ramp, start + duration


def _phase_boundaries(force_time: np.ndarray, phase: np.ndarray) -> List[Dict[str, object]]:
    valid = phase >= 0
    changes = valid & np.r_[True, np.diff(phase) != 0]
    boundaries: List[Dict[str, object]] = []
    for time_value, phase_value in zip(force_time[changes], phase[changes]):
        index = int(round(float(phase_value)))
        boundaries.append(
            {
                "time_s": float(time_value),
                "phase_index": index,
                "label": PHASE_LABELS.get(index, f"phase {index}"),
            }
        )
    return boundaries


def _window_mask(
    time: np.ndarray,
    start: float,
    end: float,
) -> np.ndarray:
    return (time >= start - 1.0e-12) & (time <= end + 1.0e-12)


def analyze_run(run: GaitRun) -> Dict[str, object]:
    force = run.logs["force"]
    crg = run.logs["crg"]
    state = run.logs["state"]
    progress = run.logs["progress"]
    solver = run.logs["solver"]

    progress.require(
        (
            "sim_base_forward_m",
            "sim_com_forward_m",
            "sim_base_x",
            "sim_base_y",
            "sim_com_x",
            "sim_com_y",
        )
    )

    force_time = _time_seconds(force)
    crg_time = _time_seconds(crg)
    state_time = _time_seconds(state)
    progress_time = _time_seconds(progress)
    solver_time = _time_seconds(solver)

    left_force = force.column("l_fx")
    right_force = force.column("r_fx")
    common_force = 0.5 * (left_force + right_force)
    common_target = 0.5 * (
        force.column("target_l_fx") + force.column("target_r_fx")
    )
    envelope = force.column("envelope_scale")
    phase = force.column("segment_index")

    force_start, core_start, core_end, force_end = _force_window(run)
    active_force = _window_mask(force_time, force_start, force_end - 0.002)
    core_force = _window_mask(force_time, core_start, core_end)
    force_impulse = float(np.trapz(common_force, force_time))

    left_crg_mm = 1000.0 * crg.column("l_dxf0")
    right_crg_mm = 1000.0 * crg.column("r_dxf0")
    common_crg_mm = 0.5 * (left_crg_mm + right_crg_mm)
    crg_core = _window_mask(crg_time, core_start, core_end)
    interpolated_force_at_crg = np.interp(
        crg_time, force_time, common_force
    )
    stiffness = _metadata_float(
        run.metadata, "crg_arm_ka_translation_n_per_m"
    )
    theoretical_crg_mm = 1000.0 * interpolated_force_at_crg / stiffness
    if np.std(interpolated_force_at_crg[crg_core]) > 1.0e-9:
        force_crg_correlation: object = float(
            np.corrcoef(
                interpolated_force_at_crg[crg_core],
                common_crg_mm[crg_core],
            )[0, 1]
        )
    else:
        force_crg_correlation = None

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

    update_mask = (
        (state.column("plan_updated") > 0.5)
        & (state.column("stopping") < 0.5)
    )
    replan_mask = state.column("replanned") > 0.5
    step_period = 0.001 * (
        _metadata_float(
            run.metadata, "gait_single_support_duration_msec"
        )
        + _metadata_float(
            run.metadata, "gait_double_support_duration_msec"
        )
    )
    step_limit = _metadata_float(
        run.metadata, "gait_maximum_step_length_m"
    )
    expected_step = np.clip(
        command_vx * step_period, 0.0, step_limit
    )
    desired_step_error = (
        state.column("desired_step_length")[update_mask]
        - expected_step[update_mask]
    )

    completed = state.column("completed_steps")
    landing_mask = _landing_mask(completed)
    landing_times = state_time[landing_mask]
    landing_counts = completed[landing_mask]

    actual_forward_mm = (
        1000.0 * progress.column("actual_foot_mid_forward_m")
    )
    planned_forward_mm = (
        1000.0 * progress.column("plan_foot_mid_forward_m")
    )
    base_forward_mm = (
        1000.0 * progress.column("sim_base_forward_m")
    )
    com_forward_mm = (
        1000.0 * progress.column("sim_com_forward_m")
    )
    initial_lateral_mid = 0.5 * (
        progress.column("actual_left_y")[0]
        + progress.column("actual_right_y")[0]
    )
    lateral_mid_mm = 1000.0 * (
        0.5
        * (
            progress.column("actual_left_y")
            + progress.column("actual_right_y")
        )
        - initial_lateral_mid
    )

    landing_actual_mm = np.interp(
        landing_times, progress_time, actual_forward_mm
    )
    landing_planned_mm = np.interp(
        landing_times, progress_time, planned_forward_mm
    )
    landing_base_mm = np.interp(
        landing_times, progress_time, base_forward_mm
    )
    landing_com_mm = np.interp(
        landing_times, progress_time, com_forward_mm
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
    final_planned = float(planned_forward_mm[-1])
    tracking_percent = 100.0 * final_actual / final_planned
    nonzero_force = np.abs(common_force) > 1.0e-10
    active_crg = _window_mask(
        crg_time,
        float(force_time[nonzero_force][0]),
        float(force_time[nonzero_force][-1]),
    )
    next_stride_mm = 1000.0 * state.column("step_length")[update_mask]
    replanned_stride_mm = (
        1000.0 * state.column("step_length")[replan_mask]
    )
    replan_force = np.interp(
        state_time[replan_mask], force_time, common_force
    )
    if (
        replan_force.size >= 3
        and np.std(replan_force) > 1.0e-9
        and np.std(replanned_stride_mm) > 1.0e-9
    ):
        replan_force_stride_correlation: object = float(
            np.corrcoef(replan_force, replanned_stride_mm)[0, 1]
        )
    else:
        replan_force_stride_correlation = None

    metrics: Dict[str, object] = {
        "label": run.label,
        "source": str(run.source),
        "profile_mode": run.metadata.get(
            "external_fx_profile_mode", "unknown"
        ),
        "sample_counts": {
            key: int(log.values.shape[0])
            for key, log in run.logs.items()
        },
        "force_window_s": [force_start, force_end],
        "force_core_window_s": [core_start, core_end],
        "force_mean_core_each_hand_n": float(
            np.mean(common_force[core_force])
        ),
        "force_std_core_each_hand_n": float(
            np.std(common_force[core_force])
        ),
        "force_min_core_each_hand_n": float(
            np.min(common_force[core_force])
        ),
        "force_max_core_each_hand_n": float(
            np.max(common_force[core_force])
        ),
        "force_target_min_core_each_hand_n": float(
            np.min(common_target[core_force])
        ),
        "force_target_max_core_each_hand_n": float(
            np.max(common_target[core_force])
        ),
        "force_impulse_each_hand_n_s": force_impulse,
        "force_left_right_max_difference_n": float(
            np.max(np.abs(left_force - right_force))
        ),
        "force_target_left_right_max_difference_n": float(
            np.max(
                np.abs(
                    force.column("target_l_fx")
                    - force.column("target_r_fx")
                )
            )
        ),
        "force_application_max_error_n": float(
            np.max(
                np.abs(
                    common_force -
                    common_target * envelope
                )
            )
        ),
        "force_phase_boundaries": _phase_boundaries(
            force_time, phase
        ),
        "crg_mean_core_mm": float(
            np.mean(common_crg_mm[crg_core])
        ),
        "crg_std_core_mm": float(
            np.std(common_crg_mm[crg_core])
        ),
        "crg_min_core_mm": float(
            np.min(common_crg_mm[crg_core])
        ),
        "crg_max_core_mm": float(
            np.max(common_crg_mm[crg_core])
        ),
        "crg_theoretical_tracking_rmse_mm": float(
            np.sqrt(
                np.mean(
                    (
                        common_crg_mm[crg_core]
                        - theoretical_crg_mm[crg_core]
                    )
                    ** 2
                )
            )
        ),
        "force_crg_zero_lag_correlation": force_crg_correlation,
        "crg_valid_force_window_percent": float(
            100.0 *
            np.mean(crg.column("valid")[active_crg] > 0.5)
        ),
        "gait_mapping_max_error_mps": float(
            np.max(np.abs(mapping_error))
        ),
        "desired_step_mapping_max_error_m": float(
            np.max(np.abs(desired_step_error))
        ),
        "command_vx_min_core_mm_per_s": float(
            1000.0 *
            np.min(
                command_vx[
                    _window_mask(state_time, core_start, core_end)
                ]
            )
        ),
        "command_vx_max_core_mm_per_s": float(
            1000.0 *
            np.max(
                command_vx[
                    _window_mask(state_time, core_start, core_end)
                ]
            )
        ),
        "plan_submissions": int(
            np.count_nonzero(state.column("submitted") > 0.5)
        ),
        "plan_replans": int(np.count_nonzero(replan_mask)),
        "next_planned_stride_mm": _json_numbers(next_stride_mm),
        "replanned_stride_mm": _json_numbers(replanned_stride_mm),
        "replan_times_s": _json_numbers(state_time[replan_mask]),
        "replan_force_each_hand_n": _json_numbers(replan_force),
        "replan_force_stride_correlation":
            replan_force_stride_correlation,
        "landing_times_s": _json_numbers(landing_times),
        "landing_counts": _json_numbers(landing_counts),
        "landing_actual_forward_mm": _json_numbers(
            landing_actual_mm
        ),
        "landing_planned_forward_mm": _json_numbers(
            landing_planned_mm
        ),
        "landing_base_forward_mm": _json_numbers(
            landing_base_mm
        ),
        "landing_com_forward_mm": _json_numbers(
            landing_com_mm
        ),
        "landing_lateral_mid_mm": _json_numbers(
            landing_lateral_mm
        ),
        "completed_steps": int(round(float(completed[-1]))),
        "rejected_samples": int(
            np.count_nonzero(state.column("rejected") > 0.5)
        ),
        "final_walking_state": int(
            round(float(progress.column("walking_state")[-1]))
        ),
        "final_plan_size": int(
            round(float(state.column("plan_size")[-1]))
        ),
        "final_actual_forward_mm": final_actual,
        "final_planned_forward_mm": final_planned,
        "final_forward_error_mm": final_planned - final_actual,
        "forward_tracking_percent": tracking_percent,
        "final_base_forward_mm": float(base_forward_mm[-1]),
        "final_com_forward_mm": float(com_forward_mm[-1]),
        "final_lateral_mid_mm": float(lateral_mid_mm[-1]),
        "maximum_abs_lateral_mid_mm": float(
            np.max(np.abs(lateral_mid_mm))
        ),
        "minimum_base_z_m": float(
            np.min(progress.column("sim_base_z"))
        ),
        "minimum_com_z_m": float(
            np.min(progress.column("sim_com_z"))
        ),
        "straight_lock_max_abs": straight_lock_max,
        "wbc_solver_nonzero_samples": int(
            np.count_nonzero(solver_bad)
        ),
        "wbc_solver_nonzero_percent": float(
            100.0 * np.mean(solver_bad)
        ),
        "wbc_solver_nonzero_runs": solver_runs,
        "wbc_solver_longest_nonzero_run_samples": solver_longest,
        "wbc_solver_longest_nonzero_run_ms": 2.0 * solver_longest,
        "wbc_equality_residual_max": float(
            np.max(solver.column("equality_residual_inf"))
        ),
        "wbc_inequality_violation_max": float(
            np.max(solver.column("inequality_violation_inf"))
        ),
        "solver_time_start_s": float(solver_time[0]),
        "solver_time_end_s": float(solver_time[-1]),
    }
    return metrics


def validate_metrics(
    run: GaitRun,
    metrics: Mapping[str, object],
    expect_dynamic: bool,
) -> None:
    errors: List[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    landing_counts = np.asarray(metrics["landing_counts"], dtype=float)
    landing_actual = np.asarray(
        metrics["landing_actual_forward_mm"], dtype=float
    )
    require(
        landing_counts.size == 8 and
        np.array_equal(landing_counts, np.arange(1.0, 9.0)),
        "expected exactly eight +1 landing events",
    )
    require(
        metrics["completed_steps"] == 8,
        "run did not complete eight steps",
    )
    require(
        metrics["plan_submissions"] == 1,
        "expected exactly one plan submission",
    )
    require(
        metrics["plan_replans"] == 7,
        "expected exactly seven rolling replans",
    )
    require(
        metrics["rejected_samples"] == 0,
        "gait input/command was rejected",
    )
    require(
        metrics["final_walking_state"] == 2 and
        metrics["final_plan_size"] == 1,
        "run did not finish in singleton Standing",
    )
    require(
        float(metrics["straight_lock_max_abs"]) <= 1.0e-12,
        "lateral/yaw execution lock was violated",
    )
    require(
        float(metrics["force_left_right_max_difference_n"]) <= 1.0e-9,
        "left/right applied forces differ",
    )
    require(
        float(metrics["force_target_left_right_max_difference_n"])
        <= 1.0e-12,
        "left/right force targets differ",
    )
    require(
        float(metrics["force_application_max_error_n"]) <= 1.0e-12,
        "applied force does not equal target times envelope",
    )
    require(
        float(metrics["crg_valid_force_window_percent"]) >= 100.0,
        "CRG input was invalid during the force window",
    )
    require(
        float(metrics["gait_mapping_max_error_mps"]) <= 1.0e-12,
        "CRG-to-vx mapping is inconsistent",
    )
    require(
        float(metrics["desired_step_mapping_max_error_m"]) <= 1.0e-12,
        "vx-to-step mapping is inconsistent",
    )
    require(
        landing_actual.size == 8 and
        np.all(np.diff(landing_actual) > 0.0),
        "landing progress is not strictly forward",
    )
    require(
        float(metrics["final_actual_forward_mm"]) > 30.0,
        "executed forward progress is too small",
    )
    require(
        float(metrics["forward_tracking_percent"]) >= 90.0,
        "forward tracking is below 90%",
    )
    require(
        float(metrics["maximum_abs_lateral_mid_mm"]) <= 2.0,
        "foot-mid lateral excursion exceeds 2 mm",
    )
    require(
        float(metrics["minimum_base_z_m"]) >= 0.705,
        "base height fell below 0.705 m",
    )
    require(
        float(metrics["minimum_com_z_m"]) >= 0.653,
        "CoM height fell below 0.653 m",
    )
    require(
        float(metrics["wbc_solver_nonzero_percent"]) <= 7.0,
        "WBC nonzero status exceeds 7%",
    )
    require(
        float(metrics["wbc_solver_longest_nonzero_run_ms"]) <= 50.0,
        "WBC nonzero status persisted longer than 50 ms",
    )
    require(
        float(metrics["wbc_equality_residual_max"]) <= 1.0e-8,
        "WBC equality residual exceeds 1e-8",
    )
    require(
        float(metrics["wbc_inequality_violation_max"]) <= 1.0e-8,
        "WBC inequality violation exceeds 1e-8",
    )

    force_std = float(metrics["force_std_core_each_hand_n"])
    if expect_dynamic:
        require(
            metrics["profile_mode"] ==
            "collaborative_transport_phased",
            "dynamic run does not identify the phased profile",
        )
        require(
            force_std >= 0.05,
            "dynamic force has insufficient variation",
        )
        require(
            (
                float(metrics["force_max_core_each_hand_n"])
                - float(metrics["force_min_core_each_hand_n"])
            )
            >= 0.9,
            "dynamic applied-force span is below 0.9 N/hand",
        )
        expected_min = _metadata_float(
            run.metadata,
            "external_fx_profile_conservative_min_n",
        )
        expected_max = _metadata_float(
            run.metadata,
            "external_fx_profile_conservative_max_n",
        )
        require(
            abs(
                float(metrics["force_target_min_core_each_hand_n"])
                - expected_min
            ) <= 1.0e-9,
            "dynamic force did not reach its configured low target",
        )
        require(
            abs(
                float(metrics["force_target_max_core_each_hand_n"])
                - expected_max
            ) <= 1.0e-9,
            "dynamic force did not reach its configured high target",
        )
    else:
        require(
            force_std <= 1.0e-9,
            "constant comparison run is not constant in the core window",
        )

    if errors:
        raise ValueError(
            f"{run.label} failed QA:\n  - " +
            "\n  - ".join(errors)
        )


def validate_comparison(
    constant: GaitRun,
    dynamic: GaitRun,
    constant_metrics: Mapping[str, object],
    dynamic_metrics: Mapping[str, object],
) -> Dict[str, object]:
    mismatches: List[str] = []
    for key in MATCHED_METADATA_KEYS:
        left = constant.metadata.get(key)
        right = dynamic.metadata.get(key)
        if left is None or right is None:
            mismatches.append(f"{key}: missing ({left}, {right})")
            continue
        try:
            equal = math.isclose(
                float(left),
                float(right),
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        except ValueError:
            equal = left == right
        if not equal:
            mismatches.append(f"{key}: {left} != {right}")

    for key in constant.logs:
        constant_time = _time_seconds(constant.logs[key])
        dynamic_time = _time_seconds(dynamic.logs[key])
        if (
            constant_time.shape != dynamic_time.shape
            or not np.array_equal(constant_time, dynamic_time)
        ):
            mismatches.append(f"{key}: time grids differ")
    if mismatches:
        raise ValueError(
            "Runs are not a controlled comparison:\n  - " +
            "\n  - ".join(mismatches)
        )

    constant_impulse = float(
        constant_metrics["force_impulse_each_hand_n_s"]
    )
    dynamic_impulse = float(
        dynamic_metrics["force_impulse_each_hand_n_s"]
    )
    impulse_delta = dynamic_impulse - constant_impulse
    if abs(impulse_delta) > 0.02:
        raise ValueError(
            "Force impulses are not matched within 0.02 N*s/hand: "
            f"constant={constant_impulse}, dynamic={dynamic_impulse}"
        )

    boundaries = dynamic_metrics["force_phase_boundaries"]
    profile_start = next(
        (
            float(boundary["time_s"])
            for boundary in boundaries
            if int(boundary["phase_index"]) == 1
        ),
        None,
    )
    profile_end = next(
        (
            float(boundary["time_s"])
            for boundary in boundaries
            if (
                int(boundary["phase_index"]) == 6
                and (
                    profile_start is None
                    or float(boundary["time_s"]) > profile_start
                )
            )
        ),
        None,
    )
    if profile_start is None or profile_end is None:
        raise ValueError(
            "Dynamic run does not contain complete phase-1 to phase-6 "
            "boundaries"
        )

    dynamic_force = dynamic.logs["force"]
    dynamic_force_time = _time_seconds(dynamic_force)
    dynamic_common_force = 0.5 * (
        dynamic_force.column("l_fx")
        + dynamic_force.column("r_fx")
    )
    dynamic_crg = dynamic.logs["crg"]
    dynamic_crg_time = _time_seconds(dynamic_crg)
    dynamic_common_crg_mm = 500.0 * (
        dynamic_crg.column("l_dxf0")
        + dynamic_crg.column("r_dxf0")
    )
    dynamic_state = dynamic.logs["state"]
    dynamic_state_time = _time_seconds(dynamic_state)
    force_profile_mask = _window_mask(
        dynamic_force_time, profile_start, profile_end
    )
    crg_profile_mask = _window_mask(
        dynamic_crg_time, profile_start, profile_end
    )
    state_profile_mask = _window_mask(
        dynamic_state_time, profile_start, profile_end
    )
    replan_times = np.asarray(
        dynamic_metrics["replan_times_s"], dtype=float
    )
    replan_strides = np.asarray(
        dynamic_metrics["replanned_stride_mm"], dtype=float
    )
    replan_profile_mask = _window_mask(
        replan_times, profile_start, profile_end
    )
    if np.count_nonzero(replan_profile_mask) < 2:
        raise ValueError(
            "Dynamic profile window contains fewer than two gait replans"
        )
    profile_replan_strides = replan_strides[replan_profile_mask]

    return {
        "matched_metadata_keys": list(MATCHED_METADATA_KEYS),
        "force_impulse_delta_each_hand_n_s": impulse_delta,
        "final_actual_forward_delta_mm": (
            float(dynamic_metrics["final_actual_forward_mm"])
            - float(constant_metrics["final_actual_forward_mm"])
        ),
        "final_planned_forward_delta_mm": (
            float(dynamic_metrics["final_planned_forward_mm"])
            - float(constant_metrics["final_planned_forward_mm"])
        ),
        "tracking_delta_percentage_points": (
            float(dynamic_metrics["forward_tracking_percent"])
            - float(constant_metrics["forward_tracking_percent"])
        ),
        "dynamic_replanned_stride_range_mm": (
            max(dynamic_metrics["replanned_stride_mm"])
            - min(dynamic_metrics["replanned_stride_mm"])
        ),
        "dynamic_profile_window_s": [profile_start, profile_end],
        "dynamic_force_range_profile_each_hand_n": float(
            np.ptp(dynamic_common_force[force_profile_mask])
        ),
        "dynamic_crg_range_profile_mm": float(
            np.ptp(dynamic_common_crg_mm[crg_profile_mask])
        ),
        "dynamic_command_vx_range_profile_mm_per_s": float(
            1000.0 * np.ptp(
                dynamic_state.column("command_vx")[
                    state_profile_mask
                ]
            )
        ),
        "dynamic_replanned_stride_min_profile_mm": float(
            np.min(profile_replan_strides)
        ),
        "dynamic_replanned_stride_max_profile_mm": float(
            np.max(profile_replan_strides)
        ),
        "dynamic_replanned_stride_range_profile_mm": float(
            np.ptp(profile_replan_strides)
        ),
        "dynamic_force_range_core_each_hand_n": (
            float(dynamic_metrics["force_max_core_each_hand_n"])
            - float(dynamic_metrics["force_min_core_each_hand_n"])
        ),
        "dynamic_crg_range_core_mm": (
            float(dynamic_metrics["crg_max_core_mm"])
            - float(dynamic_metrics["crg_min_core_mm"])
        ),
        "dynamic_command_vx_range_core_mm_per_s": (
            float(dynamic_metrics["command_vx_max_core_mm_per_s"])
            - float(dynamic_metrics["command_vx_min_core_mm_per_s"])
        ),
        "constant_replanned_stride_range_mm": (
            max(constant_metrics["replanned_stride_mm"])
            - min(constant_metrics["replanned_stride_mm"])
        ),
        "dynamic_minus_constant_solver_nonzero_percentage_points": (
            float(dynamic_metrics["wbc_solver_nonzero_percent"])
            - float(constant_metrics["wbc_solver_nonzero_percent"])
        ),
    }


def _shade_force_window(
    axes: Iterable[plt.Axes],
    run: GaitRun,
) -> None:
    start, core_start, core_end, end = _force_window(run)
    for axis in axes:
        axis.axvspan(
            start, end, color=GOLD, alpha=0.045, linewidth=0
        )
        axis.axvspan(
            core_start,
            core_end,
            color=GOLD,
            alpha=0.025,
            linewidth=0,
        )


def _draw_phase_boundaries(
    axes: Iterable[plt.Axes],
    boundaries: Sequence[Mapping[str, object]],
) -> None:
    for boundary in boundaries[1:]:
        time_value = float(boundary["time_s"])
        for axis in axes:
            axis.axvline(
                time_value,
                color=GREY,
                linestyle=(0, (2, 3)),
                linewidth=0.75,
                alpha=0.45,
            )


def _plot_column(
    axes: Sequence[plt.Axes],
    run: GaitRun,
    metrics: Mapping[str, object],
    maximum_points: int,
    dynamic: bool,
) -> List[plt.Axes]:
    force = run.logs["force"]
    crg = run.logs["crg"]
    state = run.logs["state"]
    progress = run.logs["progress"]
    force_time = _time_seconds(force)
    crg_time = _time_seconds(crg)
    state_time = _time_seconds(state)
    progress_time = _time_seconds(progress)

    _shade_force_window(axes, run)
    if dynamic:
        _draw_phase_boundaries(
            axes, metrics["force_phase_boundaries"]
        )

    common_force = 0.5 * (
        force.column("l_fx") + force.column("r_fx")
    )
    common_target = 0.5 * (
        force.column("target_l_fx") + force.column("target_r_fx")
    )
    time, values = _downsample(
        force_time, common_force, maximum_points
    )
    axes[0].plot(
        time, values, color=BLUE, linewidth=2.0,
        label="Applied common Fx",
    )
    time, values = _downsample(
        force_time, common_target, maximum_points
    )
    axes[0].plot(
        time, values, color=ORANGE, linewidth=1.15,
        linestyle="--", label="Profile target",
    )
    axes[0].set_title(run.label, color=INK, fontsize=13)
    axes[0].legend(
        loc="lower left" if dynamic else "lower right",
        ncol=2,
    )

    common_crg_mm = 500.0 * (
        crg.column("l_dxf0") + crg.column("r_dxf0")
    )
    time, values = _downsample(
        crg_time, common_crg_mm, maximum_points
    )
    axes[1].plot(
        time, values, color=BLUE, linewidth=2.0,
        label="Filtered common CRG dx",
    )
    stiffness = _metadata_float(
        run.metadata, "crg_arm_ka_translation_n_per_m"
    )
    theoretical = (
        1000.0 *
        np.interp(crg_time, force_time, common_force) /
        stiffness
    )
    time, values = _downsample(
        crg_time, theoretical, maximum_points
    )
    axes[1].plot(
        time, values, color=ORANGE, linewidth=1.2,
        linestyle="--", label="Applied Fx / K",
    )
    deadband_mm = 1000.0 * _metadata_float(
        run.metadata, "gait_common_deadband_m"
    )
    axes[1].axhline(
        deadband_mm, color=GREY, linestyle=":", linewidth=1.0,
        label=f"Deadband ({deadband_mm:.1f} mm)",
    )
    axes[1].legend(loc="lower right", ncol=2)

    command_time, command_values = _downsample(
        state_time,
        1000.0 * state.column("command_vx"),
        maximum_points,
    )
    axes[2].plot(
        command_time,
        command_values,
        color=BLUE,
        linewidth=1.9,
        label="Generated vx",
    )
    stride_axis = axes[2].twinx()
    update_mask = (
        (state.column("plan_updated") > 0.5)
        & (state.column("stopping") < 0.5)
    )
    stride_axis.scatter(
        state_time[update_mask],
        1000.0 * state.column("step_length")[update_mask],
        s=38,
        facecolors="white",
        edgecolors=ORANGE,
        linewidths=1.5,
        label="Next planned stride",
        zorder=5,
    )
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
        label="Completed steps",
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
        label="Landing event",
    )
    for index, (time_value, count) in enumerate(
        zip(landing_times, landing_counts), start=1
    ):
        axes[3].annotate(
            f"L{index}",
            (time_value, count),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=7.5,
        )
    axes[3].legend(loc="lower right", ncol=2)

    actual_mm = (
        1000.0 * progress.column("actual_foot_mid_forward_m")
    )
    planned_mm = (
        1000.0 * progress.column("plan_foot_mid_forward_m")
    )
    base_mm = 1000.0 * progress.column("sim_base_forward_m")
    com_mm = 1000.0 * progress.column("sim_com_forward_m")
    for values, color, linestyle, width, label in (
        (actual_mm, BLUE, "-", 2.0, "Actual foot midpoint"),
        (planned_mm, INK, "--", 1.4, "Planned foot midpoint"),
        (base_mm, ORANGE, ":", 1.6, "Base forward"),
        (com_mm, GREY, "-.", 1.3, "CoM forward"),
    ):
        time, sampled = _downsample(
            progress_time, values, maximum_points
        )
        axes[4].plot(
            time,
            sampled,
            color=color,
            linestyle=linestyle,
            linewidth=width,
            label=label,
        )
    axes[4].scatter(
        landing_times,
        np.interp(landing_times, progress_time, actual_mm),
        s=27,
        facecolors=ORANGE,
        edgecolors="white",
        linewidths=0.7,
        zorder=5,
    )
    axes[4].legend(loc="upper left", ncol=2)

    return [stride_axis]


def _add_dynamic_force_zoom(
    axis: plt.Axes,
    run: GaitRun,
    metrics: Mapping[str, object],
    maximum_points: int,
) -> None:
    """Add an explicitly labelled zoom of only the varying-force phases."""
    force = run.logs["force"]
    force_time = _time_seconds(force)
    common_force = 0.5 * (
        force.column("l_fx") + force.column("r_fx")
    )
    common_target = 0.5 * (
        force.column("target_l_fx") + force.column("target_r_fx")
    )
    boundaries = metrics["force_phase_boundaries"]
    core_start, core_end = metrics["force_core_window_s"]
    zoom_start = next(
        (
            float(boundary["time_s"])
            for boundary in boundaries
            if int(boundary["phase_index"]) == 1
        ),
        float(core_start),
    )
    zoom_end = next(
        (
            float(boundary["time_s"])
            for boundary in boundaries
            if (
                int(boundary["phase_index"]) == 6
                and float(boundary["time_s"]) > zoom_start
            )
        ),
        float(core_end),
    )
    zoom_mask = _window_mask(force_time, zoom_start, zoom_end)
    zoom_values = np.concatenate(
        (common_force[zoom_mask], common_target[zoom_mask])
    )
    zoom_min = float(np.min(zoom_values))
    zoom_max = float(np.max(zoom_values))
    zoom_span = zoom_max - zoom_min
    padding = max(0.08, 0.10 * zoom_span)

    zoom_axis = axis.inset_axes((0.49, 0.13, 0.48, 0.66))
    for values, color, linestyle, width in (
        (common_force, BLUE, "-", 1.65),
        (common_target, ORANGE, "--", 1.0),
    ):
        time, sampled = _downsample(
            force_time[zoom_mask],
            values[zoom_mask],
            maximum_points,
        )
        zoom_axis.plot(
            time,
            sampled,
            color=color,
            linestyle=linestyle,
            linewidth=width,
        )
    zoom_axis.axhline(
        float(metrics["force_mean_core_each_hand_n"]),
        color=GREY,
        linestyle=":",
        linewidth=0.8,
        alpha=0.8,
    )
    for boundary in boundaries:
        boundary_time = float(boundary["time_s"])
        phase_index = int(boundary["phase_index"])
        if (
            zoom_start - 1.0e-12 <= boundary_time
            <= zoom_end + 1.0e-12
        ):
            zoom_axis.axvline(
                boundary_time,
                color=GREY,
                linestyle=(0, (2, 3)),
                linewidth=0.65,
                alpha=0.55,
            )
            if phase_index in (1, 2, 3, 4, 5):
                zoom_axis.text(
                    boundary_time + 0.04,
                    zoom_max + 0.72 * padding,
                    str(boundary["label"])
                    .replace(" ↑", "")
                    .replace(" ↓", ""),
                    color=GREY,
                    fontsize=6.2,
                    rotation=90,
                    va="top",
                    clip_on=True,
                )
    zoom_axis.set_xlim(zoom_start, zoom_end)
    zoom_axis.set_ylim(zoom_min - padding, zoom_max + padding)
    zoom_axis.set_title(
        f"Dynamic-phase zoom ({zoom_start:g}–{zoom_end:g} s)",
        color=INK,
        fontsize=8.0,
        pad=3,
    )
    zoom_axis.set_ylabel("N/hand", color=GREY, fontsize=7.0)
    zoom_axis.tick_params(
        axis="both",
        labelsize=6.8,
        colors=GREY,
        length=2.5,
    )
    zoom_axis.grid(
        axis="y",
        color=LIGHT_GREY,
        linewidth=0.55,
        alpha=0.75,
    )
    zoom_axis.text(
        0.02,
        0.06,
        f"force span = {zoom_span:.2f} N",
        transform=zoom_axis.transAxes,
        color=INK,
        fontsize=7.1,
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": LIGHT_GREY,
            "alpha": 0.9,
        },
    )


def _plot_run_figure(
    run: GaitRun,
    metrics: Mapping[str, object],
    comparison: Mapping[str, object],
    output_dir: Path,
    formats: Sequence[str],
    maximum_points: int,
    maximum_time: float,
    progress_limits: Tuple[float, float],
    dynamic: bool,
) -> List[Path]:
    figure, axes = plt.subplots(
        5,
        1,
        figsize=(10.5, 16.0),
        sharex=True,
        gridspec_kw={
            "height_ratios": (1.0, 1.1, 1.05, 0.9, 1.25),
            "hspace": 0.20,
        },
    )
    twins = _plot_column(
        axes,
        run,
        metrics,
        maximum_points,
        dynamic=dynamic,
    )

    row_labels = (
        "Forward Fx [N/hand]",
        "Common CRG dx [mm]",
        "Forward command [mm/s]",
        "Completed steps",
        "Forward displacement [mm]",
    )
    for axis, label in zip(axes, row_labels):
        axis.set_ylabel(label)
    twins[0].set_ylabel("Next stride [mm]", color=ORANGE)
    twins[0].set_ylim(1.5, 10.0)

    # These identical limits are deliberately applied to both standalone
    # figures so the visual comparison remains quantitative.
    axes[0].set_ylim(-0.25, 5.85)
    axes[1].set_ylim(-0.25, 7.15)
    axes[2].set_ylim(-0.15, 4.85)
    axes[3].set_ylim(-0.35, 8.8)
    axes[3].set_yticks(range(0, 9))
    axes[4].set_ylim(*progress_limits)
    axes[4].set_xlabel("Simulation time [s]")
    for axis in axes:
        axis.grid(
            axis="y",
            color=LIGHT_GREY,
            linewidth=0.7,
            alpha=0.8,
        )
        axis.spines["top"].set_visible(False)
        axis.set_xlim(0.0, maximum_time)

    if dynamic:
        _add_dynamic_force_zoom(
            axes[0],
            run,
            metrics,
            maximum_points,
        )

    impulse = float(metrics["force_impulse_each_hand_n_s"])
    if dynamic:
        title = "CRG gait evidence — dynamic collaborative lead force"
        subtitle = (
            f"C²-continuous "
            f"{metrics['force_min_core_each_hand_n']:.1f}–"
            f"{metrics['force_max_core_each_hand_n']:.1f} N/hand "
            f"profile about 5 N; impulse {impulse:.2f} N·s/hand. "
            "Straight-line gait only."
        )
        response_note = (
            f"Dynamic-phase replans="
            f"{comparison['dynamic_replanned_stride_min_profile_mm']:.2f}–"
            f"{comparison['dynamic_replanned_stride_max_profile_mm']:.2f} "
            f"mm (span "
            f"{comparison['dynamic_replanned_stride_range_profile_mm']:.2f}"
            " mm); "
            "the inset magnifies only the force y-scale."
        )
        output_stem = "crg_dynamic_force_evidence"
    else:
        title = "CRG gait evidence — constant collaborative lead force"
        subtitle = (
            f"Constant 5.0 N/hand trial; impulse "
            f"{impulse:.2f} N·s/hand. Straight-line gait only."
        )
        response_note = (
            "This figure uses the same x/y limits as the dynamic-force "
            "figure."
        )
        output_stem = "crg_constant_force_evidence"

    figure.suptitle(
        title,
        x=0.095,
        y=0.990,
        ha="left",
        fontsize=16,
        color=INK,
    )
    figure.text(
        0.095,
        0.970,
        subtitle,
        ha="left",
        fontsize=10.0,
        color=GREY,
    )
    figure.text(
        0.095,
        0.034,
        (
            f"8 landings; actual="
            f"{metrics['final_actual_forward_mm']:.2f} mm, plan="
            f"{metrics['final_planned_forward_mm']:.2f} mm, tracking="
            f"{metrics['forward_tracking_percent']:.2f}%. "
            f"{response_note}"
        ),
        ha="left",
        fontsize=8.8,
        color=INK,
    )
    footer_note = (
        "Gold shading: force window; vertical dotted lines: dynamic phase "
        "boundaries. Source: MuJoCo structured experiment logs."
        if dynamic
        else
        "Gold shading: force window. Source: MuJoCo structured experiment "
        "logs."
    )
    figure.text(
        0.095,
        0.017,
        footer_note,
        ha="left",
        fontsize=8.0,
        color=GREY,
    )
    figure.subplots_adjust(
        left=0.095,
        right=0.905,
        bottom=0.075,
        top=0.915,
        hspace=0.22,
    )

    output_paths: List[Path] = []
    for output_format in formats:
        output_path = output_dir / f"{output_stem}.{output_format}"
        figure.savefig(
            output_path,
            dpi=220 if output_format == "png" else None,
            bbox_inches="tight",
        )
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Figure was not written: {output_path}")
        output_paths.append(output_path)
    plt.close(figure)
    return output_paths


def plot_comparison(
    constant: GaitRun,
    dynamic: GaitRun,
    constant_metrics: Mapping[str, object],
    dynamic_metrics: Mapping[str, object],
    comparison: Mapping[str, object],
    output_dir: Path,
    formats: Sequence[str],
    maximum_points: int,
) -> Dict[str, List[Path]]:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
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
    maximum_time = max(
        _time_seconds(constant.logs["progress"])[-1],
        _time_seconds(dynamic.logs["progress"])[-1],
    )
    progress_series = []
    for run in (constant, dynamic):
        progress = run.logs["progress"]
        for column in (
            "actual_foot_mid_forward_m",
            "plan_foot_mid_forward_m",
            "sim_base_forward_m",
            "sim_com_forward_m",
        ):
            progress_series.append(1000.0 * progress.column(column))
    progress_min = min(float(np.min(values)) for values in progress_series)
    progress_max = max(float(np.max(values)) for values in progress_series)
    progress_padding = max(
        2.0,
        0.04 * (progress_max - progress_min),
    )
    progress_limits = (
        progress_min - progress_padding,
        progress_max + progress_padding,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    constant_paths = _plot_run_figure(
        constant,
        constant_metrics,
        comparison,
        output_dir,
        formats,
        maximum_points,
        maximum_time,
        progress_limits,
        dynamic=False,
    )
    dynamic_paths = _plot_run_figure(
        dynamic,
        dynamic_metrics,
        comparison,
        output_dir,
        formats,
        maximum_points,
        maximum_time,
        progress_limits,
        dynamic=True,
    )
    return {
        "constant": constant_paths,
        "dynamic": dynamic_paths,
    }


def write_landing_csv(
    output_path: Path,
    runs: Sequence[Tuple[GaitRun, Mapping[str, object]]],
) -> None:
    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "run_label",
                "profile_mode",
                "landing_index",
                "time_s",
                "actual_forward_mm",
                "planned_forward_mm",
                "base_forward_mm",
                "com_forward_mm",
                "lateral_mid_mm",
            )
        )
        for run, metrics in runs:
            rows = zip(
                metrics["landing_times_s"],
                metrics["landing_actual_forward_mm"],
                metrics["landing_planned_forward_mm"],
                metrics["landing_base_forward_mm"],
                metrics["landing_com_forward_mm"],
                metrics["landing_lateral_mid_mm"],
            )
            for index, values in enumerate(rows, start=1):
                writer.writerow(
                    (
                        run.label,
                        metrics["profile_mode"],
                        index,
                        *values,
                    )
                )


def write_qa(
    output_path: Path,
    constant_metrics: Mapping[str, object],
    dynamic_metrics: Mapping[str, object],
    comparison: Mapping[str, object],
    artifacts: Mapping[str, Sequence[Path]],
) -> None:
    lines = [
        "PASS: controlled constant-vs-dynamic CRG gait comparison",
        "",
    ]
    for name, metrics in (
        ("constant", constant_metrics),
        ("dynamic", dynamic_metrics),
    ):
        lines.extend(
            (
                f"[{name}]",
                f"profile={metrics['profile_mode']}",
                f"force_mean_core_N={metrics['force_mean_core_each_hand_n']:.9f}",
                f"force_range_core_N=[{metrics['force_min_core_each_hand_n']:.9f}, "
                f"{metrics['force_max_core_each_hand_n']:.9f}]",
                f"force_impulse_Ns={metrics['force_impulse_each_hand_n_s']:.9f}",
                f"completed_steps={metrics['completed_steps']}",
                f"final_actual_mm={metrics['final_actual_forward_mm']:.9f}",
                f"final_planned_mm={metrics['final_planned_forward_mm']:.9f}",
                f"tracking_percent={metrics['forward_tracking_percent']:.9f}",
                f"max_lateral_mm={metrics['maximum_abs_lateral_mid_mm']:.9f}",
                f"min_base_z_m={metrics['minimum_base_z_m']:.9f}",
                f"min_com_z_m={metrics['minimum_com_z_m']:.9f}",
                f"solver_nonzero_percent={metrics['wbc_solver_nonzero_percent']:.9f}",
                f"solver_longest_nonzero_ms={metrics['wbc_solver_longest_nonzero_run_ms']:.3f}",
                "",
            )
        )
    lines.extend(
        (
            "[comparison]",
            f"impulse_delta_Ns={comparison['force_impulse_delta_each_hand_n_s']:.12f}",
            f"actual_forward_delta_mm={comparison['final_actual_forward_delta_mm']:.9f}",
            f"planned_forward_delta_mm={comparison['final_planned_forward_delta_mm']:.9f}",
            f"dynamic_force_range_N={comparison['dynamic_force_range_core_each_hand_n']:.9f}",
            f"dynamic_crg_range_mm={comparison['dynamic_crg_range_core_mm']:.9f}",
            f"dynamic_command_vx_range_mm_per_s={comparison['dynamic_command_vx_range_core_mm_per_s']:.9f}",
            f"dynamic_stride_range_mm={comparison['dynamic_replanned_stride_range_mm']:.9f}",
            f"dynamic_profile_window_s={comparison['dynamic_profile_window_s']}",
            f"dynamic_profile_force_range_N={comparison['dynamic_force_range_profile_each_hand_n']:.9f}",
            f"dynamic_profile_crg_range_mm={comparison['dynamic_crg_range_profile_mm']:.9f}",
            f"dynamic_profile_command_vx_range_mm_per_s={comparison['dynamic_command_vx_range_profile_mm_per_s']:.9f}",
            f"dynamic_profile_stride_range_mm={comparison['dynamic_replanned_stride_range_profile_mm']:.9f}",
            "",
            "[artifacts]",
            "constant=" + ",".join(
                path.name for path in artifacts["constant"]
            ),
            "dynamic=" + ",".join(
                path.name for path in artifacts["dynamic"]
            ),
        )
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
        description=(
            "Validate and plot a controlled constant-vs-dynamic "
            "collaborative-force CRG gait comparison."
        )
    )
    parser.add_argument(
        "--constant",
        required=True,
        help="Raw log directory or archive prefix for the 5 N run.",
    )
    parser.add_argument(
        "--dynamic",
        required=True,
        help="Raw log directory or archive prefix for the dynamic run.",
    )
    parser.add_argument(
        "--constant-label",
        default="Constant 5 N/hand",
    )
    parser.add_argument(
        "--dynamic-label",
        default="Dynamic 4.5–5.5 N/hand",
    )
    parser.add_argument(
        "--output-dir",
        default="plots/crg_dynamic_force_comparison",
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
        help="Maximum plotted points per line; QA uses every sample.",
    )
    args = parser.parse_args()

    constant = load_run(args.constant, args.constant_label)
    dynamic = load_run(args.dynamic, args.dynamic_label)
    constant_metrics = analyze_run(constant)
    dynamic_metrics = analyze_run(dynamic)
    validate_metrics(
        constant, constant_metrics, expect_dynamic=False
    )
    validate_metrics(
        dynamic, dynamic_metrics, expect_dynamic=True
    )
    comparison = validate_comparison(
        constant,
        dynamic,
        constant_metrics,
        dynamic_metrics,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    artifacts = plot_comparison(
        constant,
        dynamic,
        constant_metrics,
        dynamic_metrics,
        comparison,
        output_dir,
        args.formats,
        args.maximum_points,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "crg_dynamic_vs_constant_summary.json").write_text(
        json.dumps(
            {
                "constant": constant_metrics,
                "dynamic": dynamic_metrics,
                "comparison": comparison,
                "artifacts": {
                    name: [path.name for path in paths]
                    for name, paths in artifacts.items()
                },
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    write_landing_csv(
        output_dir / "crg_dynamic_vs_constant_landings.csv",
        (
            (constant, constant_metrics),
            (dynamic, dynamic_metrics),
        ),
    )
    write_qa(
        output_dir / "crg_dynamic_vs_constant_qa.txt",
        constant_metrics,
        dynamic_metrics,
        comparison,
        artifacts,
    )

    print(f"Wrote comparison artifacts to {output_dir}")
    for name in ("constant", "dynamic"):
        print(
            f"  {name}: " +
            ", ".join(str(path) for path in artifacts[name])
        )
    print(
        "Validated: matched impulse, both runs completed 8 steps; "
        f"constant={constant_metrics['final_actual_forward_mm']:.3f} mm, "
        f"dynamic={dynamic_metrics['final_actual_forward_mm']:.3f} mm."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
