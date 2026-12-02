#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
build_dir="${project_dir}/build"
low_archive="/tmp/crg_yaw_threshold_low"
high_archive="/tmp/crg_yaw_threshold_high"
plot_dir="${project_dir}/plots/crg_yaw_threshold_comparison"

cmake --build "${build_dir}" -j2 --target main

common_args=(
  --sim
  --use-mujoco-step
  --gait-from-crg
  --gait-thresholded-yaw
  --gait-yaw-moment-enter 0.30
  --gait-yaw-moment-exit 0.22
  --gait-yaw-error-deadband 0.002
  --gait-yaw-kp 0.35
  --gait-yaw-rate-limit 0.004
  --gait-yaw-step-limit 0.008
  --gait-yaw-step-slew 0.003
  --gait-yaw-total-limit 0.035
  --torso-compliance-wbc-test
  --crg-rho 0.5
  --crg-admittance-scale 0.25
  --crg-admittance-translation-limit 0.03
  --external-force-start 4
  --external-force-ramp 2
  --stop-time 40
  --mujoco-torque-limit-scale 1
  --auto-save-logs
)

log_files=(
  compliance_test_metadata.txt
  applied_external_wrist_force.txt
  crg_gait_input.txt
  interaction_gait_state.txt
  interaction_gait_progress.txt
  compliance_torso_state.txt
  compliance_torso_jacobian.txt
  wbc_torso_orientation_tracking.txt
  wbc_solver_quality.txt
  all_joint_motor_tau_applied.txt
  all_joint_motor_names.txt
)

archive_logs() {
  local destination="$1"
  mkdir -p "${destination}"
  local filename
  for filename in "${log_files[@]}"; do
    if [[ ! -s "/tmp/${filename}" ]]; then
      echo "Missing or empty log: /tmp/${filename}" >&2
      return 1
    fi
    cp "/tmp/${filename}" "${destination}/${filename}"
  done
}

cd "${project_dir}"

echo "Running below-threshold case: L/R Fx = 4.5/5.5 N"
"${build_dir}/main" \
  "${common_args[@]}" \
  --external-fx-segment 24 4.5 5.5
archive_logs "${low_archive}"

echo "Running above-threshold case: L/R Fx = 4.0/6.0 N"
"${build_dir}/main" \
  "${common_args[@]}" \
  --external-fx-segment 24 4.0 6.0
archive_logs "${high_archive}"

python3 "${script_dir}/plot_crg_yaw_threshold_comparison.py" \
  --low "${low_archive}" \
  --high "${high_archive}" \
  --output-dir "${plot_dir}"

echo "Comparison complete: ${plot_dir}"
