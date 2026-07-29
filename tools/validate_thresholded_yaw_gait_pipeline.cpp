#include <hrp4_locomotion/InteractionGuidedFootstepAdjuster.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include <Eigen/Core>

#include <hrp4_locomotion/DoubleSupportConfiguration.hpp>
#include <hrp4_locomotion/WalkingState.hpp>

namespace {

bool require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    return false;
  }
  return true;
}

double yaw(const labrob::SE3& pose) {
  return std::atan2(pose.R(1, 0), pose.R(0, 0));
}

double meanYaw(
    const labrob::SE3& left,
    const labrob::SE3& right) {
  const double left_yaw = yaw(left);
  const double right_yaw = yaw(right);
  const double difference = std::atan2(
      std::sin(right_yaw - left_yaw),
      std::cos(right_yaw - left_yaw));
  return left_yaw + 0.5 * difference;
}

labrob::WalkingData makeStandingData(
    const labrob::SE3& left,
    const labrob::SE3& right) {
  labrob::WalkingData data;
  data.t0 = 0;
  data.footstep_plan.emplace_back(
      labrob::DoubleSupportConfiguration(
          left,
          right,
          labrob::Foot::RIGHT),
      0.0,
      2000,
      labrob::WalkingState::Standing);
  return data;
}

labrob::InteractionGuidedFootstepAdjuster::HandInteractionInput
makeInput(
    double left_dx_m,
    double right_dx_m,
    double pair_yaw_moment_nm) {
  labrob::InteractionGuidedFootstepAdjuster::HandInteractionInput input;
  input.enabled = true;
  input.valid = true;
  input.left_displacement_world_m.x() = left_dx_m;
  input.right_displacement_world_m.x() = right_dx_m;
  input.use_explicit_hand_positions = true;
  input.left_hand_position_world_m =
      Eigen::Vector3d(0.0, 0.25, 1.0);
  input.right_hand_position_world_m =
      Eigen::Vector3d(0.0, -0.25, 1.0);
  input.use_pair_yaw_moment = true;
  input.pair_yaw_moment_nm = pair_yaw_moment_nm;
  return input;
}

labrob::InteractionGuidedFootstepAdjuster::Parameters
makeParameters() {
  labrob::InteractionGuidedFootstepAdjuster::Parameters parameters;
  parameters.enabled = true;
  parameters.continuous_straight_walking = true;
  parameters.starting_duration_msec = 600;
  parameters.single_support_duration_msec = 600;
  parameters.double_support_duration_msec = 1500;
  parameters.stopping_duration_msec = 2000;
  parameters.maximum_step_length_m = 0.015;
  parameters.maximum_step_length_change_m = 0.0035;
  parameters.maximum_forward_velocity_mps = 0.0045;
  parameters.common_motion_kp_per_sec = 1.15;
  parameters.yaw_gate.enabled = true;
  parameters.yaw_gate.activation_moment_threshold_nm = 0.40;
  parameters.yaw_gate.deactivation_moment_threshold_nm = 0.30;
  parameters.yaw_gate.yaw_error_deadband_rad = 0.002;
  parameters.yaw_gate.yaw_error_kp_per_sec = 0.35;
  parameters.yaw_gate.maximum_yaw_rate_rad_per_sec = 0.004;
  parameters.maximum_yaw_step_rad = 0.008;
  parameters.maximum_yaw_step_change_rad = 0.003;
  parameters.maximum_cumulative_yaw_rad = 0.035;
  return parameters;
}

}  // namespace

int main() {
  bool ok = true;
  const labrob::SE3 left(
      Eigen::Matrix3d::Identity(),
      Eigen::Vector3d(0.0, 0.12, 0.0));
  const labrob::SE3 right(
      Eigen::Matrix3d::Identity(),
      Eigen::Vector3d(0.0, -0.12, 0.0));
  const auto parameters = makeParameters();

  // Equal common force but a one-newton hand difference stays below the
  // physical moment threshold and must retain the exact straight-foot lock.
  auto low_data = makeStandingData(left, right);
  labrob::InteractionGuidedFootstepAdjuster low_adjuster(parameters);
  low_adjuster.setHandInteractionInput(
      makeInput(6.0 / 800.0, 7.0 / 800.0, 0.175));
  (void)low_adjuster.update(0, left, right, low_data);
  const auto low_result =
      low_adjuster.update(250, left, right, low_data);
  ok &= require(
      low_result.plan_submitted &&
          !low_result.yaw_gate_active &&
          low_result.generated_planar_command.z() == 0.0 &&
          low_result.applied_yaw_step_rad == 0.0,
      "below-threshold unequal hands must submit a straight plan");
  for (const auto& element : low_data.footstep_plan) {
    const auto& feet = element.getFeetPlacement();
    ok &= require(
        feet.getLeftFootConfiguration().R.isApprox(
            Eigen::Matrix3d::Identity(), 1.0e-12) &&
            feet.getRightFootConfiguration().R.isApprox(
                Eigen::Matrix3d::Identity(), 1.0e-12),
        "below-threshold plan must keep every foot yaw exactly locked");
  }

  // The same forward common command with a three-newton difference exceeds
  // the moment threshold and produces a small positive future-foot rotation.
  auto high_data = makeStandingData(left, right);
  labrob::InteractionGuidedFootstepAdjuster high_adjuster(parameters);
  high_adjuster.setHandInteractionInput(
      makeInput(5.0 / 800.0, 8.0 / 800.0, 0.525));
  const auto high_start =
      high_adjuster.update(0, left, right, high_data);
  const auto high_result =
      high_adjuster.update(250, left, right, high_data);
  ok &= require(
      high_start.yaw_gate_activated &&
          high_start.yaw_gate_active &&
          high_start.generated_planar_command.z() > 0.0,
      "above-threshold input must open the physical moment gate");
  ok &= require(
      high_result.plan_submitted &&
          high_result.yaw_gate_active &&
          high_result.generated_planar_command.z() > 0.0 &&
          high_result.applied_yaw_step_rad > 0.0 &&
          high_result.applied_yaw_step_rad <=
              parameters.maximum_yaw_step_change_rad + 1.0e-12,
      "above-threshold input must submit a slew-limited positive turn");
  double maximum_high_mean_yaw = 0.0;
  for (const auto& element : high_data.footstep_plan) {
    const auto& feet = element.getFeetPlacement();
    maximum_high_mean_yaw = std::max(
        maximum_high_mean_yaw,
        meanYaw(
            feet.getLeftFootConfiguration(),
            feet.getRightFootConfiguration()));
  }
  ok &= require(
      maximum_high_mean_yaw > 0.0,
      "future high-moment footsteps must contain positive yaw");

  // Mirroring force and displacement differences must mirror the turn.
  auto mirrored_data = makeStandingData(left, right);
  labrob::InteractionGuidedFootstepAdjuster mirrored_adjuster(
      parameters);
  mirrored_adjuster.setHandInteractionInput(
      makeInput(8.0 / 800.0, 5.0 / 800.0, -0.525));
  (void)mirrored_adjuster.update(0, left, right, mirrored_data);
  const auto mirrored_result =
      mirrored_adjuster.update(250, left, right, mirrored_data);
  double minimum_mirrored_mean_yaw = 0.0;
  for (const auto& element : mirrored_data.footstep_plan) {
    const auto& feet = element.getFeetPlacement();
    minimum_mirrored_mean_yaw = std::min(
        minimum_mirrored_mean_yaw,
        meanYaw(
            feet.getLeftFootConfiguration(),
            feet.getRightFootConfiguration()));
  }
  ok &= require(
      mirrored_result.plan_submitted &&
          mirrored_result.generated_planar_command.z() < 0.0 &&
          mirrored_result.applied_yaw_step_rad < 0.0 &&
          minimum_mirrored_mean_yaw < 0.0,
      "mirrored high moment must produce a mirrored negative turn");

  // A large differential input cannot create an in-place rotation.
  auto no_forward_data = makeStandingData(left, right);
  labrob::InteractionGuidedFootstepAdjuster no_forward_adjuster(
      parameters);
  no_forward_adjuster.setHandInteractionInput(
      makeInput(0.004, -0.004, 0.525));
  const auto no_forward_start =
      no_forward_adjuster.update(
          0, left, right, no_forward_data);
  const auto no_forward_late =
      no_forward_adjuster.update(
          1000, left, right, no_forward_data);
  ok &= require(
      no_forward_start.yaw_gate_active &&
          no_forward_start.generated_planar_command.z() == 0.0 &&
          !no_forward_late.plan_submitted &&
          no_forward_data.footstep_plan.size() == 1,
      "the yaw gate must remain subordinate to forward walking");

  // Missing physical moment data is invalid only in the opt-in yaw mode.
  auto invalid_data = makeStandingData(left, right);
  labrob::InteractionGuidedFootstepAdjuster invalid_adjuster(
      parameters);
  auto invalid_input =
      makeInput(5.0 / 800.0, 8.0 / 800.0, 0.525);
  invalid_input.use_pair_yaw_moment = false;
  invalid_adjuster.setHandInteractionInput(invalid_input);
  const auto invalid_result =
      invalid_adjuster.update(0, left, right, invalid_data);
  ok &= require(
      invalid_result.command_rejected &&
          !invalid_result.yaw_gate_active &&
          invalid_data.footstep_plan.size() == 1,
      "yaw-enabled gait must fail closed without a physical moment sample");

  if (!ok) {
    return EXIT_FAILURE;
  }
  std::cout
      << "PASS: physical-moment thresholding preserves low-moment straight "
      << "walking, enables bounded signed turning above threshold, and "
      << "forbids in-place or unmeasured yaw."
      << std::endl;
  return EXIT_SUCCESS;
}
