#include <hrp4_locomotion/ComplianceReferenceGenerator.hpp>
#include <hrp4_locomotion/InteractionGuidedFootstepAdjuster.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include <Eigen/Core>

#include <hrp4_locomotion/DoubleSupportConfiguration.hpp>
#include <hrp4_locomotion/WalkingState.hpp>

namespace {

using Generator = labrob::ComplianceReferenceGenerator;
using Adjuster = labrob::InteractionGuidedFootstepAdjuster;
using Vector6d = Generator::Vector6d;
using Matrix6d = Generator::Matrix6d;

constexpr double kDtSec = 0.002;
constexpr int64_t kDtMsec = 2;
constexpr int kZeroForceSamples = 500;
constexpr int kForceSamplesLimit = 2500;
constexpr double kTolerance = 1.0e-12;

bool require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    return false;
  }
  return true;
}

Generator::Parameters makeGeneratorParameters() {
  Generator::Parameters parameters;
  parameters.compliance_mode = Generator::ComplianceMode::HAND_ONLY;
  parameters.use_admittance_dynamics = true;

  parameters.Ma_left = 5.0 * Matrix6d::Identity();
  parameters.Da_left = 63.25 * Matrix6d::Identity();
  parameters.Ka_left = 200.0 * Matrix6d::Identity();
  parameters.Ma_right = 5.0 * Matrix6d::Identity();
  parameters.Da_right = 63.25 * Matrix6d::Identity();
  parameters.Ka_right = 200.0 * Matrix6d::Identity();

  parameters.S_left.setZero();
  parameters.S_right.setZero();
  parameters.S_left.topLeftCorner<3, 3>().setIdentity();
  parameters.S_right.topLeftCorner<3, 3>().setIdentity();

  parameters.delta_xc_left_limit = Vector6d::Constant(0.05);
  parameters.delta_xc_right_limit = Vector6d::Constant(0.05);
  parameters.filter_alpha = 0.98;
  return parameters;
}

Generator::Input makeGeneratorInput(
    double left_force_x_newton,
    double right_force_x_newton) {
  Generator::Input input;
  input.dt = kDtSec;
  input.wrench_left.x() = left_force_x_newton;
  input.wrench_right.x() = right_force_x_newton;
  return input;
}

bool outputIsFinite(const Generator::Output& output) {
  return output.delta_xc_left.allFinite() &&
         output.delta_xc_right.allFinite() &&
         output.delta_dxc_left.allFinite() &&
         output.delta_dxc_right.allFinite() &&
         output.delta_ddxc_left.allFinite() &&
         output.delta_ddxc_right.allFinite() &&
         output.delta_xc_left_filtered.allFinite() &&
         output.delta_xc_right_filtered.allFinite() &&
         output.delta_xb.allFinite() &&
         output.delta_xb_filtered.allFinite() &&
         output.delta_x_left_torso.allFinite() &&
         output.delta_x_right_torso.allFinite() &&
         output.delta_x_left_arm.allFinite() &&
         output.delta_x_right_arm.allFinite() &&
         output.delta_xb_final.allFinite() &&
         output.delta_dxb.allFinite() &&
         output.delta_ddxb.allFinite() &&
         output.delta_dx_left_arm.allFinite() &&
         output.delta_dx_right_arm.allFinite() &&
         output.delta_ddx_left_arm.allFinite() &&
         output.delta_ddx_right_arm.allFinite() &&
         output.x_left_ref_local.allFinite() &&
         output.x_right_ref_local.allFinite() &&
         output.x_left_ref_world.allFinite() &&
         output.x_right_ref_world.allFinite() &&
         output.x_torso_ref.allFinite();
}

labrob::WalkingData makeStandingData(
    const labrob::SE3& left_foot,
    const labrob::SE3& right_foot) {
  labrob::WalkingData data;
  data.t0 = 0;
  data.footstep_plan.emplace_back(
      labrob::DoubleSupportConfiguration(
          left_foot,
          right_foot,
          labrob::Foot::RIGHT),
      0.0,
      2000,
      labrob::WalkingState::Standing);
  return data;
}

Adjuster::HandInteractionInput makeInteractionInput(
    const Generator::Output& output,
    bool use_explicit_hand_positions = false) {
  Adjuster::HandInteractionInput input;
  input.enabled = true;
  input.valid = output.valid;
  input.left_displacement_world_m =
      output.delta_xc_left_filtered.head<3>();
  input.right_displacement_world_m =
      output.delta_xc_right_filtered.head<3>();
  input.use_explicit_hand_positions = use_explicit_hand_positions;
  if (use_explicit_hand_positions) {
    input.left_hand_position_world_m =
        Eigen::Vector3d(0.0, 0.25, 1.0);
    input.right_hand_position_world_m =
        Eigen::Vector3d(0.0, -0.25, 1.0);
  }
  return input;
}

}  // namespace

int main() {
  bool ok = true;

  const labrob::SE3 left_foot(
      Eigen::Matrix3d::Identity(),
      Eigen::Vector3d(0.0, 0.12, 0.0));
  const labrob::SE3 right_foot(
      Eigen::Matrix3d::Identity(),
      Eigen::Vector3d(0.0, -0.12, 0.0));

  Adjuster::Parameters adjuster_parameters;
  adjuster_parameters.enabled = true;
  adjuster_parameters.maximum_hand_displacement_m = 0.05;
  ok &= require(
      std::abs(adjuster_parameters.common_motion_deadband_m - 0.003) <
          kTolerance,
      "the CRG gait pipeline requires the 0.003 m default deadband");
  ok &= require(
      std::abs(adjuster_parameters.common_motion_kp_per_sec - 0.5) <
          kTolerance,
      "the CRG gait pipeline requires the 0.5 1/s default mapping gain");
  ok &= require(
      adjuster_parameters.interaction_activation_dwell_msec >= 250,
      "the interaction activation dwell must be at least 250 ms");

  Generator generator(makeGeneratorParameters());
  generator.reset();
  Adjuster adjuster(adjuster_parameters);
  labrob::WalkingData walking_data =
      makeStandingData(left_foot, right_foot);

  bool all_pipeline_outputs_valid = true;
  bool all_pipeline_outputs_finite = true;
  bool zero_force_plan_submitted = false;
  bool zero_force_command_active = false;
  int64_t time_msec = 0;

  for (int sample = 0; sample < kZeroForceSamples; ++sample) {
    const Generator::Output output =
        generator.update(makeGeneratorInput(0.0, 0.0));
    all_pipeline_outputs_valid =
        all_pipeline_outputs_valid && output.valid;
    all_pipeline_outputs_finite =
        all_pipeline_outputs_finite && outputIsFinite(output);

    adjuster.setHandInteractionInput(makeInteractionInput(output));
    const Adjuster::UpdateResult result =
        adjuster.update(time_msec, left_foot, right_foot, walking_data);
    zero_force_plan_submitted =
        zero_force_plan_submitted || result.plan_submitted;
    zero_force_command_active =
        zero_force_command_active ||
        result.generated_planar_command.x() >
            adjuster_parameters.command_deadband_mps;
    time_msec += kDtMsec;
  }

  ok &= require(
      all_pipeline_outputs_valid,
      "zero-force CRG outputs must remain valid");
  ok &= require(
      all_pipeline_outputs_finite,
      "zero-force CRG outputs must remain finite");
  ok &= require(
      !zero_force_command_active,
      "zero force must not create an active forward gait command");
  ok &= require(
      !zero_force_plan_submitted && walking_data.footstep_plan.size() == 1,
      "zero force must not submit or mutate the Standing plan");

  int64_t first_active_time_msec = -1;
  int64_t submission_time_msec = -1;
  Adjuster::UpdateResult submission_result;
  bool submitted_before_dwell = false;

  for (int sample = 0;
       sample < kForceSamplesLimit && submission_time_msec < 0;
       ++sample) {
    const Generator::Output output =
        generator.update(makeGeneratorInput(8.0, 8.0));
    all_pipeline_outputs_valid =
        all_pipeline_outputs_valid && output.valid;
    all_pipeline_outputs_finite =
        all_pipeline_outputs_finite && outputIsFinite(output);

    adjuster.setHandInteractionInput(makeInteractionInput(output));
    const Adjuster::UpdateResult result =
        adjuster.update(time_msec, left_foot, right_foot, walking_data);

    const bool command_active =
        result.generated_planar_command.x() >
        adjuster_parameters.command_deadband_mps;
    if (command_active && first_active_time_msec < 0) {
      first_active_time_msec = time_msec;
    }
    if (result.plan_submitted) {
      submission_time_msec = time_msec;
      submission_result = result;
      if (first_active_time_msec < 0 ||
          submission_time_msec - first_active_time_msec <
              adjuster_parameters.interaction_activation_dwell_msec) {
        submitted_before_dwell = true;
      }
    }
    time_msec += kDtMsec;
  }

  ok &= require(
      all_pipeline_outputs_valid,
      "the zero/constant-force CRG outputs must all be valid");
  ok &= require(
      all_pipeline_outputs_finite,
      "the zero/constant-force CRG outputs must all be finite");
  ok &= require(
      first_active_time_msec >= 0,
      "the +8 N common force must eventually activate the gait command");
  ok &= require(
      submission_time_msec >= 0,
      "the +8 N common force must eventually submit a plan");
  ok &= require(
      !submitted_before_dwell &&
          submission_time_msec - first_active_time_msec >= 250,
      "the plan must not be submitted until at least 250 ms after activation");
  ok &= require(
      submission_result.interaction_dwell_satisfied,
      "a submitted hand-interaction plan must report a satisfied dwell");
  ok &= require(
      submission_result.generated_planar_command.y() == 0.0 &&
          submission_result.generated_planar_command.z() == 0.0,
      "the common-force execution command must keep lateral/yaw exactly zero");
  ok &= require(
      submission_result.plan_size == 8 &&
          walking_data.footstep_plan.size() == 8,
      "the constant-force pipeline must finish with the expected 8 phases");
  ok &= require(
      walking_data.footstep_plan.back().getWalkingState() ==
          labrob::WalkingState::Standing,
      "the submitted pipeline plan must end in Standing");

  // Exercise the full configured force/input envelope independently of the
  // gait dwell, which intentionally stops the preceding loop as soon as a
  // plan is submitted. At 200 N/m, 8 N must settle to 40 mm without clipping
  // against the relaxed 50 mm CRG/adjuster safety bound.
  Generator high_force_generator(makeGeneratorParameters());
  high_force_generator.reset();
  Generator::Output high_force_output;
  bool high_force_outputs_valid = true;
  bool high_force_outputs_finite = true;
  for (int sample = 0; sample < kForceSamplesLimit; ++sample) {
    high_force_output =
        high_force_generator.update(makeGeneratorInput(8.0, 8.0));
    high_force_outputs_valid =
        high_force_outputs_valid && high_force_output.valid;
    high_force_outputs_finite =
        high_force_outputs_finite && outputIsFinite(high_force_output);
  }
  constexpr double kHighForceSteadyDisplacementM = 0.040;
  constexpr double kHighForceSteadyToleranceM = 1.0e-4;
  ok &= require(
      high_force_outputs_valid && high_force_outputs_finite,
      "steady +8 N/hand CRG outputs must remain valid and finite");
  ok &= require(
      std::abs(
          high_force_output.delta_xc_left_filtered.x() -
          kHighForceSteadyDisplacementM) <
              kHighForceSteadyToleranceM &&
          std::abs(
              high_force_output.delta_xc_right_filtered.x() -
              kHighForceSteadyDisplacementM) <
              kHighForceSteadyToleranceM,
      "steady +8 N/hand must map to 40 mm common forward displacement");
  ok &= require(
      high_force_output.delta_xc_left_filtered.tail<5>().norm() <
              kTolerance &&
          high_force_output.delta_xc_right_filtered.tail<5>().norm() <
              kTolerance,
      "steady +8 N/hand must not create lateral, vertical, or rotational "
      "CRG displacement");

  Generator yaw_generator(makeGeneratorParameters());
  yaw_generator.reset();
  Adjuster yaw_adjuster(adjuster_parameters);
  labrob::WalkingData yaw_walking_data =
      makeStandingData(left_foot, right_foot);

  bool yaw_outputs_valid = true;
  bool yaw_outputs_finite = true;
  bool yaw_execution_z_is_exactly_zero = true;
  bool right_displacement_is_larger = false;
  bool positive_yaw_observed = false;
  double last_yaw_error_rad = 0.0;

  time_msec = 0;
  for (int sample = 0; sample < kZeroForceSamples; ++sample) {
    const Generator::Output output =
        yaw_generator.update(makeGeneratorInput(2.0, 3.0));
    yaw_outputs_valid = yaw_outputs_valid && output.valid;
    yaw_outputs_finite =
        yaw_outputs_finite && outputIsFinite(output);
    right_displacement_is_larger =
        right_displacement_is_larger ||
        output.delta_xc_right_filtered.x() >
            output.delta_xc_left_filtered.x();

    yaw_adjuster.setHandInteractionInput(
        makeInteractionInput(output, true));
    const Adjuster::UpdateResult result = yaw_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        yaw_walking_data);
    yaw_execution_z_is_exactly_zero =
        yaw_execution_z_is_exactly_zero &&
        result.generated_planar_command.z() == 0.0;
    last_yaw_error_rad = result.cooperative_yaw_error_rad;
    positive_yaw_observed =
        positive_yaw_observed ||
        result.cooperative_yaw_error_rad > 1.0e-8;
    time_msec += kDtMsec;
  }

  ok &= require(
      yaw_outputs_valid && yaw_outputs_finite,
      "unequal-force CRG outputs must remain valid and finite");
  ok &= require(
      right_displacement_is_larger,
      "the 3 N right-hand input must displace farther than the 2 N left hand");
  ok &= require(
      positive_yaw_observed && last_yaw_error_rad > 0.0,
      "right-greater forward interaction must produce positive yaw intent");
  ok &= require(
      yaw_execution_z_is_exactly_zero,
      "yaw intent must remain diagnostic: executable command z must be zero");

  if (!ok) {
    return EXIT_FAILURE;
  }

  std::cout
      << "PASS: CRG filtered pre-allocation motion drove the guarded "
      << "one-shot gait pipeline. first_active_ms="
      << first_active_time_msec
      << ", submitted_ms=" << submission_time_msec
      << ", dwell_ms="
      << submission_time_msec - first_active_time_msec
      << ", phases=" << walking_data.footstep_plan.size()
      << ", unequal_force_yaw_rad=" << last_yaw_error_rad
      << ", executable_omega_z=0."
      << std::endl;
  return EXIT_SUCCESS;
}
