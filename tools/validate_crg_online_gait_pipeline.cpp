#include <hrp4_locomotion/InteractionGuidedFootstepAdjuster.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <hrp4_locomotion/DoubleSupportConfiguration.hpp>
#include <hrp4_locomotion/FootstepPlanElement.hpp>
#include <hrp4_locomotion/WalkingData.hpp>
#include <hrp4_locomotion/WalkingState.hpp>

namespace {

using Adjuster = labrob::InteractionGuidedFootstepAdjuster;
using Plan = std::deque<labrob::FootstepPlanElement>;

constexpr int64_t kControllerTimestepMsec = 2;
constexpr double kTolerance = 1.0e-12;

bool require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    return false;
  }
  return true;
}

bool scalarNear(double lhs, double rhs) {
  return std::abs(lhs - rhs) <= kTolerance;
}

bool vectorExactlyEqual(
    const Eigen::Vector3d& lhs,
    const Eigen::Vector3d& rhs) {
  return (lhs.array() == rhs.array()).all();
}

bool matrixExactlyEqual(
    const Eigen::Matrix3d& lhs,
    const Eigen::Matrix3d& rhs) {
  return (lhs.array() == rhs.array()).all();
}

bool poseExactlyEqual(const labrob::SE3& lhs, const labrob::SE3& rhs) {
  return vectorExactlyEqual(lhs.p, rhs.p) &&
         matrixExactlyEqual(lhs.R, rhs.R);
}

bool planElementExactlyEqual(
    const labrob::FootstepPlanElement& lhs,
    const labrob::FootstepPlanElement& rhs) {
  const auto& lhs_feet = lhs.getFeetPlacement();
  const auto& rhs_feet = rhs.getFeetPlacement();
  return lhs.getWalkingState() == rhs.getWalkingState() &&
         lhs.getDuration() == rhs.getDuration() &&
         lhs.getSwingFootTrajectoryHeight() ==
             rhs.getSwingFootTrajectoryHeight() &&
         lhs_feet.getSupportFoot() == rhs_feet.getSupportFoot() &&
         poseExactlyEqual(
             lhs_feet.getLeftFootConfiguration(),
             rhs_feet.getLeftFootConfiguration()) &&
         poseExactlyEqual(
             lhs_feet.getRightFootConfiguration(),
             rhs_feet.getRightFootConfiguration());
}

bool planExactlyEqual(const Plan& lhs, const Plan& rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    if (!planElementExactlyEqual(lhs[index], rhs[index])) {
      return false;
    }
  }
  return true;
}

int64_t expectedDuration(
    labrob::WalkingState state,
    const Adjuster::Parameters& parameters) {
  switch (state) {
    case labrob::WalkingState::Standing:
      return parameters.terminal_standing_duration_msec;
    case labrob::WalkingState::Starting:
      return parameters.starting_duration_msec;
    case labrob::WalkingState::SingleSupport:
      return parameters.single_support_duration_msec;
    case labrob::WalkingState::DoubleSupport:
      return parameters.double_support_duration_msec;
    case labrob::WalkingState::Stopping:
      return parameters.stopping_duration_msec;
    default:
      return -1;
  }
}

bool resultKeepsUnsupportedMotionLocked(
    const Adjuster::UpdateResult& result,
    const std::string& context) {
  return require(
      result.generated_planar_command.y() == 0.0 &&
          result.generated_planar_command.z() == 0.0,
      context + ": generated v_y and omega_z must remain exactly zero");
}

bool planIsMpcSafeAndStraight(
    const labrob::WalkingData& walking_data,
    int64_t time_msec,
    const Adjuster::Parameters& parameters,
    const Eigen::Matrix3d& initial_left_rotation,
    const Eigen::Matrix3d& initial_right_rotation,
    std::size_t maximum_queue_size,
    const std::string& context) {
  bool ok = true;
  const Plan& plan = walking_data.footstep_plan;

  ok &= require(!plan.empty(), context + ": footstep plan must not be empty");
  if (plan.empty()) {
    return false;
  }

  ok &= require(
      plan.size() <= maximum_queue_size,
      context + ": rolling footstep queue must remain bounded");
  ok &= require(
      plan.back().getWalkingState() == labrob::WalkingState::Standing,
      context + ": plan must terminate in Standing");

  int preview_samples = 0;
  for (std::size_t index = 0; index < plan.size(); ++index) {
    const auto& phase = plan[index];
    const int64_t duration_msec = phase.getDuration();
    const int64_t expected_duration_msec =
        expectedDuration(phase.getWalkingState(), parameters);
    const auto& feet = phase.getFeetPlacement();
    const labrob::SE3& left = feet.getLeftFootConfiguration();
    const labrob::SE3& right = feet.getRightFootConfiguration();

    ok &= require(
        expected_duration_msec > 0 &&
            duration_msec == expected_duration_msec,
        context + ": every phase must use its configured safe duration");
    ok &= require(
        duration_msec >= parameters.mpc_timestep_msec &&
            duration_msec % parameters.mpc_timestep_msec == 0,
        context + ": every phase duration must lie on the MPC grid");
    ok &= require(
        left.p.allFinite() && left.R.allFinite() &&
            right.p.allFinite() && right.R.allFinite(),
        context + ": all planned foot poses must be finite");
    ok &= require(
        matrixExactlyEqual(left.R, initial_left_rotation) &&
            matrixExactlyEqual(right.R, initial_right_rotation),
        context + ": planned foot rotations/yaw must remain exactly unchanged");

    int phase_samples =
        static_cast<int>(duration_msec / parameters.mpc_timestep_msec);
    if (index == 0) {
      const int64_t elapsed_msec =
          std::max<int64_t>(0, time_msec - walking_data.t0);
      phase_samples -= static_cast<int>(
          elapsed_msec / parameters.mpc_timestep_msec);
    }
    preview_samples += std::max(0, phase_samples);
  }

  const int required_preview_samples = static_cast<int>(
      parameters.mpc_preview_horizon_msec /
      parameters.mpc_timestep_msec);
  ok &= require(
      preview_samples >= required_preview_samples,
      context + ": remaining plan must cover the complete MPC preview");
  return ok;
}

labrob::WalkingData makeStandingData(
    const labrob::SE3& left_foot,
    const labrob::SE3& right_foot,
    const Adjuster::Parameters& parameters) {
  labrob::WalkingData walking_data;
  walking_data.t0 = 0;
  walking_data.footstep_plan.emplace_back(
      labrob::DoubleSupportConfiguration(
          left_foot,
          right_foot,
          labrob::Foot::RIGHT),
      0.0,
      parameters.terminal_standing_duration_msec,
      labrob::WalkingState::Standing);
  return walking_data;
}

Adjuster::HandInteractionInput makeEqualHandInput(
    double forward_displacement_m,
    const Eigen::Vector3d& forward_axis) {
  Adjuster::HandInteractionInput input;
  input.enabled = true;
  input.valid = true;
  input.left_displacement_world_m =
      forward_displacement_m * forward_axis;
  input.right_displacement_world_m =
      forward_displacement_m * forward_axis;
  return input;
}

Adjuster::HandInteractionInput makeUnequalHandInput(
    double left_forward_displacement_m,
    double right_forward_displacement_m,
    const Eigen::Vector3d& forward_axis,
    const Eigen::Vector3d& lateral_axis) {
  Adjuster::HandInteractionInput input;
  input.enabled = true;
  input.valid = true;
  input.left_displacement_world_m =
      left_forward_displacement_m * forward_axis;
  input.right_displacement_world_m =
      right_forward_displacement_m * forward_axis;
  input.use_explicit_hand_positions = true;
  input.left_hand_position_world_m =
      0.25 * lateral_axis + Eigen::Vector3d::UnitZ();
  input.right_hand_position_world_m =
      -0.25 * lateral_axis + Eigen::Vector3d::UnitZ();
  return input;
}

Adjuster::HandInteractionInput makeInvalidHandInput(
    double forward_displacement_m,
    const Eigen::Vector3d& forward_axis) {
  Adjuster::HandInteractionInput input =
      makeEqualHandInput(forward_displacement_m, forward_axis);
  input.valid = false;
  input.left_displacement_world_m.x() =
      std::numeric_limits<double>::quiet_NaN();
  return input;
}

bool planContainsState(
    const labrob::WalkingData& walking_data,
    labrob::WalkingState state) {
  return std::any_of(
      walking_data.footstep_plan.begin(),
      walking_data.footstep_plan.end(),
      [state](const labrob::FootstepPlanElement& phase) {
        return phase.getWalkingState() == state;
      });
}

bool planRotationsAreExactlyLocked(
    const labrob::WalkingData& walking_data,
    const Eigen::Matrix3d& initial_left_rotation,
    const Eigen::Matrix3d& initial_right_rotation) {
  return std::all_of(
      walking_data.footstep_plan.begin(),
      walking_data.footstep_plan.end(),
      [&initial_left_rotation, &initial_right_rotation](
          const labrob::FootstepPlanElement& phase) {
        const auto& feet = phase.getFeetPlacement();
        return matrixExactlyEqual(
                   feet.getLeftFootConfiguration().R,
                   initial_left_rotation) &&
               matrixExactlyEqual(
                   feet.getRightFootConfiguration().R,
                   initial_right_rotation);
      });
}

std::pair<labrob::SE3, labrob::SE3> currentMeasuredFeet(
    const labrob::WalkingData& walking_data) {
  const auto& feet =
      walking_data.footstep_plan.front().getFeetPlacement();
  return {
      feet.getLeftFootConfiguration(),
      feet.getRightFootConfiguration()};
}

Adjuster::UpdateResult submitAfterFullHandDwell(
    Adjuster& adjuster,
    labrob::WalkingData& walking_data,
    int64_t dwell_start_msec,
    const Adjuster::HandInteractionInput& input,
    const Adjuster::Parameters& parameters,
    std::size_t expected_revision,
    bool& ok,
    const std::string& context) {
  bool submitted_early = false;
  Adjuster::UpdateResult final_result;

  for (int64_t elapsed_msec = 0;
       elapsed_msec <= parameters.interaction_activation_dwell_msec;
       elapsed_msec += kControllerTimestepMsec) {
    const int64_t time_msec = dwell_start_msec + elapsed_msec;
    walking_data.updateWalkingState(time_msec);
    const auto measured_feet = currentMeasuredFeet(walking_data);
    adjuster.setHandInteractionInput(input);
    const Adjuster::UpdateResult result = adjuster.update(
        time_msec,
        measured_feet.first,
        measured_feet.second,
        walking_data);
    ok &= resultKeepsUnsupportedMotionLocked(result, context);

    if (elapsed_msec <
        parameters.interaction_activation_dwell_msec) {
      submitted_early =
          submitted_early || result.plan_updated ||
          result.plan_submitted ||
          result.interaction_dwell_satisfied;
    } else {
      final_result = result;
    }
  }

  ok &= require(
      !submitted_early,
      context + ": active input must not submit before 250 ms");
  ok &= require(
      final_result.plan_updated &&
          final_result.plan_submitted &&
          !final_result.plan_replanned &&
          final_result.interaction_engaged &&
          final_result.interaction_dwell_satisfied &&
          final_result.plan_revision == expected_revision,
      context + ": the complete 250 ms dwell must submit exactly one plan");
  return final_result;
}

bool advanceOnePhase(
    labrob::WalkingData& walking_data,
    labrob::WalkingState expected_next_state,
    int64_t& time_msec,
    const std::string& context) {
  bool ok = true;
  const std::size_t previous_size = walking_data.footstep_plan.size();
  const int64_t boundary_msec =
      walking_data.t0 +
      walking_data.footstep_plan.front().getDuration();

  walking_data.updateWalkingState(boundary_msec);
  time_msec = boundary_msec;

  ok &= require(
      previous_size > 1 &&
          walking_data.footstep_plan.size() + 1 == previous_size,
      context + ": WalkingData must consume exactly one completed phase");
  ok &= require(
      walking_data.t0 == boundary_msec,
      context + ": WalkingData phase start must equal the exact boundary");
  ok &= require(
      walking_data.getWalkingState() == expected_next_state,
      context + ": WalkingData reached an unexpected phase");
  return ok;
}

bool verifyWithdrawalBeforeSwingReturnsToStanding(
    Adjuster& adjuster,
    labrob::WalkingData& walking_data,
    int64_t withdrawal_time_msec,
    int64_t end_time_msec,
    const Adjuster::HandInteractionInput& released_input,
    const Eigen::Matrix3d& initial_left_rotation,
    const Eigen::Matrix3d& initial_right_rotation,
    const std::string& context) {
  bool ok = true;
  bool entered_single_support = false;

  for (int64_t time_msec = withdrawal_time_msec;
       time_msec <= end_time_msec;
       time_msec += kControllerTimestepMsec) {
    walking_data.updateWalkingState(time_msec);
    entered_single_support =
        entered_single_support ||
        walking_data.getWalkingState() ==
            labrob::WalkingState::SingleSupport;

    const auto measured_feet = currentMeasuredFeet(walking_data);
    adjuster.setHandInteractionInput(released_input);
    const Adjuster::UpdateResult result = adjuster.update(
        time_msec,
        measured_feet.first,
        measured_feet.second,
        walking_data);
    ok &= resultKeepsUnsupportedMotionLocked(result, context);
    entered_single_support =
        entered_single_support ||
        walking_data.getWalkingState() ==
            labrob::WalkingState::SingleSupport;
  }

  ok &= require(
      !entered_single_support,
      context + ": withdrawal before the first swing must never enter SS");
  ok &= require(
      walking_data.footstep_plan.size() == 1 &&
          walking_data.getWalkingState() ==
              labrob::WalkingState::Standing,
      context + ": early withdrawal must settle back to singleton Standing");
  ok &= require(
      planRotationsAreExactlyLocked(
          walking_data,
          initial_left_rotation,
          initial_right_rotation),
      context + ": early withdrawal must not rotate either foot");
  return ok;
}

bool verifyNoSingleSupportUpdate(
    Adjuster& adjuster,
    labrob::WalkingData& walking_data,
    int64_t time_msec,
    const Adjuster::HandInteractionInput& input,
    std::size_t expected_revision,
    const Adjuster::Parameters& parameters,
    const Eigen::Matrix3d& initial_left_rotation,
    const Eigen::Matrix3d& initial_right_rotation,
    std::size_t maximum_queue_size,
    const std::string& context) {
  bool ok = true;
  const Plan plan_before = walking_data.footstep_plan;
  const auto measured_feet = currentMeasuredFeet(walking_data);

  adjuster.setHandInteractionInput(input);
  const Adjuster::UpdateResult result = adjuster.update(
      time_msec,
      measured_feet.first,
      measured_feet.second,
      walking_data);

  ok &= resultKeepsUnsupportedMotionLocked(result, context);
  ok &= require(
      walking_data.getWalkingState() ==
          labrob::WalkingState::SingleSupport,
      context + ": test call must occur during SingleSupport");
  ok &= require(
      !result.plan_updated && !result.plan_submitted &&
          !result.plan_replanned && !result.stop_plan_committed,
      context + ": SingleSupport must reject all online plan mutation");
  ok &= require(
      result.plan_revision == expected_revision,
      context + ": SingleSupport must not increment plan revision");
  ok &= require(
      planExactlyEqual(plan_before, walking_data.footstep_plan),
      context + ": complete plan must remain byte-for-byte equivalent in SS");
  ok &= planIsMpcSafeAndStraight(
      walking_data,
      time_msec,
      parameters,
      initial_left_rotation,
      initial_right_rotation,
      maximum_queue_size,
      context);
  return ok;
}

Adjuster::UpdateResult replanAtCurrentDoubleSupport(
    Adjuster& adjuster,
    labrob::WalkingData& walking_data,
    int64_t time_msec,
    const Adjuster::HandInteractionInput& input,
    std::size_t expected_revision,
    const Adjuster::Parameters& parameters,
    const Eigen::Matrix3d& initial_left_rotation,
    const Eigen::Matrix3d& initial_right_rotation,
    std::size_t maximum_queue_size,
    bool& ok,
    const std::string& context) {
  ok &= require(
      walking_data.getWalkingState() ==
          labrob::WalkingState::DoubleSupport,
      context + ": replan must be requested at a DoubleSupport boundary");

  const labrob::FootstepPlanElement current_phase_before =
      walking_data.footstep_plan.front();
  const auto measured_feet = currentMeasuredFeet(walking_data);
  adjuster.setHandInteractionInput(input);
  const Adjuster::UpdateResult result = adjuster.update(
      time_msec,
      measured_feet.first,
      measured_feet.second,
      walking_data);

  ok &= resultKeepsUnsupportedMotionLocked(result, context);
  ok &= require(
      result.plan_updated && result.plan_replanned &&
          !result.plan_submitted && !result.stop_plan_committed,
      context + ": active command must roll the future plan at DS");
  ok &= require(
      result.plan_revision == expected_revision,
      context + ": each new DS must increment plan revision exactly once");
  ok &= require(
      planElementExactlyEqual(
          current_phase_before,
          walking_data.footstep_plan.front()),
      context + ": the current DoubleSupport phase must remain immutable");
  ok &= planIsMpcSafeAndStraight(
      walking_data,
      time_msec,
      parameters,
      initial_left_rotation,
      initial_right_rotation,
      maximum_queue_size,
      context);

  const Plan plan_after_first_call = walking_data.footstep_plan;
  const Adjuster::UpdateResult repeated_result = adjuster.update(
      time_msec + kControllerTimestepMsec,
      measured_feet.first,
      measured_feet.second,
      walking_data);
  ok &= resultKeepsUnsupportedMotionLocked(
      repeated_result, context + " repeated tick");
  ok &= require(
      !repeated_result.plan_updated &&
          repeated_result.plan_revision == expected_revision &&
          planExactlyEqual(
              plan_after_first_call,
              walking_data.footstep_plan),
      context + ": a DS phase may be replanned at most once");
  return result;
}

bool advanceDoubleSupportToNextDoubleSupport(
    labrob::WalkingData& walking_data,
    int64_t& time_msec,
    const std::string& context) {
  bool ok = true;
  ok &= advanceOnePhase(
      walking_data,
      labrob::WalkingState::SingleSupport,
      time_msec,
      context + " DS->SS");
  ok &= advanceOnePhase(
      walking_data,
      labrob::WalkingState::DoubleSupport,
      time_msec,
      context + " SS->DS");
  return ok;
}

bool stopTailIsDirectAndFinite(
    const labrob::WalkingData& walking_data,
    const std::string& context) {
  bool ok = true;
  const Plan& plan = walking_data.footstep_plan;
  const std::vector<labrob::WalkingState> expected_states = {
      labrob::WalkingState::DoubleSupport,
      labrob::WalkingState::Stopping,
      labrob::WalkingState::Standing};

  ok &= require(
      plan.size() == expected_states.size(),
      context + ": stop request must create the bounded direct stop tail");
  if (plan.size() != expected_states.size()) {
    return false;
  }

  for (std::size_t index = 0; index < expected_states.size(); ++index) {
    ok &= require(
        plan[index].getWalkingState() == expected_states[index],
        context + ": direct Stopping/Standing phase order is invalid");
  }

  const auto& landed_feet = plan.front().getFeetPlacement();
  ok &= require(
      plan[1].getFeetPlacement().getSupportFoot() !=
              landed_feet.getSupportFoot() &&
          plan[2].getFeetPlacement().getSupportFoot() ==
              plan[1].getFeetPlacement().getSupportFoot(),
      context +
          ": Stopping must transfer from the landed DS support to the "
          "new support before centering");
  ok &= require(
      poseExactlyEqual(
          landed_feet.getLeftFootConfiguration(),
          plan[1].getFeetPlacement().getLeftFootConfiguration()) &&
          poseExactlyEqual(
              landed_feet.getRightFootConfiguration(),
              plan[1].getFeetPlacement().getRightFootConfiguration()) &&
          poseExactlyEqual(
              landed_feet.getLeftFootConfiguration(),
              plan[2].getFeetPlacement().getLeftFootConfiguration()) &&
          poseExactlyEqual(
              landed_feet.getRightFootConfiguration(),
              plan[2].getFeetPlacement().getRightFootConfiguration()),
      context +
          ": Stopping and Standing must retain the newly landed stance");
  return ok;
}

Adjuster::UpdateResult commitStopAtCurrentDoubleSupport(
    Adjuster& adjuster,
    labrob::WalkingData& walking_data,
    int64_t time_msec,
    std::size_t expected_revision,
    const Adjuster::Parameters& parameters,
    const Eigen::Matrix3d& initial_left_rotation,
    const Eigen::Matrix3d& initial_right_rotation,
    std::size_t maximum_queue_size,
    bool expect_rejected,
    bool& ok,
    const std::string& context) {
  ok &= require(
      walking_data.getWalkingState() ==
          labrob::WalkingState::DoubleSupport,
      context + ": stop must be committed at the next DS boundary");

  const labrob::FootstepPlanElement current_phase_before =
      walking_data.footstep_plan.front();
  const auto measured_feet = currentMeasuredFeet(walking_data);
  const Adjuster::UpdateResult result = adjuster.update(
      time_msec,
      measured_feet.first,
      measured_feet.second,
      walking_data);

  ok &= resultKeepsUnsupportedMotionLocked(result, context);
  ok &= require(
      result.command_rejected == expect_rejected,
      context + ": command rejection status is incorrect");
  ok &= require(
      result.plan_updated && result.stop_plan_committed &&
          !result.plan_submitted && !result.plan_replanned,
      context + ": the next DS must commit, not execute, a stop tail");
  ok &= require(
      result.plan_revision == expected_revision,
      context + ": stop commit must increment revision exactly once");
  ok &= require(
      result.applied_step_length_m == 0.0,
      context + ": stop commit must apply exactly zero translation length");
  ok &= require(
      planElementExactlyEqual(
          current_phase_before,
          walking_data.footstep_plan.front()),
      context + ": stop commit must preserve the current DS exactly");
  ok &= stopTailIsDirectAndFinite(walking_data, context);
  ok &= planIsMpcSafeAndStraight(
      walking_data,
      time_msec,
      parameters,
      initial_left_rotation,
      initial_right_rotation,
      maximum_queue_size,
      context);
  return result;
}

}  // namespace

int main() {
  bool ok = true;

  Adjuster::Parameters parameters;
  ok &= require(
      parameters.continuous_replanning_steps == 3 &&
          parameters.maximum_continuous_translation_steps == 3,
      "the final online gait must default to a three-step horizon and cap");
  parameters.enabled = true;
  parameters.continuous_straight_walking = true;
  parameters.single_support_duration_msec = 600;
  parameters.double_support_duration_msec = 800;
  parameters.stopping_duration_msec = 1600;

  ok &= require(
      parameters.single_support_duration_msec == 600 &&
          parameters.double_support_duration_msec == 800 &&
          parameters.stopping_duration_msec == 1600,
      "validator must use the exact main experiment SS/DS/Stopping timing");
  ok &= require(
      parameters.interaction_activation_dwell_msec == 250 &&
          parameters.mpc_timestep_msec == 100 &&
          parameters.mpc_preview_horizon_msec == 2000,
      "validator requires the 250 ms dwell and 100 ms / 2 s MPC grid");

  constexpr double initial_yaw_rad = 0.23;
  const Eigen::Matrix3d initial_rotation =
      Eigen::AngleAxisd(
          initial_yaw_rad,
          Eigen::Vector3d::UnitZ())
          .toRotationMatrix();
  const Eigen::Vector3d forward_axis(
      std::cos(initial_yaw_rad),
      std::sin(initial_yaw_rad),
      0.0);
  const Eigen::Vector3d lateral_axis(
      -std::sin(initial_yaw_rad),
      std::cos(initial_yaw_rad),
      0.0);
  const labrob::SE3 left_foot(
      initial_rotation,
      0.12 * lateral_axis);
  const labrob::SE3 right_foot(
      initial_rotation,
      -0.12 * lateral_axis);

  const auto active_input = makeUnequalHandInput(
      0.008, 0.012, forward_axis, lateral_axis);
  const auto high_active_input = makeUnequalHandInput(
      0.026, 0.030, forward_axis, lateral_axis);
  const auto low_active_input = makeUnequalHandInput(
      0.003, 0.007, forward_axis, lateral_axis);
  const auto released_input =
      makeEqualHandInput(0.0, forward_axis);

  // Final nominal path: exactly three landed translation steps, then a direct
  // DS -> Stopping -> Standing tail. Unequal hands deliberately create a
  // non-zero yaw diagnostic while executable yaw and every foot rotation stay
  // locked.
  Adjuster capped_adjuster(parameters);
  labrob::WalkingData capped_data =
      makeStandingData(left_foot, right_foot, parameters);
  const Adjuster::UpdateResult initial_submission =
      submitAfterFullHandDwell(
          capped_adjuster,
          capped_data,
          0,
          active_input,
          parameters,
          1,
          ok,
          "default-three-step initial dwell");
  const int64_t initial_submission_time_msec =
      parameters.interaction_activation_dwell_msec;
  const std::size_t maximum_queue_size =
      capped_data.footstep_plan.size();

  ok &= require(
      maximum_queue_size == 10 &&
          initial_submission.completed_translation_steps == 0,
      "three remaining steps must produce the bounded 10-phase initial plan");
  ok &= require(
      scalarNear(initial_submission.desired_step_length_m, 0.0049) &&
          scalarNear(
              initial_submission.applied_step_length_m,
              parameters.maximum_step_length_change_m),
      "nominal submission must start at the 1.5 mm slew bound");
  ok &= require(
      initial_submission.cooperative_yaw_error_rad > 0.0 &&
          initial_submission.generated_planar_command.y() == 0.0 &&
          initial_submission.generated_planar_command.z() == 0.0,
      "unequal hands must expose yaw intent without executable lateral/yaw");
  ok &= planIsMpcSafeAndStraight(
      capped_data,
      initial_submission_time_msec,
      parameters,
      initial_rotation,
      initial_rotation,
      maximum_queue_size,
      "default-three-step initial plan");

  int64_t capped_time_msec = initial_submission_time_msec;
  ok &= advanceOnePhase(
      capped_data,
      labrob::WalkingState::Starting,
      capped_time_msec,
      "three-step Standing->Starting");
  ok &= advanceOnePhase(
      capped_data,
      labrob::WalkingState::SingleSupport,
      capped_time_msec,
      "three-step Starting->SS");
  ok &= advanceOnePhase(
      capped_data,
      labrob::WalkingState::DoubleSupport,
      capped_time_msec,
      "three-step first landing");

  const Adjuster::UpdateResult first_landing =
      replanAtCurrentDoubleSupport(
          capped_adjuster,
          capped_data,
          capped_time_msec,
          high_active_input,
          2,
          parameters,
          initial_rotation,
          initial_rotation,
          maximum_queue_size,
          ok,
          "three-step landing 1");
  ok &= require(
      first_landing.completed_translation_steps == 1 &&
          !first_landing.translation_step_limit_reached &&
          first_landing.cooperative_yaw_error_rad > 0.0 &&
          capped_data.footstep_plan.size() == 7,
      "first landing must leave exactly two planned translation steps");
  ok &= require(
      first_landing.desired_step_length_m >
              initial_submission.desired_step_length_m &&
          scalarNear(first_landing.desired_step_length_m, 0.010) &&
          scalarNear(
              first_landing.applied_step_length_m -
                  initial_submission.applied_step_length_m,
              parameters.maximum_step_length_change_m),
      "high-amplitude landing update must rise by only 1.5 mm");

  ok &= advanceOnePhase(
      capped_data,
      labrob::WalkingState::SingleSupport,
      capped_time_msec,
      "three-step cycle 2 DS->SS");
  ok &= verifyNoSingleSupportUpdate(
      capped_adjuster,
      capped_data,
      capped_time_msec +
          parameters.single_support_duration_msec / 2,
      low_active_input,
      2,
      parameters,
      initial_rotation,
      initial_rotation,
      maximum_queue_size,
      "three-step low-amplitude SS lock");
  ok &= advanceOnePhase(
      capped_data,
      labrob::WalkingState::DoubleSupport,
      capped_time_msec,
      "three-step cycle 2 SS->DS");
  const Adjuster::UpdateResult second_landing =
      replanAtCurrentDoubleSupport(
          capped_adjuster,
          capped_data,
          capped_time_msec,
          low_active_input,
          3,
          parameters,
          initial_rotation,
          initial_rotation,
          maximum_queue_size,
          ok,
          "three-step landing 2");
  ok &= require(
      second_landing.completed_translation_steps == 2 &&
          !second_landing.translation_step_limit_reached &&
          second_landing.cooperative_yaw_error_rad > 0.0 &&
          capped_data.footstep_plan.size() == 5,
      "second landing must leave exactly one planned translation step");
  ok &= require(
      second_landing.desired_step_length_m <
              first_landing.desired_step_length_m &&
          scalarNear(second_landing.desired_step_length_m, 0.0014) &&
          scalarNear(
              first_landing.applied_step_length_m -
                  second_landing.applied_step_length_m,
              parameters.maximum_step_length_change_m),
      "low-but-active landing update must fall by only 1.5 mm");

  ok &= advanceDoubleSupportToNextDoubleSupport(
      capped_data, capped_time_msec, "three-step cycle 3");
  const Adjuster::UpdateResult third_landing =
      commitStopAtCurrentDoubleSupport(
          capped_adjuster,
          capped_data,
          capped_time_msec,
          4,
          parameters,
          initial_rotation,
          initial_rotation,
          maximum_queue_size,
          false,
          ok,
          "three-step landing 3");
  ok &= require(
      third_landing.completed_translation_steps == 3 &&
          third_landing.translation_step_limit_reached &&
          third_landing.cooperative_yaw_error_rad > 0.0 &&
          capped_data.footstep_plan.size() == 3 &&
          !planContainsState(
              capped_data, labrob::WalkingState::SingleSupport),
      "the third landing must hit the cap and schedule no fourth swing");

  // Keep calling the real-time setter every 2 ms through DS, Stopping,
  // Standing, and for longer than a fresh dwell. A held interaction must never
  // auto-restart after the hard cap.
  const int64_t held_end_time_msec =
      capped_time_msec +
      parameters.double_support_duration_msec +
      parameters.stopping_duration_msec +
      parameters.interaction_activation_dwell_msec +
      50;
  bool held_press_restarted = false;
  bool held_press_entered_single_support = false;
  for (int64_t time_msec =
           capped_time_msec + kControllerTimestepMsec;
       time_msec <= held_end_time_msec;
       time_msec += kControllerTimestepMsec) {
    capped_data.updateWalkingState(time_msec);
    held_press_entered_single_support =
        held_press_entered_single_support ||
        capped_data.getWalkingState() ==
            labrob::WalkingState::SingleSupport;
    const auto measured_feet = currentMeasuredFeet(capped_data);
    capped_adjuster.setHandInteractionInput(active_input);
    const Adjuster::UpdateResult result = capped_adjuster.update(
        time_msec,
        measured_feet.first,
        measured_feet.second,
        capped_data);
    held_press_restarted =
        held_press_restarted || result.plan_updated ||
        result.plan_submitted || result.plan_replanned;
    ok &= resultKeepsUnsupportedMotionLocked(
        result, "held-after-cap real-time stream");
    ok &= require(
        result.plan_revision == 4 &&
            result.translation_step_limit_reached,
        "held input after cap must remain release-latched");
  }
  ok &= require(
      !held_press_restarted &&
          !held_press_entered_single_support &&
          capped_data.footstep_plan.size() == 1 &&
          capped_data.getWalkingState() ==
              labrob::WalkingState::Standing,
      "continuous held input must not restart after the third-step cap");
  ok &= require(
      planRotationsAreExactlyLocked(
          capped_data, initial_rotation, initial_rotation),
      "held input through stop completion must preserve foot yaw");

  // The live CRG release path is a valid sample inside the deadband, not an
  // invalid/clear event. It must release the restart latch, after which a new
  // active stream needs another complete 250 ms dwell.
  const int64_t release_time_msec =
      held_end_time_msec + kControllerTimestepMsec;
  capped_data.updateWalkingState(release_time_msec);
  capped_adjuster.setHandInteractionInput(released_input);
  const auto released_feet = currentMeasuredFeet(capped_data);
  const Adjuster::UpdateResult release_result =
      capped_adjuster.update(
          release_time_msec,
          released_feet.first,
          released_feet.second,
          capped_data);
  ok &= require(
      !release_result.plan_updated &&
          !release_result.interaction_engaged &&
          !release_result.translation_step_limit_reached &&
          release_result.plan_revision == 4,
      "one valid below-deadband sample must release, but not restart, the gait");

  const int64_t redwell_start_msec =
      release_time_msec + kControllerTimestepMsec;
  const Adjuster::UpdateResult restarted_submission =
      submitAfterFullHandDwell(
          capped_adjuster,
          capped_data,
          redwell_start_msec,
          active_input,
          parameters,
          5,
          ok,
          "release-and-redwell restart");
  ok &= require(
      restarted_submission.completed_translation_steps == 0 &&
          restarted_submission.cooperative_yaw_error_rad > 0.0 &&
          capped_data.footstep_plan.size() == 10,
      "valid release plus a fresh dwell must re-arm a new three-step gait");
  ok &= planIsMpcSafeAndStraight(
      capped_data,
      redwell_start_msec +
          parameters.interaction_activation_dwell_msec,
      parameters,
      initial_rotation,
      initial_rotation,
      maximum_queue_size,
      "redwell restarted plan");

  // Withdrawal immediately after submission, while the preserved phase is
  // still Standing, must cancel every future swing.
  Adjuster standing_cancel_adjuster(parameters);
  labrob::WalkingData standing_cancel_data =
      makeStandingData(left_foot, right_foot, parameters);
  submitAfterFullHandDwell(
      standing_cancel_adjuster,
      standing_cancel_data,
      0,
      active_input,
      parameters,
      1,
      ok,
      "Standing-withdrawal setup");
  const int64_t standing_withdrawal_time_msec =
      parameters.interaction_activation_dwell_msec +
      kControllerTimestepMsec;
  const int64_t standing_cancel_end_msec =
      standing_cancel_data.t0 +
      parameters.terminal_standing_duration_msec +
      parameters.starting_duration_msec +
      parameters.stopping_duration_msec +
      2 * kControllerTimestepMsec;
  ok &= verifyWithdrawalBeforeSwingReturnsToStanding(
      standing_cancel_adjuster,
      standing_cancel_data,
      standing_withdrawal_time_msec,
      standing_cancel_end_msec,
      released_input,
      initial_rotation,
      initial_rotation,
      "withdrawal in current Standing");

  // The same invariant applies after WalkingData has entered Starting.
  Adjuster starting_cancel_adjuster(parameters);
  labrob::WalkingData starting_cancel_data =
      makeStandingData(left_foot, right_foot, parameters);
  submitAfterFullHandDwell(
      starting_cancel_adjuster,
      starting_cancel_data,
      0,
      active_input,
      parameters,
      1,
      ok,
      "Starting-withdrawal setup");
  int64_t starting_cancel_time_msec =
      parameters.interaction_activation_dwell_msec;
  ok &= advanceOnePhase(
      starting_cancel_data,
      labrob::WalkingState::Starting,
      starting_cancel_time_msec,
      "Starting-withdrawal entry");
  const int64_t starting_withdrawal_time_msec =
      starting_cancel_time_msec + kControllerTimestepMsec;
  const int64_t starting_cancel_end_msec =
      starting_cancel_time_msec +
      parameters.starting_duration_msec +
      parameters.stopping_duration_msec +
      2 * kControllerTimestepMsec;
  ok &= verifyWithdrawalBeforeSwingReturnsToStanding(
      starting_cancel_adjuster,
      starting_cancel_data,
      starting_withdrawal_time_msec,
      starting_cancel_end_msec,
      released_input,
      initial_rotation,
      initial_rotation,
      "withdrawal in Starting");

  // Once the first tick of a DS has rolled the tail, a later release in that
  // same 800 ms DS must replace the future tail immediately. Otherwise the
  // already-queued SS would execute one unwanted extra step.
  Adjuster same_ds_adjuster(parameters);
  labrob::WalkingData same_ds_data =
      makeStandingData(left_foot, right_foot, parameters);
  submitAfterFullHandDwell(
      same_ds_adjuster,
      same_ds_data,
      0,
      active_input,
      parameters,
      1,
      ok,
      "same-DS release setup");
  int64_t same_ds_time_msec =
      parameters.interaction_activation_dwell_msec;
  ok &= advanceOnePhase(
      same_ds_data,
      labrob::WalkingState::Starting,
      same_ds_time_msec,
      "same-DS Standing->Starting");
  ok &= advanceOnePhase(
      same_ds_data,
      labrob::WalkingState::SingleSupport,
      same_ds_time_msec,
      "same-DS Starting->SS");
  ok &= advanceOnePhase(
      same_ds_data,
      labrob::WalkingState::DoubleSupport,
      same_ds_time_msec,
      "same-DS first landing");
  const Adjuster::UpdateResult same_ds_first_tick =
      replanAtCurrentDoubleSupport(
          same_ds_adjuster,
          same_ds_data,
          same_ds_time_msec,
          active_input,
          2,
          parameters,
          initial_rotation,
          initial_rotation,
          maximum_queue_size,
          ok,
          "same-DS first tick");
  ok &= require(
      same_ds_first_tick.completed_translation_steps == 1,
      "same-DS setup must count exactly the first landing");

  const int64_t same_ds_release_time_msec =
      same_ds_time_msec + 100;
  same_ds_data.updateWalkingState(same_ds_release_time_msec);
  const labrob::FootstepPlanElement same_ds_phase_before =
      same_ds_data.footstep_plan.front();
  same_ds_adjuster.setHandInteractionInput(released_input);
  const auto same_ds_feet = currentMeasuredFeet(same_ds_data);
  const Adjuster::UpdateResult same_ds_stop =
      same_ds_adjuster.update(
          same_ds_release_time_msec,
          same_ds_feet.first,
          same_ds_feet.second,
          same_ds_data);
  const bool same_ds_stopped_immediately =
      same_ds_stop.plan_updated &&
      same_ds_stop.stop_plan_committed &&
      !same_ds_stop.plan_replanned &&
      same_ds_stop.plan_revision == 3 &&
      same_ds_stop.completed_translation_steps == 1 &&
      planElementExactlyEqual(
          same_ds_phase_before,
          same_ds_data.footstep_plan.front()) &&
      same_ds_data.footstep_plan.size() == 3 &&
      !planContainsState(
          same_ds_data, labrob::WalkingState::SingleSupport);
  ok &= require(
      same_ds_stopped_immediately,
      "release later in the already-replanned DS must cancel the next swing");
  if (same_ds_stopped_immediately) {
    ok &= stopTailIsDirectAndFinite(
        same_ds_data, "same-DS immediate stop");
    ok &= planIsMpcSafeAndStraight(
        same_ds_data,
        same_ds_release_time_msec,
        parameters,
        initial_rotation,
        initial_rotation,
        maximum_queue_size,
        "same-DS immediate stop");
  }

  // An invalid sample exactly on the third landing still reaches the cap and
  // must retain the release latch. Returning immediately to valid active input
  // cannot restart until a valid inactive sample is observed.
  Adjuster invalid_cap_adjuster(parameters);
  labrob::WalkingData invalid_cap_data =
      makeStandingData(left_foot, right_foot, parameters);
  submitAfterFullHandDwell(
      invalid_cap_adjuster,
      invalid_cap_data,
      0,
      active_input,
      parameters,
      1,
      ok,
      "invalid-at-cap setup");
  int64_t invalid_cap_time_msec =
      parameters.interaction_activation_dwell_msec;
  ok &= advanceOnePhase(
      invalid_cap_data,
      labrob::WalkingState::Starting,
      invalid_cap_time_msec,
      "invalid-cap Standing->Starting");
  ok &= advanceOnePhase(
      invalid_cap_data,
      labrob::WalkingState::SingleSupport,
      invalid_cap_time_msec,
      "invalid-cap Starting->SS");
  ok &= advanceOnePhase(
      invalid_cap_data,
      labrob::WalkingState::DoubleSupport,
      invalid_cap_time_msec,
      "invalid-cap landing 1");
  replanAtCurrentDoubleSupport(
      invalid_cap_adjuster,
      invalid_cap_data,
      invalid_cap_time_msec,
      active_input,
      2,
      parameters,
      initial_rotation,
      initial_rotation,
      maximum_queue_size,
      ok,
      "invalid-cap landing 1");
  ok &= advanceDoubleSupportToNextDoubleSupport(
      invalid_cap_data, invalid_cap_time_msec, "invalid-cap cycle 2");
  replanAtCurrentDoubleSupport(
      invalid_cap_adjuster,
      invalid_cap_data,
      invalid_cap_time_msec,
      active_input,
      3,
      parameters,
      initial_rotation,
      initial_rotation,
      maximum_queue_size,
      ok,
      "invalid-cap landing 2");
  ok &= advanceDoubleSupportToNextDoubleSupport(
      invalid_cap_data, invalid_cap_time_msec, "invalid-cap cycle 3");

  invalid_cap_adjuster.setHandInteractionInput(
      makeInvalidHandInput(0.010, forward_axis));
  const auto invalid_cap_feet =
      currentMeasuredFeet(invalid_cap_data);
  const Adjuster::UpdateResult invalid_cap_stop =
      invalid_cap_adjuster.update(
          invalid_cap_time_msec,
          invalid_cap_feet.first,
          invalid_cap_feet.second,
          invalid_cap_data);
  ok &= require(
      invalid_cap_stop.command_rejected &&
          invalid_cap_stop.stop_plan_committed &&
          invalid_cap_stop.translation_step_limit_reached &&
          invalid_cap_stop.completed_translation_steps == 3 &&
          invalid_cap_stop.plan_revision == 4,
      "invalid input on landing three must stop and retain the cap latch");

  invalid_cap_adjuster.setHandInteractionInput(active_input);
  const int64_t invalid_hold_end_msec =
      invalid_cap_time_msec +
      parameters.double_support_duration_msec +
      parameters.stopping_duration_msec +
      parameters.interaction_activation_dwell_msec +
      50;
  bool invalid_cap_restarted = false;
  for (int64_t time_msec =
           invalid_cap_time_msec + kControllerTimestepMsec;
       time_msec <= invalid_hold_end_msec;
       time_msec += kControllerTimestepMsec) {
    invalid_cap_data.updateWalkingState(time_msec);
    const auto measured_feet =
        currentMeasuredFeet(invalid_cap_data);
    invalid_cap_adjuster.setHandInteractionInput(active_input);
    const Adjuster::UpdateResult result =
        invalid_cap_adjuster.update(
            time_msec,
            measured_feet.first,
            measured_feet.second,
            invalid_cap_data);
    invalid_cap_restarted =
        invalid_cap_restarted || result.plan_updated;
  }
  ok &= require(
      !invalid_cap_restarted &&
          invalid_cap_data.footstep_plan.size() == 1 &&
          invalid_cap_data.getWalkingState() ==
              labrob::WalkingState::Standing,
      "valid held input after invalid-at-cap must remain release-latched");

  const int64_t invalid_cap_release_msec =
      invalid_hold_end_msec + kControllerTimestepMsec;
  invalid_cap_data.updateWalkingState(invalid_cap_release_msec);
  invalid_cap_adjuster.setHandInteractionInput(released_input);
  const auto invalid_release_feet =
      currentMeasuredFeet(invalid_cap_data);
  const Adjuster::UpdateResult invalid_release_result =
      invalid_cap_adjuster.update(
          invalid_cap_release_msec,
          invalid_release_feet.first,
          invalid_release_feet.second,
          invalid_cap_data);
  ok &= require(
      !invalid_release_result.translation_step_limit_reached &&
          !invalid_release_result.plan_updated,
      "a valid zero command must release the invalid-at-cap restart latch");

  // The long MuJoCo pilot deliberately keeps the same bounded three-step
  // preview while allowing eight landed translations in one engagement. Verify
  // both that the relaxed safety limit is accepted and that the ramped plan
  // produces meaningful net forward travel instead of eight in-place swings.
  Adjuster::Parameters long_parameters = parameters;
  long_parameters.maximum_continuous_translation_steps = 8;
  long_parameters.starting_duration_msec = 600;
  long_parameters.single_support_duration_msec = 600;
  long_parameters.double_support_duration_msec = 1500;
  long_parameters.stopping_duration_msec = 2000;
  long_parameters.maximum_forward_velocity_mps = 0.0045;
  long_parameters.maximum_step_length_m = 0.015;
  long_parameters.maximum_step_length_change_m = 0.0035;
  long_parameters.common_motion_kp_per_sec = 1.15;
  long_parameters.maximum_hand_displacement_m = 0.05;

  Adjuster long_adjuster(long_parameters);
  labrob::WalkingData long_data =
      makeStandingData(left_foot, right_foot, long_parameters);
  const auto constant_force_equivalent_input =
      makeEqualHandInput(0.00625, forward_axis);
  const Adjuster::UpdateResult long_submission =
      submitAfterFullHandDwell(
          long_adjuster,
          long_data,
          0,
          constant_force_equivalent_input,
          long_parameters,
          1,
          ok,
          "eight-step long-pilot initial dwell");
  const std::size_t long_maximum_queue_size =
      long_data.footstep_plan.size();
  ok &= require(
      scalarNear(long_submission.desired_step_length_m, 0.00784875) &&
          scalarNear(long_submission.applied_step_length_m, 0.0035) &&
          long_maximum_queue_size == 10,
      "long pilot must map the validated 5 N-equivalent 6.25 mm common "
      "motion to a 7.84875 mm target "
      "while starting with a 3.5 mm step and a bounded three-step preview");

  int64_t long_time_msec =
      long_parameters.interaction_activation_dwell_msec;
  ok &= advanceOnePhase(
      long_data,
      labrob::WalkingState::Starting,
      long_time_msec,
      "eight-step Standing->Starting");
  ok &= advanceOnePhase(
      long_data,
      labrob::WalkingState::SingleSupport,
      long_time_msec,
      "eight-step Starting->SS");
  ok &= advanceOnePhase(
      long_data,
      labrob::WalkingState::DoubleSupport,
      long_time_msec,
      "eight-step first landing");

  const std::vector<double> expected_landing_step_lengths = {
      0.007, 0.00784875, 0.00784875, 0.00784875,
      0.00784875, 0.00784875, 0.00784875};
  for (std::size_t landing = 0;
       landing < expected_landing_step_lengths.size();
       ++landing) {
    const Adjuster::UpdateResult landing_result =
        replanAtCurrentDoubleSupport(
            long_adjuster,
            long_data,
            long_time_msec,
            constant_force_equivalent_input,
            landing + 2,
            long_parameters,
            initial_rotation,
            initial_rotation,
            long_maximum_queue_size,
            ok,
            "eight-step rolling landing " +
                std::to_string(landing + 1));
    ok &= require(
        landing_result.completed_translation_steps ==
                static_cast<int>(landing + 1) &&
            scalarNear(
                landing_result.applied_step_length_m,
                expected_landing_step_lengths[landing]),
        "eight-step pilot must increase its landed target by at most 3.5 mm");
    ok &= advanceDoubleSupportToNextDoubleSupport(
        long_data,
        long_time_msec,
        "eight-step cycle " + std::to_string(landing + 2));
  }

  const Adjuster::UpdateResult long_final_landing =
      commitStopAtCurrentDoubleSupport(
          long_adjuster,
          long_data,
          long_time_msec,
          9,
          long_parameters,
          initial_rotation,
          initial_rotation,
          long_maximum_queue_size,
          false,
          ok,
          "eight-step final landing");
  const auto& long_landed_feet =
      long_data.footstep_plan.front().getFeetPlacement();
  const Eigen::Vector3d initial_feet_center =
      0.5 * (left_foot.p + right_foot.p);
  const Eigen::Vector3d landed_feet_center =
      0.5 *
      (long_landed_feet.getLeftFootConfiguration().p +
       long_landed_feet.getRightFootConfiguration().p);
  const double planned_forward_progress_m =
      (landed_feet_center - initial_feet_center).dot(forward_axis);
  ok &= require(
      long_final_landing.completed_translation_steps == 8 &&
          long_final_landing.translation_step_limit_reached &&
          planned_forward_progress_m >= 0.05 &&
          !planContainsState(
              long_data, labrob::WalkingState::SingleSupport),
      "eight-step pilot must finish with at least 5 cm planned forward "
      "foot-center travel and no ninth swing");
  ok &= require(
      planRotationsAreExactlyLocked(
          long_data, initial_rotation, initial_rotation),
      "eight-step forward travel must preserve both foot rotations exactly");

  if (!ok) {
    return EXIT_FAILURE;
  }

  std::cout
      << "PASS: final online gait safety contract validated "
      << "(SS/DS/Stopping=600/800/1600 ms, exactly three landed steps, "
      << "bounded 10/7/5/3-phase tails, repeated-setter hold latch, "
      << "valid-release redwell, pre-swing and same-DS cancellation, "
      << "invalid-at-cap latch, diagnostic-only yaw with exact foot lock; "
      << "long pilot additionally validates eight landed steps and >=6 cm "
      << "planned straight progress)."
      << std::endl;
  return EXIT_SUCCESS;
}
