#include <hrp4_locomotion/InteractionGuidedFootstepAdjuster.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Core>
#include <Eigen/Geometry>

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

labrob::WalkingData makeStandingData(
    const labrob::SE3& left_foot,
    const labrob::SE3& right_foot,
    int64_t start_time_msec = 0) {
  labrob::WalkingData data;
  data.t0 = start_time_msec;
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

labrob::InteractionGuidedFootstepAdjuster::HandInteractionInput
makeHandInteractionInput(
    const Eigen::Vector3d& left_displacement_world_m,
    const Eigen::Vector3d& right_displacement_world_m) {
  labrob::InteractionGuidedFootstepAdjuster::HandInteractionInput input;
  input.enabled = true;
  input.valid = true;
  input.left_displacement_world_m = left_displacement_world_m;
  input.right_displacement_world_m = right_displacement_world_m;
  return input;
}

bool isOriginalStandingPlan(
    const labrob::WalkingData& data,
    int64_t expected_t0,
    const labrob::SE3& left_foot,
    const labrob::SE3& right_foot) {
  if (data.t0 != expected_t0 || data.footstep_plan.size() != 1) {
    return false;
  }

  const auto& element = data.footstep_plan.front();
  const auto& feet = element.getFeetPlacement();
  return element.getWalkingState() == labrob::WalkingState::Standing &&
         element.getDuration() == 2000 &&
         feet.getLeftFootConfiguration().p.isApprox(left_foot.p, 1.0e-12) &&
         feet.getLeftFootConfiguration().R.isApprox(left_foot.R, 1.0e-12) &&
         feet.getRightFootConfiguration().p.isApprox(
             right_foot.p, 1.0e-12) &&
         feet.getRightFootConfiguration().R.isApprox(
             right_foot.R, 1.0e-12);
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

  labrob::WalkingData walking_data;
  walking_data.t0 = 2000;
  walking_data.footstep_plan.emplace_back(
      labrob::DoubleSupportConfiguration(
          left_foot,
          right_foot,
          labrob::Foot::RIGHT),
      0.0,
      2000,
      labrob::WalkingState::Standing);

  labrob::InteractionGuidedFootstepAdjuster::Parameters parameters;
  parameters.enabled = true;

  for (const bool allow_reverse : {false, true}) {
    auto gait = parameters;
    gait.continuous_straight_walking = true;
    gait.allow_backward_steps = allow_reverse;
    gait.yaw_gate.enabled = true;
    labrob::InteractionGuidedFootstepAdjuster planner(gait);
    auto reverse_data = makeStandingData(left_foot, right_foot, 2000);
    planner.setPrescribedPlanarCommand(Eigen::Vector3d(-0.01, 0.0, 0.003));
    const auto plan = planner.update(2000, left_foot, right_foot, reverse_data);
    ok &= require(allow_reverse ? plan.plan_submitted : plan.command_rejected,
                  "backward gait must require explicit opt-in");
    if (allow_reverse) {
      const auto& landing = reverse_data.footstep_plan.back().getFeetPlacement();
      ok &= require(plan.applied_step_length_m < 0 && plan.applied_yaw_step_rad > 0 &&
                    landing.getLeftFootConfiguration().p.x() < 0 &&
                    landing.getRightFootConfiguration().p.x() < 0,
                    "both feet must advance backwards while preserving positive yaw");
    }
  }

  // Alternating feet on the right and left robots must imply the same world
  // payload center at every new station, including on the opposite bend.
  for (const double sign : {-1., 1.}) {
    auto gait = parameters;
    gait.allow_backward_steps = true;
    gait.continuous_straight_walking = true;
    gait.yaw_gate.enabled = true;
    gait.payload_forward_offset_m = .52;
    gait.fixed_transport_stance_width_m = .24;
    gait.maximum_yaw_step_rad = .05;
    gait.maximum_yaw_step_change_rad = .04;
    gait.maximum_cumulative_yaw_rad = .60;
    gait.maximum_continuous_translation_steps = 12;
    auto follower_plan = makeStandingData(left_foot, right_foot, 2000);
    auto leader_plan = follower_plan;
    gait.initial_support_foot = labrob::Foot::LEFT;
    labrob::InteractionGuidedFootstepAdjuster follower(gait);
    gait.initial_support_foot = labrob::Foot::RIGHT;
    labrob::InteractionGuidedFootstepAdjuster leader(gait);
    follower.setPrescribedPlanarCommand(Eigen::Vector3d(.01, 0, sign * .04));
    leader.setPrescribedPlanarCommand(Eigen::Vector3d(-.01, 0, sign * .04));
    const auto f = follower.update(2000, left_foot, right_foot, follower_plan);
    const auto l = leader.update(2000, left_foot, right_foot, leader_plan);
    ok &= require(f.plan_submitted && l.plan_submitted, "both formation planners must start");
    for (size_t j = 0; j < follower_plan.footstep_plan.size(); ++j) {
      const auto& phase = follower_plan.footstep_plan[j];
      if (phase.getWalkingState() != labrob::WalkingState::DoubleSupport) continue;
      const auto station = [&](const labrob::DoubleSupportConfiguration& feet) {
        const auto& landing = feet.getSwingFootConfiguration();
        const double side = feet.getSupportFoot() == labrob::Foot::LEFT ? -1. : 1.;
        return Eigen::Vector3d(landing.p + landing.R *
            Eigen::Vector3d(gait.payload_forward_offset_m, -side * .12, 0));
      };
      const auto f_station = station(phase.getFeetPlacement());
      const auto l_station = station(leader_plan.footstep_plan[j].getFeetPlacement());
      ok &= require((f_station + l_station - Eigen::Vector3d(1.04, 0, 0)).norm() < 1e-10,
                    "oppositely facing robots must carry the same physical station");
    }
    while (follower_plan.getWalkingState() != labrob::WalkingState::DoubleSupport) {
      follower_plan.t0 += follower_plan.footstep_plan.front().getDuration();
      follower_plan.footstep_plan.pop_front();
    }
    const auto landed = follower_plan.footstep_plan.front().getFeetPlacement();
    follower.setPrescribedPlanarCommand(Eigen::Vector3d::Zero());
    const auto stop = follower.update(follower_plan.t0, landed.getLeftFootConfiguration(),
                                     landed.getRightFootConfiguration(), follower_plan);
    ok &= require(stop.stop_plan_committed && follower_plan.footstep_plan.size() == 2 &&
                  follower_plan.getWalkingState() == labrob::WalkingState::Stopping &&
                  follower_plan.footstep_plan.front().getFeetPlacement().getSupportFoot() == landed.getSupportFoot(),
                  "last landing must transfer from the current support directly to centered standing");
  }

  Eigen::Vector3d center_without_payload = Eigen::Vector3d::Zero();
  for (const double offset : {0.0, 0.52}) {
    auto gait = parameters;
    gait.yaw_gate.enabled = true;
    gait.payload_forward_offset_m = offset;
    labrob::InteractionGuidedFootstepAdjuster planner(gait);
    auto curved = makeStandingData(left_foot, right_foot, 2000);
    planner.setPrescribedPlanarCommand(Eigen::Vector3d(0.01, 0.0, 0.003));
    const auto plan = planner.update(2000, left_foot, right_foot, curved);
    const auto& final = curved.footstep_plan.back().getFeetPlacement();
    const Eigen::Vector3d center = 0.5 * (final.getLeftFootConfiguration().p +
                                         final.getRightFootConfiguration().p);
    const double yaw = plan.applied_yaw_step_rad;
    ok &= require(plan.plan_submitted && yaw > 0, "offset transport must accept bounded yaw");
    if (offset == 0) center_without_payload = center;
    const Eigen::Vector3d origin_shift(1.0 - std::cos(yaw), -std::sin(yaw), 0);
    ok &= require((center - center_without_payload).isApprox(offset * origin_shift, 1e-10),
                  "turning feet must compensate the rotation of the payload lever");
  }

  labrob::InteractionGuidedFootstepAdjuster adjuster(parameters);
  adjuster.setPrescribedPlanarCommand(
      Eigen::Vector3d(0.01, 0.0, 0.0));

  const auto result =
      adjuster.update(2000, left_foot, right_foot, walking_data);

  ok &= require(result.plan_submitted, "valid command must submit a plan");
  ok &= require(!result.command_rejected, "valid command was rejected");
  ok &= require(
      std::abs(result.applied_step_length_m - 0.01) < 1.0e-12,
      "step length must equal velocity times the 1 s landing period");
  ok &= require(
      walking_data.footstep_plan.front().getWalkingState() ==
          labrob::WalkingState::Standing,
      "the current Standing phase must remain locked");
  ok &= require(
      walking_data.footstep_plan[1].getWalkingState() ==
          labrob::WalkingState::Starting,
      "the appended plan must begin with Starting");
  ok &= require(
      walking_data.footstep_plan.back().getWalkingState() ==
          labrob::WalkingState::Standing,
      "the plan must end in Standing");

  int single_support_count = 0;
  int double_support_count = 0;
  for (const auto& element : walking_data.footstep_plan) {
    ok &= require(
        element.getDuration() >= parameters.mpc_timestep_msec,
        "all phases must have non-zero duration");
    ok &= require(
        element.getDuration() % parameters.mpc_timestep_msec == 0,
        "all phases must align with the MPC grid");
    if (element.getWalkingState() == labrob::WalkingState::SingleSupport) {
      ++single_support_count;
    } else if (
        element.getWalkingState() == labrob::WalkingState::DoubleSupport) {
      ++double_support_count;
    }
  }

  ok &= require(
      single_support_count == 2,
      "one translation step requires one additional closing swing");
  ok &= require(
      double_support_count == 2,
      "every swing must be followed by double support");

  const auto& final_feet =
      walking_data.footstep_plan.back().getFeetPlacement();
  ok &= require(
      std::abs(
          final_feet.getLeftFootConfiguration().p.x() - 0.01) <
          1.0e-12,
      "left foot must finish at the final gait center");
  ok &= require(
      std::abs(
          final_feet.getRightFootConfiguration().p.x() - 0.01) <
          1.0e-12,
      "right foot must finish at the final gait center");
  ok &= require(
      final_feet.getLeftFootConfiguration().p.y() >
          final_feet.getRightFootConfiguration().p.y(),
      "left and right feet must not cross");

  const std::size_t submitted_size = walking_data.footstep_plan.size();
  const auto second_result =
      adjuster.update(2002, left_foot, right_foot, walking_data);
  ok &= require(
      !second_result.plan_submitted &&
          walking_data.footstep_plan.size() == submitted_size,
      "the prescribed command must be one-shot");

  labrob::WalkingData unsupported_data;
  unsupported_data.t0 = 0;
  unsupported_data.footstep_plan.emplace_back(
      labrob::DoubleSupportConfiguration(
          left_foot,
          right_foot,
          labrob::Foot::RIGHT),
      0.0,
      2000,
      labrob::WalkingState::Standing);

  labrob::InteractionGuidedFootstepAdjuster unsupported_adjuster(parameters);
  unsupported_adjuster.setPrescribedPlanarCommand(
      Eigen::Vector3d(0.02, 0.01, 0.0));
  const auto unsupported_result = unsupported_adjuster.update(
      0,
      left_foot,
      right_foot,
      unsupported_data);
  ok &= require(
      unsupported_result.command_rejected,
      "phase-1 lateral command must be rejected explicitly");
  ok &= require(
      unsupported_data.footstep_plan.size() == 1,
      "a rejected command must not mutate WalkingData");

  // Regression: when the model's foot x-axes point toward world -x, the
  // heading-frame lateral axis is also reversed. The planner must preserve the
  // measured foot side instead of generating a crossing step.
  const Eigen::Matrix3d reversed_heading =
      Eigen::AngleAxisd(
          M_PI,
          Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const labrob::SE3 reversed_left(
      reversed_heading,
      Eigen::Vector3d(0.0, 0.12, 0.0));
  const labrob::SE3 reversed_right(
      reversed_heading,
      Eigen::Vector3d(0.0, -0.12, 0.0));
  labrob::WalkingData reversed_data;
  reversed_data.t0 = 0;
  reversed_data.footstep_plan.emplace_back(
      labrob::DoubleSupportConfiguration(
          reversed_left,
          reversed_right,
          labrob::Foot::RIGHT),
      0.0,
      2000,
      labrob::WalkingState::Standing);

  labrob::InteractionGuidedFootstepAdjuster reversed_adjuster(parameters);
  reversed_adjuster.setPrescribedPlanarCommand(
      Eigen::Vector3d(0.01, 0.0, 0.0));
  const auto reversed_result = reversed_adjuster.update(
      0,
      reversed_left,
      reversed_right,
      reversed_data);
  ok &= require(
      reversed_result.plan_submitted,
      "reversed-heading stance must still produce a plan");
  for (const auto& element : reversed_data.footstep_plan) {
    ok &= require(
        element.getFeetPlacement().getLeftFootConfiguration().p.y() >
            element.getFeetPlacement().getRightFootConfiguration().p.y(),
        "reversed-heading plan must preserve measured left/right sides");
  }

  // Hand-guided commands are intentionally subject to a 250 ms activation
  // dwell. Direct prescribed commands above remain immediate.
  auto cooperative_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster cooperative_adjuster(parameters);
  cooperative_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.01, 0.0, 0.0),
          Eigen::Vector3d(0.01, 0.0, 0.0)));

  const auto cooperative_start = cooperative_adjuster.update(
      0,
      left_foot,
      right_foot,
      cooperative_data);
  ok &= require(
      cooperative_start.used_hand_interaction &&
          cooperative_start.interaction_diagnostic_ready,
      "the first valid hand sample must expose interaction diagnostics");
  ok &= require(
      cooperative_start.common_displacement_gait_m.isApprox(
          Eigen::Vector3d(0.01, 0.0, 0.0),
          1.0e-12) &&
          cooperative_start.generated_planar_command.isApprox(
              Eigen::Vector3d(0.0035, 0.0, 0.0),
              1.0e-12),
      "equal same-direction hand motion must produce its common motion and mapped command");
  ok &= require(
      cooperative_start.differential_displacement_gait_m.isZero(1.0e-12) &&
          std::abs(cooperative_start.cooperative_yaw_error_rad) < 1.0e-12,
      "equal same-direction hand motion must have zero differential and yaw");
  ok &= require(
      !cooperative_start.plan_submitted &&
          !cooperative_start.interaction_dwell_satisfied &&
          isOriginalStandingPlan(
              cooperative_data,
              0,
              left_foot,
              right_foot),
      "hand motion must not submit a plan at the start of its dwell");

  const auto cooperative_early = cooperative_adjuster.update(
      249,
      left_foot,
      right_foot,
      cooperative_data);
  ok &= require(
      !cooperative_early.plan_submitted &&
          !cooperative_early.interaction_dwell_satisfied &&
          isOriginalStandingPlan(
              cooperative_data,
              0,
              left_foot,
              right_foot),
      "hand motion must not submit before the full 250 ms dwell");

  const auto cooperative_ready = cooperative_adjuster.update(
      250,
      left_foot,
      right_foot,
      cooperative_data);
  ok &= require(
      cooperative_ready.interaction_dwell_satisfied &&
          cooperative_ready.plan_submitted &&
          !cooperative_ready.command_rejected,
      "equal same-direction hand motion must submit after 250 ms");
  ok &= require(
      cooperative_ready.generated_planar_command.isApprox(
          Eigen::Vector3d(0.0035, 0.0, 0.0),
          1.0e-12) &&
          std::abs(cooperative_ready.applied_step_length_m - 0.0035) <
              1.0e-12 &&
          cooperative_data.footstep_plan.size() == 8,
      "cooperative hand motion must generate the locked straight one-step plan");

  // Equal and opposite hand motion is internal/differential motion. It may
  // remain visible diagnostically, but must never activate forward walking.
  auto opposing_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster opposing_adjuster(parameters);
  opposing_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.01, 0.0, 0.0),
          Eigen::Vector3d(-0.01, 0.0, 0.0)));
  const auto opposing_start = opposing_adjuster.update(
      0,
      left_foot,
      right_foot,
      opposing_data);
  const auto opposing_late = opposing_adjuster.update(
      1000,
      left_foot,
      right_foot,
      opposing_data);
  ok &= require(
      opposing_start.common_displacement_gait_m.isZero(1.0e-12) &&
          opposing_start.generated_planar_command.isZero(1.0e-12),
      "equal opposite hand motion must cancel in the common command");
  ok &= require(
      !opposing_start.plan_submitted &&
          !opposing_late.plan_submitted &&
          !opposing_late.interaction_dwell_satisfied &&
          isOriginalStandingPlan(
              opposing_data,
              0,
              left_foot,
              right_foot),
      "equal opposite hand motion must not trigger even after the dwell time");

  // Use explicit nominal hand positions so the yaw diagnostic follows the
  // physical hand baseline rather than a fixed left/right sign convention.
  auto asymmetric_input = makeHandInteractionInput(
      Eigen::Vector3d(0.008, 0.0, 0.0),
      Eigen::Vector3d(0.012, 0.0, 0.0));
  asymmetric_input.use_explicit_hand_positions = true;
  asymmetric_input.left_hand_position_world_m =
      Eigen::Vector3d(0.0, 0.25, 0.0);
  asymmetric_input.right_hand_position_world_m =
      Eigen::Vector3d(0.0, -0.25, 0.0);

  auto asymmetric_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster asymmetric_adjuster(parameters);
  asymmetric_adjuster.setHandInteractionInput(asymmetric_input);
  const auto asymmetric_start = asymmetric_adjuster.update(
      0,
      left_foot,
      right_foot,
      asymmetric_data);
  ok &= require(
      asymmetric_start.common_displacement_gait_m.isApprox(
          Eigen::Vector3d(0.01, 0.0, 0.0),
          1.0e-12) &&
          asymmetric_start.differential_displacement_gait_m.isApprox(
              Eigen::Vector3d(-0.002, 0.0, 0.0),
              1.0e-12),
      "unequal same-direction hand motion must preserve common and differential terms");
  ok &= require(
      std::abs(asymmetric_start.cooperative_yaw_error_rad - 0.008) <
          1.0e-12,
      "the explicit +y/-y hand baseline must produce +0.008 rad yaw");
  ok &= require(
      !asymmetric_start.plan_submitted &&
          asymmetric_start.generated_planar_command.y() == 0.0 &&
          asymmetric_start.generated_planar_command.z() == 0.0,
      "yaw must remain diagnostic-only during the straight-gait safety phase");
  const auto asymmetric_ready = asymmetric_adjuster.update(
      250,
      left_foot,
      right_foot,
      asymmetric_data);
  ok &= require(
      asymmetric_ready.plan_submitted &&
          asymmetric_ready.interaction_dwell_satisfied &&
          asymmetric_ready.generated_planar_command.isApprox(
              Eigen::Vector3d(0.0035, 0.0, 0.0),
              1.0e-12),
      "unequal cooperative motion must still submit only a straight plan");

  auto mirrored_input = asymmetric_input;
  mirrored_input.left_displacement_world_m =
      Eigen::Vector3d(0.012, 0.0, 0.0);
  mirrored_input.right_displacement_world_m =
      Eigen::Vector3d(0.008, 0.0, 0.0);
  auto mirrored_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster mirrored_adjuster(parameters);
  mirrored_adjuster.setHandInteractionInput(mirrored_input);
  const auto mirrored_result = mirrored_adjuster.update(
      0,
      left_foot,
      right_foot,
      mirrored_data);
  ok &= require(
      mirrored_result.common_displacement_gait_m.isApprox(
          asymmetric_start.common_displacement_gait_m,
          1.0e-12) &&
          std::abs(
              mirrored_result.cooperative_yaw_error_rad +
              asymmetric_start.cooperative_yaw_error_rad) <
              1.0e-12,
      "mirroring hand magnitudes must preserve common motion and flip yaw");
  ok &= require(
      mirrored_result.generated_planar_command.isApprox(
          asymmetric_start.generated_planar_command,
          1.0e-12),
      "mirroring the yaw diagnostic must not alter the safe forward command");

  // A simultaneous rigid rotation of the stance, hand baseline, and hand
  // displacements must leave all gait-frame diagnostics and commands intact.
  const Eigen::Matrix3d quarter_turn =
      Eigen::AngleAxisd(
          0.5 * M_PI,
          Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const labrob::SE3 rotated_left(
      quarter_turn,
      quarter_turn * left_foot.p);
  const labrob::SE3 rotated_right(
      quarter_turn,
      quarter_turn * right_foot.p);
  auto rotated_input = asymmetric_input;
  rotated_input.left_displacement_world_m =
      quarter_turn * asymmetric_input.left_displacement_world_m;
  rotated_input.right_displacement_world_m =
      quarter_turn * asymmetric_input.right_displacement_world_m;
  rotated_input.left_hand_position_world_m =
      quarter_turn * asymmetric_input.left_hand_position_world_m;
  rotated_input.right_hand_position_world_m =
      quarter_turn * asymmetric_input.right_hand_position_world_m;

  auto rotated_data = makeStandingData(rotated_left, rotated_right);
  labrob::InteractionGuidedFootstepAdjuster rotated_adjuster(parameters);
  rotated_adjuster.setHandInteractionInput(rotated_input);
  const auto rotated_result = rotated_adjuster.update(
      0,
      rotated_left,
      rotated_right,
      rotated_data);
  ok &= require(
      rotated_result.common_displacement_gait_m.isApprox(
          asymmetric_start.common_displacement_gait_m,
          1.0e-12) &&
          rotated_result.differential_displacement_gait_m.isApprox(
              asymmetric_start.differential_displacement_gait_m,
              1.0e-12) &&
          rotated_result.generated_planar_command.isApprox(
              asymmetric_start.generated_planar_command,
              1.0e-12) &&
          std::abs(
              rotated_result.cooperative_yaw_error_rad -
              asymmetric_start.cooperative_yaw_error_rad) <
              1.0e-12,
      "rotating the complete interaction geometry must preserve gait-frame output");
  ok &= require(
      !rotated_result.plan_submitted &&
          isOriginalStandingPlan(
              rotated_data,
              0,
              rotated_left,
              rotated_right),
      "coordinate rotation must not bypass the hand activation dwell");

  // Pure lateral common motion remains diagnostic-only while phase 1 locks
  // lateral and yaw commands.
  auto lateral_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster lateral_adjuster(parameters);
  lateral_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.0, 0.01, 0.0),
          Eigen::Vector3d(0.0, 0.01, 0.0)));
  const auto lateral_start = lateral_adjuster.update(
      0,
      left_foot,
      right_foot,
      lateral_data);
  const auto lateral_late = lateral_adjuster.update(
      1000,
      left_foot,
      right_foot,
      lateral_data);
  ok &= require(
      lateral_start.common_displacement_gait_m.isApprox(
          Eigen::Vector3d(0.0, 0.01, 0.0),
          1.0e-12) &&
          lateral_start.generated_planar_command.isZero(1.0e-12),
      "lateral common motion must not generate a phase-1 command");
  ok &= require(
      !lateral_late.plan_submitted &&
          !lateral_late.interaction_dwell_satisfied &&
          isOriginalStandingPlan(
              lateral_data,
              0,
              left_foot,
              right_foot),
      "lateral common motion must not submit a plan after waiting");

  // Opposite motion along the hand baseline is a squeeze: it has differential
  // motion but no common translation or infinitesimal yaw.
  auto squeeze_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster squeeze_adjuster(parameters);
  squeeze_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.0, 0.01, 0.0),
          Eigen::Vector3d(0.0, -0.01, 0.0)));
  const auto squeeze_start = squeeze_adjuster.update(
      0,
      left_foot,
      right_foot,
      squeeze_data);
  const auto squeeze_late = squeeze_adjuster.update(
      1000,
      left_foot,
      right_foot,
      squeeze_data);
  ok &= require(
      squeeze_start.common_displacement_gait_m.isZero(1.0e-12) &&
          squeeze_start.differential_displacement_gait_m.isApprox(
              Eigen::Vector3d(0.0, 0.01, 0.0),
              1.0e-12) &&
          std::abs(squeeze_start.cooperative_yaw_error_rad) < 1.0e-12 &&
          squeeze_start.generated_planar_command.isZero(1.0e-12) &&
          !squeeze_late.plan_submitted,
      "pure hand-baseline squeeze must not create translation or yaw");

  // Invalid hand samples fail closed and leave the singleton Standing plan
  // byte-for-byte equivalent in all observable fields.
  auto out_of_range_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster out_of_range_adjuster(parameters);
  out_of_range_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.030001, 0.0, 0.0),
          Eigen::Vector3d(0.01, 0.0, 0.0)));
  const auto out_of_range_result = out_of_range_adjuster.update(
      0,
      left_foot,
      right_foot,
      out_of_range_data);
  ok &= require(
      out_of_range_result.command_rejected &&
          !out_of_range_result.plan_submitted &&
          out_of_range_result.generated_planar_command.isZero(1.0e-12) &&
          isOriginalStandingPlan(
              out_of_range_data,
              0,
              left_foot,
              right_foot),
      "an over-limit hand displacement must reject without plan mutation");

  auto nan_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster nan_adjuster(parameters);
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  nan_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(quiet_nan, 0.0, 0.0),
          Eigen::Vector3d(0.01, 0.0, 0.0)));
  const auto nan_result = nan_adjuster.update(
      0,
      left_foot,
      right_foot,
      nan_data);
  ok &= require(
      nan_result.command_rejected &&
          !nan_result.plan_submitted &&
          nan_result.generated_planar_command.allFinite() &&
          nan_result.generated_planar_command.isZero(1.0e-12) &&
          isOriginalStandingPlan(
              nan_data,
              0,
              left_foot,
              right_foot),
      "a NaN hand displacement must fail closed without plan mutation");

  // An invalid sample must not advance the activation dwell. A later valid
  // stream starts from a clean dwell state and can recover normally.
  nan_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.01, 0.0, 0.0),
          Eigen::Vector3d(0.01, 0.0, 0.0)));
  const auto recovered_start = nan_adjuster.update(
      100,
      left_foot,
      right_foot,
      nan_data);
  const auto recovered_early = nan_adjuster.update(
      349,
      left_foot,
      right_foot,
      nan_data);
  const auto recovered_ready = nan_adjuster.update(
      350,
      left_foot,
      right_foot,
      nan_data);
  ok &= require(
      !recovered_start.plan_submitted &&
          !recovered_early.plan_submitted &&
          recovered_ready.interaction_dwell_satisfied &&
          recovered_ready.plan_submitted,
      "valid input after NaN must restart a full dwell and then recover");

  auto boundary_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster boundary_adjuster(parameters);
  boundary_adjuster.setHandInteractionInput(
      makeHandInteractionInput(
          Eigen::Vector3d(0.03, 0.0, 0.0),
          Eigen::Vector3d(0.03, 0.0, 0.0)));
  const auto boundary_result = boundary_adjuster.update(
      0,
      left_foot,
      right_foot,
      boundary_data);
  ok &= require(
      !boundary_result.command_rejected &&
          boundary_result.generated_planar_command.isApprox(
              Eigen::Vector3d(0.01, 0.0, 0.0),
              1.0e-12) &&
          !boundary_result.plan_submitted,
      "the exact 0.03 m input boundary must remain valid and saturated");

  auto degenerate_baseline_input = makeHandInteractionInput(
      Eigen::Vector3d(0.01, 0.0, 0.0),
      Eigen::Vector3d(0.01, 0.0, 0.0));
  degenerate_baseline_input.use_explicit_hand_positions = true;
  degenerate_baseline_input.left_hand_position_world_m =
      Eigen::Vector3d(0.0, 0.0, 0.0);
  degenerate_baseline_input.right_hand_position_world_m =
      Eigen::Vector3d(0.0, 0.0, 0.2);
  auto degenerate_baseline_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster degenerate_baseline_adjuster(
      parameters);
  degenerate_baseline_adjuster.setHandInteractionInput(
      degenerate_baseline_input);
  const auto degenerate_baseline_result =
      degenerate_baseline_adjuster.update(
          0,
          left_foot,
          right_foot,
          degenerate_baseline_data);
  ok &= require(
      degenerate_baseline_result.command_rejected &&
          isOriginalStandingPlan(
              degenerate_baseline_data,
              0,
              left_foot,
              right_foot),
      "a degenerate planar hand baseline must fail closed");

  // Real-time CRG integration calls setHandInteractionInput every controller
  // cycle. Replacing a still-active sample must not restart the 250 ms dwell.
  const auto dynamic_nominal_input = makeHandInteractionInput(
      Eigen::Vector3d(0.01, 0.0, 0.0),
      Eigen::Vector3d(0.01, 0.0, 0.0));
  auto repeated_setter_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster repeated_setter_adjuster(
      parameters);
  bool repeated_setter_triggered_early = false;
  for (int64_t time_msec = 0;
       time_msec < 250;
       time_msec += 2) {
    repeated_setter_adjuster.setHandInteractionInput(
        dynamic_nominal_input);
    const auto cycle_result = repeated_setter_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        repeated_setter_data);
    repeated_setter_triggered_early =
        repeated_setter_triggered_early ||
        cycle_result.plan_submitted ||
        cycle_result.interaction_dwell_satisfied;
  }
  repeated_setter_adjuster.setHandInteractionInput(
      dynamic_nominal_input);
  const auto repeated_setter_ready = repeated_setter_adjuster.update(
      250,
      left_foot,
      right_foot,
      repeated_setter_data);
  ok &= require(
      !repeated_setter_triggered_early &&
          repeated_setter_ready.plan_submitted &&
          repeated_setter_ready.interaction_dwell_satisfied &&
          repeated_setter_ready.generated_planar_command.isApprox(
              Eigen::Vector3d(0.0035, 0.0, 0.0),
              1.0e-12) &&
          std::abs(
              repeated_setter_ready.applied_step_length_m - 0.0035) <
              1.0e-12,
      "2 ms real-time setter updates must preserve one continuous 250 ms dwell");

  // With the phase-1 one-shot latch set, withdrawing and reapplying the hand
  // command must never append a second plan.
  const std::size_t latched_plan_size =
      repeated_setter_data.footstep_plan.size();
  const Eigen::Vector3d latched_left_position =
      repeated_setter_data.footstep_plan.back()
          .getFeetPlacement()
          .getLeftFootConfiguration()
          .p;
  const Eigen::Vector3d latched_right_position =
      repeated_setter_data.footstep_plan.back()
          .getFeetPlacement()
          .getRightFootConfiguration()
          .p;
  auto zero_hand_input = makeHandInteractionInput(
      Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero());
  repeated_setter_adjuster.setHandInteractionInput(zero_hand_input);
  bool latched_plan_resubmitted =
      repeated_setter_adjuster.update(
          252,
          left_foot,
          right_foot,
          repeated_setter_data)
          .plan_submitted;
  for (int64_t time_msec = 500;
       time_msec <= 800;
       time_msec += 2) {
    repeated_setter_adjuster.setHandInteractionInput(
        dynamic_nominal_input);
    latched_plan_resubmitted =
        latched_plan_resubmitted ||
        repeated_setter_adjuster.update(
            time_msec,
            left_foot,
            right_foot,
            repeated_setter_data)
            .plan_submitted;
  }
  ok &= require(
      !latched_plan_resubmitted &&
          repeated_setter_data.footstep_plan.size() ==
              latched_plan_size &&
          repeated_setter_data.footstep_plan.back()
              .getFeetPlacement()
              .getLeftFootConfiguration()
              .p.isApprox(latched_left_position, 1.0e-12) &&
          repeated_setter_data.footstep_plan.back()
              .getFeetPlacement()
              .getRightFootConfiguration()
              .p.isApprox(latched_right_position, 1.0e-12),
      "one-shot latch must ignore withdrawal and a second sustained command");

  // A force/displacement pulse shorter than the dwell must disappear without
  // leaving a partially armed timer.
  auto short_pulse_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster short_pulse_adjuster(parameters);
  bool short_pulse_submitted = false;
  for (int64_t time_msec = 0;
       time_msec < 250;
       time_msec += 2) {
    short_pulse_adjuster.setHandInteractionInput(dynamic_nominal_input);
    short_pulse_submitted =
        short_pulse_submitted ||
        short_pulse_adjuster.update(
            time_msec,
            left_foot,
            right_foot,
            short_pulse_data)
            .plan_submitted;
  }
  for (int64_t time_msec = 250;
       time_msec <= 600;
       time_msec += 2) {
    short_pulse_adjuster.setHandInteractionInput(zero_hand_input);
    const auto cycle_result = short_pulse_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        short_pulse_data);
    short_pulse_submitted =
        short_pulse_submitted || cycle_result.plan_submitted;
  }
  ok &= require(
      !short_pulse_submitted &&
          isOriginalStandingPlan(
              short_pulse_data,
              0,
              left_foot,
              right_foot),
      "an active pulse shorter than 250 ms must not submit a plan");

  // Disabling a partially dwelled stream cancels it. A later active stream
  // must complete a fresh 250 ms dwell.
  auto redwell_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster redwell_adjuster(parameters);
  for (int64_t time_msec = 0;
       time_msec <= 200;
       time_msec += 2) {
    redwell_adjuster.setHandInteractionInput(dynamic_nominal_input);
    redwell_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        redwell_data);
  }
  auto disabled_hand_input = zero_hand_input;
  disabled_hand_input.enabled = false;
  redwell_adjuster.setHandInteractionInput(disabled_hand_input);
  const auto disabled_mid_dwell = redwell_adjuster.update(
      202,
      left_foot,
      right_foot,
      redwell_data);
  bool redwell_triggered_early = disabled_mid_dwell.plan_submitted;
  for (int64_t time_msec = 204;
       time_msec <= 452;
       time_msec += 2) {
    redwell_adjuster.setHandInteractionInput(dynamic_nominal_input);
    const auto cycle_result = redwell_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        redwell_data);
    redwell_triggered_early =
        redwell_triggered_early ||
        cycle_result.plan_submitted ||
        cycle_result.interaction_dwell_satisfied;
  }
  redwell_adjuster.setHandInteractionInput(dynamic_nominal_input);
  const auto redwell_ready = redwell_adjuster.update(
      454,
      left_foot,
      right_foot,
      redwell_data);
  ok &= require(
      !redwell_triggered_early &&
          redwell_ready.plan_submitted &&
          redwell_ready.interaction_dwell_satisfied,
      "input withdrawal must require a fresh full dwell after reapplication");

  // A NaN in the middle of an otherwise active stream is rejected and resets
  // the dwell. Recovery begins at the first later valid sample.
  auto nan_interrupt_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster nan_interrupt_adjuster(
      parameters);
  for (int64_t time_msec = 0;
       time_msec <= 200;
       time_msec += 2) {
    nan_interrupt_adjuster.setHandInteractionInput(
        dynamic_nominal_input);
    nan_interrupt_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        nan_interrupt_data);
  }
  auto enabled_nan_input = dynamic_nominal_input;
  enabled_nan_input.left_displacement_world_m.x() = quiet_nan;
  nan_interrupt_adjuster.setHandInteractionInput(enabled_nan_input);
  const auto nan_interrupt_result = nan_interrupt_adjuster.update(
      202,
      left_foot,
      right_foot,
      nan_interrupt_data);
  bool nan_recovery_triggered_early = false;
  for (int64_t time_msec = 204;
       time_msec <= 452;
       time_msec += 2) {
    nan_interrupt_adjuster.setHandInteractionInput(
        dynamic_nominal_input);
    const auto cycle_result = nan_interrupt_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        nan_interrupt_data);
    nan_recovery_triggered_early =
        nan_recovery_triggered_early ||
        cycle_result.plan_submitted ||
        cycle_result.interaction_dwell_satisfied;
  }
  nan_interrupt_adjuster.setHandInteractionInput(dynamic_nominal_input);
  const auto nan_recovery_ready = nan_interrupt_adjuster.update(
      454,
      left_foot,
      right_foot,
      nan_interrupt_data);
  ok &= require(
      nan_interrupt_result.command_rejected &&
          !nan_interrupt_result.plan_submitted &&
          !nan_recovery_triggered_early &&
          nan_recovery_ready.plan_submitted &&
          nan_recovery_ready.interaction_dwell_satisfied,
      "a mid-dwell NaN must reject, reset dwell, and permit clean recovery");

  // Disabled input payload is intentionally ignored. Even a NaN payload must
  // remain finite at the output and must not be classified as a rejection.
  auto disabled_nan_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster disabled_nan_adjuster(parameters);
  auto disabled_nan_input = enabled_nan_input;
  disabled_nan_input.enabled = false;
  disabled_nan_input.valid = false;
  disabled_nan_adjuster.setHandInteractionInput(disabled_nan_input);
  const auto disabled_nan_result = disabled_nan_adjuster.update(
      0,
      left_foot,
      right_foot,
      disabled_nan_data);
  ok &= require(
      !disabled_nan_result.command_rejected &&
          !disabled_nan_result.plan_submitted &&
          disabled_nan_result.generated_planar_command.allFinite() &&
          disabled_nan_result.generated_planar_command.isZero(1.0e-12) &&
          isOriginalStandingPlan(
              disabled_nan_data,
              0,
              left_foot,
              right_foot),
      "disabled NaN input must be ignored safely without plan mutation");

  // A finite positive amplitude jump does not cancel continuous interaction
  // intent. At the dwell boundary the planner must use the latest command.
  const auto low_active_input = makeHandInteractionInput(
      Eigen::Vector3d(0.006, 0.0, 0.0),
      Eigen::Vector3d(0.006, 0.0, 0.0));
  const auto saturated_input = makeHandInteractionInput(
      Eigen::Vector3d(0.03, 0.0, 0.0),
      Eigen::Vector3d(0.03, 0.0, 0.0));
  auto amplitude_jump_data = makeStandingData(left_foot, right_foot);
  labrob::InteractionGuidedFootstepAdjuster amplitude_jump_adjuster(
      parameters);
  bool amplitude_jump_triggered_early = false;
  for (int64_t time_msec = 0;
       time_msec <= 246;
       time_msec += 2) {
    amplitude_jump_adjuster.setHandInteractionInput(low_active_input);
    const auto cycle_result = amplitude_jump_adjuster.update(
        time_msec,
        left_foot,
        right_foot,
        amplitude_jump_data);
    amplitude_jump_triggered_early =
        amplitude_jump_triggered_early ||
        cycle_result.plan_submitted;
  }
  amplitude_jump_adjuster.setHandInteractionInput(saturated_input);
  const auto amplitude_jump_early = amplitude_jump_adjuster.update(
      248,
      left_foot,
      right_foot,
      amplitude_jump_data);
  amplitude_jump_adjuster.setHandInteractionInput(saturated_input);
  const auto amplitude_jump_ready = amplitude_jump_adjuster.update(
      250,
      left_foot,
      right_foot,
      amplitude_jump_data);
  ok &= require(
      !amplitude_jump_triggered_early &&
          !amplitude_jump_early.plan_submitted &&
          amplitude_jump_early.generated_planar_command.isApprox(
              Eigen::Vector3d(0.01, 0.0, 0.0),
              1.0e-12) &&
          amplitude_jump_ready.plan_submitted &&
          amplitude_jump_ready.interaction_dwell_satisfied &&
          amplitude_jump_ready.generated_planar_command.isApprox(
              Eigen::Vector3d(0.01, 0.0, 0.0),
              1.0e-12) &&
          std::abs(amplitude_jump_ready.applied_step_length_m - 0.01) <
              1.0e-12,
      "a t=248 ms amplitude jump must submit its latest saturated value at t=250 ms");

  bool multiple_steps_rejected = false;
  try {
    auto invalid_parameters = parameters;
    invalid_parameters.number_of_translation_steps = 2;
    labrob::InteractionGuidedFootstepAdjuster invalid_adjuster(
        invalid_parameters);
  } catch (const std::invalid_argument&) {
    multiple_steps_rejected = true;
  }
  ok &= require(
      multiple_steps_rejected,
      "phase 1 must reject the known-unstable multi-step configuration");

  bool mismatched_mpc_grid_rejected = false;
  try {
    auto invalid_parameters = parameters;
    invalid_parameters.mpc_preview_horizon_msec = 1000;
    labrob::InteractionGuidedFootstepAdjuster invalid_adjuster(
        invalid_parameters);
  } catch (const std::invalid_argument&) {
    mismatched_mpc_grid_rejected = true;
  }
  ok &= require(
      mismatched_mpc_grid_rejected,
      "planner must reject an MPC grid that differs from ISMPC");

  bool mismatched_mpc_timestep_rejected = false;
  try {
    auto invalid_parameters = parameters;
    invalid_parameters.mpc_timestep_msec = 50;
    labrob::InteractionGuidedFootstepAdjuster invalid_adjuster(
        invalid_parameters);
  } catch (const std::invalid_argument&) {
    mismatched_mpc_timestep_rejected = true;
  }
  ok &= require(
      mismatched_mpc_timestep_rejected,
      "planner must retain the ISMPC 100 ms timestep lock");

  bool short_interaction_dwell_rejected = false;
  try {
    auto invalid_parameters = parameters;
    invalid_parameters.interaction_activation_dwell_msec = 249;
    labrob::InteractionGuidedFootstepAdjuster invalid_adjuster(
        invalid_parameters);
  } catch (const std::invalid_argument&) {
    short_interaction_dwell_rejected = true;
  }
  ok &= require(
      short_interaction_dwell_rejected,
      "the public API must retain the 250 ms hand activation safety lock");

  if (!ok) {
    return EXIT_FAILURE;
  }

  std::cout
      << "PASS: prescribed and bimanual interaction-guided gait plans are "
      << "phase-safe, dwell-gated, frame-consistent, MPC-grid aligned, "
      << "finite, and one-shot."
      << std::endl;
  return EXIT_SUCCESS;
}
