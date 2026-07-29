#include <hrp4_locomotion/InteractionGuidedFootstepAdjuster.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Geometry>

#include <hrp4_locomotion/DoubleSupportConfiguration.hpp>
#include <hrp4_locomotion/WalkingState.hpp>

namespace {

double yawFromRotation(const Eigen::Matrix3d& rotation) {
  return std::atan2(rotation(1, 0), rotation(0, 0));
}

double wrapAngle(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

double averageFootYaw(
    const labrob::SE3& left_foot,
    const labrob::SE3& right_foot) {
  const double left_yaw = yawFromRotation(left_foot.R);
  const double right_yaw = yawFromRotation(right_foot.R);
  return left_yaw + 0.5 * wrapAngle(right_yaw - left_yaw);
}

Eigen::Matrix3d yawRotation(double yaw) {
  return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

double applySymmetricDeadband(double value, double deadband) {
  const double magnitude = std::abs(value);
  if (magnitude <= deadband) {
    return 0.0;
  }
  return std::copysign(magnitude - deadband, value);
}

bool isFinitePose(const labrob::SE3& pose) {
  return pose.p.allFinite() && pose.R.allFinite();
}

}  // namespace

namespace labrob {

InteractionGuidedFootstepAdjuster::InteractionGuidedFootstepAdjuster()
    : InteractionGuidedFootstepAdjuster(Parameters()) {}

InteractionGuidedFootstepAdjuster::InteractionGuidedFootstepAdjuster(
    const Parameters& parameters) {
  setParameters(parameters);
}

void InteractionGuidedFootstepAdjuster::reset() {
  prescribed_command_.setZero();
  hand_interaction_input_ = HandInteractionInput();
  command_source_ = CommandSource::NONE;
  interaction_diagnostic_emitted_ = false;
  interaction_active_since_msec_ = -1;
  one_shot_plan_submitted_ = false;
  continuous_plan_active_ = false;
  interaction_engaged_ = false;
  restart_requires_command_release_ = false;
  last_replanned_phase_start_msec_ = -1;
  last_applied_step_length_m_ = 0.0;
  plan_revision_ = 0;
  completed_translation_steps_ = 0;
}

void InteractionGuidedFootstepAdjuster::setParameters(
    const Parameters& parameters) {
  validateParameters(parameters);
  parameters_ = parameters;
  interaction_diagnostic_emitted_ = false;
  interaction_active_since_msec_ = -1;
  one_shot_plan_submitted_ = false;
  continuous_plan_active_ = false;
  interaction_engaged_ = false;
  restart_requires_command_release_ = false;
  last_replanned_phase_start_msec_ = -1;
  last_applied_step_length_m_ = 0.0;
  plan_revision_ = 0;
  completed_translation_steps_ = 0;
}

const InteractionGuidedFootstepAdjuster::Parameters&
InteractionGuidedFootstepAdjuster::getParameters() const {
  return parameters_;
}

void InteractionGuidedFootstepAdjuster::setPrescribedPlanarCommand(
    const Eigen::Vector3d& command) {
  prescribed_command_ = command;
  if (command_source_ != CommandSource::PRESCRIBED_PLANAR) {
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = false;
  }
  command_source_ = CommandSource::PRESCRIBED_PLANAR;
}

void InteractionGuidedFootstepAdjuster::clearPrescribedPlanarCommand() {
  prescribed_command_.setZero();
  if (command_source_ == CommandSource::PRESCRIBED_PLANAR) {
    command_source_ = CommandSource::NONE;
  }
  interaction_active_since_msec_ = -1;
  interaction_engaged_ = false;
  restart_requires_command_release_ = false;
}

const Eigen::Vector3d&
InteractionGuidedFootstepAdjuster::getPrescribedPlanarCommand() const {
  return prescribed_command_;
}

void InteractionGuidedFootstepAdjuster::setHandInteractionInput(
    const HandInteractionInput& input) {
  hand_interaction_input_ = input;
  if (command_source_ != CommandSource::HAND_INTERACTION) {
    interaction_diagnostic_emitted_ = false;
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = false;
  }
  if (!input.enabled || !handInteractionInputIsValid()) {
    // Do not require a later update() to observe a transient disable or
    // invalid sample. A subsequent valid sample must start a fresh dwell.
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = false;
    // Disabled is an explicit release. Invalid is not: a transient bad sample
    // must not rearm a held interaction after the executed-step safety limit.
    if (!input.enabled) {
      restart_requires_command_release_ = false;
    }
  }
  command_source_ = CommandSource::HAND_INTERACTION;
}

void InteractionGuidedFootstepAdjuster::clearHandInteractionInput() {
  hand_interaction_input_ = HandInteractionInput();
  interaction_diagnostic_emitted_ = false;
  if (command_source_ == CommandSource::HAND_INTERACTION) {
    command_source_ = CommandSource::NONE;
  }
  interaction_active_since_msec_ = -1;
  interaction_engaged_ = false;
  restart_requires_command_release_ = false;
}

const InteractionGuidedFootstepAdjuster::HandInteractionInput&
InteractionGuidedFootstepAdjuster::getHandInteractionInput() const {
  return hand_interaction_input_;
}

InteractionGuidedFootstepAdjuster::UpdateResult
InteractionGuidedFootstepAdjuster::update(
    int64_t time_msec,
    const SE3& measured_left_foot,
    const SE3& measured_right_foot,
    WalkingData& walking_data) {
  UpdateResult result;
  result.plan_size = walking_data.footstep_plan.size();
  result.plan_revision = plan_revision_;
  result.completed_translation_steps =
      completed_translation_steps_;

  if (!parameters_.enabled) {
    return result;
  }

  Eigen::Vector3d planar_command = Eigen::Vector3d::Zero();
  if (command_source_ != CommandSource::NONE) {
    planar_command = resolvePlanarCommand(
        measured_left_foot,
        measured_right_foot,
        result);
  } else if (!parameters_.continuous_straight_walking ||
             !continuous_plan_active_) {
    return result;
  }
  result.generated_planar_command = planar_command;

  if (parameters_.continuous_straight_walking) {
    return updateContinuousStraightPlan(
        time_msec,
        measured_left_foot,
        measured_right_foot,
        planar_command,
        walking_data,
        result);
  }

  if (result.command_rejected ||
      !commandIsFinite(planar_command) ||
      !commandIsSupported(planar_command)) {
    result.command_rejected = true;
    interaction_active_since_msec_ = -1;
    return result;
  }

  if (one_shot_plan_submitted_) {
    return result;
  }

  if (!commandIsActive(planar_command)) {
    interaction_active_since_msec_ = -1;
    return result;
  }

  if (walking_data.footstep_plan.size() != 1 ||
      walking_data.getWalkingState() != WalkingState::Standing) {
    interaction_active_since_msec_ = -1;
    return result;
  }

  if (!isFinitePose(measured_left_foot) ||
      !isFinitePose(measured_right_foot)) {
    result.command_rejected = true;
    interaction_active_since_msec_ = -1;
    return result;
  }

  // A slowly rising compliance displacement must not permanently latch the
  // first tiny command just above the deadband. Require a continuously active,
  // valid hand command while the planner remains in singleton Standing.
  // Prescribed velocity remains an immediate deterministic test hook.
  if (command_source_ == CommandSource::HAND_INTERACTION) {
    if (interaction_active_since_msec_ < 0 ||
        time_msec < interaction_active_since_msec_) {
      interaction_active_since_msec_ = time_msec;
      return result;
    }
    if (time_msec - interaction_active_since_msec_ <
        parameters_.interaction_activation_dwell_msec) {
      return result;
    }
    result.interaction_dwell_satisfied = true;
  }

  const double applied_step_length = desiredStepLength(planar_command);
  result.desired_step_length_m = applied_step_length;

  const double step_period_sec =
      0.001 * static_cast<double>(
          parameters_.single_support_duration_msec +
          parameters_.double_support_duration_msec);
  if (std::abs(applied_step_length) <=
      parameters_.command_deadband_mps * step_period_sec) {
    return result;
  }

  std::deque<FootstepPlanElement> candidate =
      walking_data.footstep_plan;
  const auto& planned_standing_feet =
      walking_data.footstep_plan.front().getFeetPlacement();
  const auto tail = buildStraightPlanTail(
      planned_standing_feet.getLeftFootConfiguration(),
      planned_standing_feet.getRightFootConfiguration(),
      parameters_.initial_support_foot,
      applied_step_length,
      parameters_.number_of_translation_steps,
      true,
      false,
      true);
  candidate.insert(candidate.end(), tail.begin(), tail.end());

  if (!candidatePlanIsValid(candidate, time_msec, walking_data.t0)) {
    result.command_rejected = true;
    interaction_active_since_msec_ = -1;
    return result;
  }

  walking_data.footstep_plan.swap(candidate);
  one_shot_plan_submitted_ = true;
  interaction_active_since_msec_ = -1;
  ++plan_revision_;

  result.plan_updated = true;
  result.plan_submitted = true;
  result.plan_size = walking_data.footstep_plan.size();
  result.plan_revision = plan_revision_;
  result.applied_step_length_m = applied_step_length;
  return result;
}

InteractionGuidedFootstepAdjuster::UpdateResult
InteractionGuidedFootstepAdjuster::updateContinuousStraightPlan(
    int64_t time_msec,
    const SE3& measured_left_foot,
    const SE3& measured_right_foot,
    const Eigen::Vector3d& planar_command,
    WalkingData& walking_data,
    UpdateResult result) {
  const bool command_valid =
      !result.command_rejected &&
      commandIsFinite(planar_command) &&
      commandIsSupported(planar_command);
  const bool command_active =
      command_valid && commandIsActive(planar_command);

  if (restart_requires_command_release_) {
    if (!command_valid) {
      result.command_rejected = true;
      interaction_active_since_msec_ = -1;
      interaction_engaged_ = false;
      result.interaction_engaged = false;
      result.translation_step_limit_reached = true;
      return result;
    }
    if (command_active) {
      interaction_active_since_msec_ = -1;
      interaction_engaged_ = false;
      result.interaction_engaged = false;
      result.translation_step_limit_reached = true;
      return result;
    }
    restart_requires_command_release_ = false;
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = false;
  }

  if (!command_valid) {
    result.command_rejected = true;
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = false;
  } else if (command_source_ == CommandSource::HAND_INTERACTION) {
    if (!command_active) {
      interaction_active_since_msec_ = -1;
      interaction_engaged_ = false;
    } else if (!interaction_engaged_) {
      if (interaction_active_since_msec_ < 0 ||
          time_msec < interaction_active_since_msec_) {
        interaction_active_since_msec_ = time_msec;
      } else if (
          time_msec - interaction_active_since_msec_ >=
          parameters_.interaction_activation_dwell_msec) {
        interaction_engaged_ = true;
        result.interaction_dwell_satisfied = true;
      }
    }
  } else if (command_source_ == CommandSource::PRESCRIBED_PLANAR) {
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = command_active;
  } else {
    interaction_active_since_msec_ = -1;
    interaction_engaged_ = false;
  }
  result.interaction_engaged = interaction_engaged_;

  if (continuous_plan_active_ &&
      !interaction_engaged_ &&
      (walking_data.getWalkingState() == WalkingState::Standing ||
       walking_data.getWalkingState() == WalkingState::Starting)) {
    // Preserve the current no-swing phase and discard every future swing. A
    // pulse that only just passed the dwell threshold must not cause a delayed
    // first step after the interaction has already disappeared.
    const FootstepPlanElement current_phase =
        walking_data.footstep_plan.front();
    const auto& current_feet = current_phase.getFeetPlacement();
    std::deque<FootstepPlanElement> candidate;
    candidate.push_back(current_phase);
    if (walking_data.getWalkingState() == WalkingState::Starting) {
      // Starting moves the ZMP from the feet midpoint toward its configured
      // support foot. A same-feet Stopping phase returns it to the midpoint.
      candidate.emplace_back(
          current_feet,
          0.0,
          parameters_.stopping_duration_msec,
          WalkingState::Stopping);
    }
    candidate.emplace_back(
        current_feet,
        0.0,
        parameters_.terminal_standing_duration_msec,
        WalkingState::Standing);

    if (!candidatePlanIsValid(candidate, time_msec, walking_data.t0)) {
      result.command_rejected = true;
      return result;
    }

    walking_data.footstep_plan.swap(candidate);
    continuous_plan_active_ = false;
    last_replanned_phase_start_msec_ = -1;
    last_applied_step_length_m_ = 0.0;
    ++plan_revision_;

    result.plan_updated = true;
    result.stop_plan_committed = true;
    result.plan_size = walking_data.footstep_plan.size();
    result.plan_revision = plan_revision_;
    result.completed_translation_steps =
        completed_translation_steps_;
    result.applied_step_length_m = 0.0;
    return result;
  }

  if (continuous_plan_active_ &&
      walking_data.footstep_plan.size() == 1 &&
      walking_data.getWalkingState() == WalkingState::Standing) {
    continuous_plan_active_ = false;
    last_replanned_phase_start_msec_ = -1;
    last_applied_step_length_m_ = 0.0;
  }

  if (!continuous_plan_active_) {
    if (!interaction_engaged_) {
      return result;
    }
    if (walking_data.footstep_plan.size() != 1 ||
        walking_data.getWalkingState() != WalkingState::Standing) {
      return result;
    }
    if (!isFinitePose(measured_left_foot) ||
        !isFinitePose(measured_right_foot)) {
      result.command_rejected = true;
      interaction_engaged_ = false;
      result.interaction_engaged = false;
      return result;
    }

    result.desired_step_length_m = desiredStepLength(planar_command);
    const double applied_step_length =
        rateLimitedStepLength(result.desired_step_length_m);
    const double step_period_sec =
        0.001 * static_cast<double>(
            parameters_.single_support_duration_msec +
            parameters_.double_support_duration_msec);
    if (applied_step_length <=
        parameters_.command_deadband_mps * step_period_sec) {
      return result;
    }

    std::deque<FootstepPlanElement> candidate =
        walking_data.footstep_plan;
    const auto& planned_standing_feet =
        walking_data.footstep_plan.front().getFeetPlacement();
    const auto tail = buildStraightPlanTail(
        planned_standing_feet.getLeftFootConfiguration(),
        planned_standing_feet.getRightFootConfiguration(),
        parameters_.initial_support_foot,
        applied_step_length,
        std::min(
            parameters_.continuous_replanning_steps,
            parameters_.maximum_continuous_translation_steps),
        true,
        false,
        false);
    candidate.insert(candidate.end(), tail.begin(), tail.end());
    if (!candidatePlanIsValid(candidate, time_msec, walking_data.t0)) {
      result.command_rejected = true;
      interaction_engaged_ = false;
      result.interaction_engaged = false;
      return result;
    }

    walking_data.footstep_plan.swap(candidate);
    continuous_plan_active_ = true;
    last_replanned_phase_start_msec_ = -1;
    last_applied_step_length_m_ = applied_step_length;
    completed_translation_steps_ = 0;
    ++plan_revision_;

    result.plan_updated = true;
    result.plan_submitted = true;
    result.plan_size = walking_data.footstep_plan.size();
    result.plan_revision = plan_revision_;
    result.completed_translation_steps =
        completed_translation_steps_;
    result.applied_step_length_m = applied_step_length;
    return result;
  }

  if (walking_data.getWalkingState() != WalkingState::DoubleSupport) {
    return result;
  }

  const bool entered_new_double_support =
      walking_data.t0 != last_replanned_phase_start_msec_;
  if (!entered_new_double_support &&
      command_valid && command_active && interaction_engaged_) {
    return result;
  }

  const FootstepPlanElement current_phase =
      walking_data.footstep_plan.front();
  const auto& current_feet = current_phase.getFeetPlacement();
  const Foot next_support_foot =
      oppositeFoot(current_feet.getSupportFoot());
  const int completed_translation_steps =
      completed_translation_steps_ +
      (entered_new_double_support ? 1 : 0);
  const bool translation_step_limit_reached =
      completed_translation_steps >=
      parameters_.maximum_continuous_translation_steps;
  const bool keep_walking =
      command_valid && command_active && interaction_engaged_ &&
      !translation_step_limit_reached;

  double applied_step_length = 0.0;
  int translation_step_count = 0;
  if (keep_walking) {
    result.desired_step_length_m = desiredStepLength(planar_command);
    applied_step_length =
        rateLimitedStepLength(result.desired_step_length_m);
    translation_step_count = std::min(
        parameters_.continuous_replanning_steps,
        parameters_.maximum_continuous_translation_steps -
            completed_translation_steps);
  }

  std::deque<FootstepPlanElement> candidate;
  candidate.push_back(current_phase);
  if (keep_walking) {
    const auto tail = buildStraightPlanTail(
        current_feet.getLeftFootConfiguration(),
        current_feet.getRightFootConfiguration(),
        next_support_foot,
        applied_step_length,
        translation_step_count,
        false,
        true,
        false);
    candidate.insert(candidate.end(), tail.begin(), tail.end());
  } else {
    // Every executed straight step is at most 10 mm. Stopping directly from
    // the newly landed DoubleSupport avoids scheduling an additional
    // zero-distance swing solely to close that small split stance.
    const DoubleSupportConfiguration stopped_feet(
        current_feet.getLeftFootConfiguration(),
        current_feet.getRightFootConfiguration(),
        next_support_foot);
    candidate.emplace_back(
        stopped_feet,
        0.0,
        parameters_.stopping_duration_msec,
        WalkingState::Stopping);
    candidate.emplace_back(
        stopped_feet,
        0.0,
        parameters_.terminal_standing_duration_msec,
        WalkingState::Standing);
  }

  if (!candidatePlanIsValid(candidate, time_msec, walking_data.t0)) {
    result.command_rejected = true;
    return result;
  }

  walking_data.footstep_plan.swap(candidate);
  last_replanned_phase_start_msec_ = walking_data.t0;
  last_applied_step_length_m_ = applied_step_length;
  completed_translation_steps_ = completed_translation_steps;
  if (!keep_walking) {
    // The committed stop tail now owns the remaining transition to Standing.
    // Do not rebuild it again at its own phase boundary.
    continuous_plan_active_ = false;
    if (translation_step_limit_reached &&
        (!command_valid || command_active)) {
      restart_requires_command_release_ = true;
      interaction_active_since_msec_ = -1;
      interaction_engaged_ = false;
    }
  }
  ++plan_revision_;

  result.plan_updated = true;
  result.plan_replanned = keep_walking;
  result.stop_plan_committed = !keep_walking;
  result.translation_step_limit_reached =
      translation_step_limit_reached;
  result.plan_size = walking_data.footstep_plan.size();
  result.plan_revision = plan_revision_;
  result.completed_translation_steps =
      completed_translation_steps_;
  result.interaction_engaged = interaction_engaged_;
  result.applied_step_length_m = applied_step_length;
  return result;
}

double InteractionGuidedFootstepAdjuster::desiredStepLength(
    const Eigen::Vector3d& planar_command) const {
  const double step_period_sec =
      0.001 * static_cast<double>(
          parameters_.single_support_duration_msec +
          parameters_.double_support_duration_msec);
  return std::clamp(
      planar_command.x() * step_period_sec,
      0.0,
      parameters_.maximum_step_length_m);
}

double InteractionGuidedFootstepAdjuster::rateLimitedStepLength(
    double desired_step_length_m) const {
  const double lower_bound = std::max(
      0.0,
      last_applied_step_length_m_ -
          parameters_.maximum_step_length_change_m);
  const double upper_bound = std::min(
      parameters_.maximum_step_length_m,
      last_applied_step_length_m_ +
          parameters_.maximum_step_length_change_m);
  return std::clamp(
      desired_step_length_m,
      lower_bound,
      upper_bound);
}

Foot InteractionGuidedFootstepAdjuster::oppositeFoot(Foot foot) {
  return foot == Foot::LEFT ? Foot::RIGHT : Foot::LEFT;
}

void InteractionGuidedFootstepAdjuster::validateParameters(
    const Parameters& parameters) const {
  if (parameters.number_of_translation_steps != 1) {
    throw std::invalid_argument(
        "the fallback plan supports exactly one translation step");
  }
  if (parameters.continuous_replanning_steps < 2 ||
      parameters.continuous_replanning_steps > 4) {
    throw std::invalid_argument(
        "continuous straight walking requires 2 to 4 future steps");
  }
  if (parameters.maximum_continuous_translation_steps < 1 ||
      parameters.maximum_continuous_translation_steps > 32) {
    throw std::invalid_argument(
        "continuous straight walking requires a 1 to 32 step safety limit");
  }
  if (parameters.mpc_timestep_msec != 100 ||
      parameters.mpc_preview_horizon_msec != 2000) {
    throw std::invalid_argument(
        "phase-1 gait planning must match ISMPC's 100/2000 ms grid");
  }

  const int64_t durations[] = {
      parameters.starting_duration_msec,
      parameters.single_support_duration_msec,
      parameters.double_support_duration_msec,
      parameters.stopping_duration_msec,
      parameters.terminal_standing_duration_msec,
  };
  for (const int64_t duration : durations) {
    if (duration < parameters.mpc_timestep_msec ||
        duration % parameters.mpc_timestep_msec != 0) {
      throw std::invalid_argument(
          "all gait durations must be positive MPC-timestep multiples");
    }
  }

  if (parameters.terminal_standing_duration_msec <
      parameters.mpc_preview_horizon_msec) {
    throw std::invalid_argument(
        "terminal standing duration must cover the MPC preview horizon");
  }
  if (!std::isfinite(parameters.swing_foot_height_m) ||
      parameters.swing_foot_height_m <= 0.0 ||
      !std::isfinite(parameters.command_deadband_mps) ||
      parameters.command_deadband_mps < 0.0 ||
      !std::isfinite(parameters.maximum_forward_velocity_mps) ||
      parameters.maximum_forward_velocity_mps <= 0.0 ||
      parameters.maximum_forward_velocity_mps > 0.05 ||
      !std::isfinite(parameters.maximum_step_length_m) ||
      parameters.maximum_step_length_m <= 0.0 ||
      parameters.maximum_step_length_m > 0.05 ||
      !std::isfinite(parameters.maximum_step_length_change_m) ||
      parameters.maximum_step_length_change_m <= 0.0 ||
      parameters.maximum_step_length_change_m >
          parameters.maximum_step_length_m ||
      !std::isfinite(parameters.minimum_step_width_m) ||
      !std::isfinite(parameters.maximum_step_width_m) ||
      parameters.minimum_step_width_m <= 0.0 ||
      parameters.maximum_step_width_m < parameters.minimum_step_width_m ||
      !std::isfinite(parameters.common_motion_deadband_m) ||
      parameters.common_motion_deadband_m < 0.0 ||
      !std::isfinite(parameters.common_motion_kp_per_sec) ||
      parameters.common_motion_kp_per_sec <= 0.0 ||
      !std::isfinite(parameters.maximum_hand_displacement_m) ||
      parameters.maximum_hand_displacement_m <=
          parameters.common_motion_deadband_m ||
      !std::isfinite(parameters.nominal_hand_separation_m) ||
      parameters.nominal_hand_separation_m <= 0.0 ||
      parameters.interaction_activation_dwell_msec < 250) {
    throw std::invalid_argument(
        "phase-1 gait and interaction limits are invalid");
  }
}

bool InteractionGuidedFootstepAdjuster::commandIsFinite(
    const Eigen::Vector3d& command) const {
  return command.allFinite();
}

bool InteractionGuidedFootstepAdjuster::commandIsSupported(
    const Eigen::Vector3d& command) const {
  constexpr double unsupported_component_tolerance = 1.0e-12;
  return std::abs(command.y()) <=
             unsupported_component_tolerance &&
         std::abs(command.z()) <=
             unsupported_component_tolerance &&
         command.x() >= -unsupported_component_tolerance &&
         command.x() <= parameters_.maximum_forward_velocity_mps;
}

bool InteractionGuidedFootstepAdjuster::commandIsActive(
    const Eigen::Vector3d& command) const {
  return command.x() > parameters_.command_deadband_mps;
}

bool InteractionGuidedFootstepAdjuster::handInteractionInputIsValid() const {
  if (!hand_interaction_input_.valid ||
      !hand_interaction_input_.left_displacement_world_m.allFinite() ||
      !hand_interaction_input_.right_displacement_world_m.allFinite()) {
    return false;
  }

  if (hand_interaction_input_.use_explicit_hand_positions) {
    if (!hand_interaction_input_.left_hand_position_world_m.allFinite() ||
        !hand_interaction_input_.right_hand_position_world_m.allFinite()) {
      return false;
    }
    const Eigen::Vector2d planar_hand_baseline =
        (hand_interaction_input_.left_hand_position_world_m -
         hand_interaction_input_.right_hand_position_world_m)
            .head<2>();
    if (planar_hand_baseline.squaredNorm() <= 1.0e-8) {
      return false;
    }
  }

  const double maximum_component = std::max(
      hand_interaction_input_.left_displacement_world_m
          .cwiseAbs()
          .maxCoeff(),
      hand_interaction_input_.right_displacement_world_m
          .cwiseAbs()
          .maxCoeff());
  return maximum_component <=
         parameters_.maximum_hand_displacement_m;
}

Eigen::Vector3d
InteractionGuidedFootstepAdjuster::resolvePlanarCommand(
    const SE3& measured_left_foot,
    const SE3& measured_right_foot,
    UpdateResult& result) {
  if (command_source_ == CommandSource::PRESCRIBED_PLANAR) {
    return prescribed_command_;
  }

  if (command_source_ != CommandSource::HAND_INTERACTION) {
    return Eigen::Vector3d::Zero();
  }

  result.used_hand_interaction = true;
  if (!interaction_diagnostic_emitted_) {
    result.interaction_diagnostic_ready = true;
    interaction_diagnostic_emitted_ = true;
  }

  if (!hand_interaction_input_.enabled) {
    return Eigen::Vector3d::Zero();
  }
  if (!handInteractionInputIsValid() ||
      !isFinitePose(measured_left_foot) ||
      !isFinitePose(measured_right_foot)) {
    result.command_rejected = true;
    return Eigen::Vector3d::Zero();
  }

  const double heading_yaw =
      averageFootYaw(measured_left_foot, measured_right_foot);
  const Eigen::Matrix3d world_to_gait =
      yawRotation(heading_yaw).transpose();
  const Eigen::Vector3d left_displacement_gait =
      world_to_gait *
      hand_interaction_input_.left_displacement_world_m;
  const Eigen::Vector3d right_displacement_gait =
      world_to_gait *
      hand_interaction_input_.right_displacement_world_m;

  result.common_displacement_gait_m =
      0.5 * (left_displacement_gait +
             right_displacement_gait);
  result.differential_displacement_gait_m =
      0.5 * (left_displacement_gait -
             right_displacement_gait);

  Eigen::Vector3d hand_baseline_gait = Eigen::Vector3d::Zero();
  if (hand_interaction_input_.use_explicit_hand_positions) {
    hand_baseline_gait =
        world_to_gait *
        (hand_interaction_input_.left_hand_position_world_m -
         hand_interaction_input_.right_hand_position_world_m);
  } else {
    const Eigen::Vector3d lateral_axis_world(
        -std::sin(heading_yaw),
        std::cos(heading_yaw),
        0.0);
    const double signed_foot_width =
        (measured_left_foot.p - measured_right_foot.p)
            .dot(lateral_axis_world);
    const double left_side_sign =
        signed_foot_width >= 0.0 ? 1.0 : -1.0;
    hand_baseline_gait.y() =
        left_side_sign * parameters_.nominal_hand_separation_m;
  }

  const Eigen::Vector2d planar_hand_baseline =
      hand_baseline_gait.head<2>();
  const Eigen::Vector2d displacement_difference =
      (left_displacement_gait - right_displacement_gait).head<2>();
  const Eigen::Vector2d z_cross_hand_baseline(
      -planar_hand_baseline.y(),
      planar_hand_baseline.x());
  result.cooperative_yaw_error_rad =
      z_cross_hand_baseline.dot(displacement_difference) /
      planar_hand_baseline.squaredNorm();

  const double forward_error = applySymmetricDeadband(
      result.common_displacement_gait_m.x(),
      parameters_.common_motion_deadband_m);
  Eigen::Vector3d command = Eigen::Vector3d::Zero();
  command.x() = std::clamp(
      parameters_.common_motion_kp_per_sec * forward_error,
      -parameters_.maximum_forward_velocity_mps,
      parameters_.maximum_forward_velocity_mps);
  return command;
}

std::deque<FootstepPlanElement>
InteractionGuidedFootstepAdjuster::buildStraightPlanTail(
    const SE3& left_foot,
    const SE3& right_foot,
    Foot first_support_foot,
    double step_length_m,
    int translation_step_count,
    bool include_starting,
    bool align_center_to_support_station,
    bool include_closing_step) const {
  std::deque<FootstepPlanElement> tail;

  const double heading_yaw =
      averageFootYaw(left_foot, right_foot);
  const Eigen::Vector3d forward_axis(
      std::cos(heading_yaw),
      std::sin(heading_yaw),
      0.0);
  const Eigen::Vector3d lateral_axis(
      -std::sin(heading_yaw),
      std::cos(heading_yaw),
      0.0);

  const double signed_measured_step_width =
      (left_foot.p - right_foot.p).dot(lateral_axis);
  const double measured_step_width =
      std::abs(signed_measured_step_width);
  const double step_width = std::clamp(
      measured_step_width,
      parameters_.minimum_step_width_m,
      parameters_.maximum_step_width_m);
  // Some robot/model conventions have both feet yawed by pi in the world
  // frame. Preserve the measured left/right side sign instead of assuming the
  // left foot is always on +y of the average foot heading.
  const double left_side_sign =
      signed_measured_step_width >= 0.0 ? 1.0 : -1.0;

  SE3 planned_left = left_foot;
  SE3 planned_right = right_foot;
  Eigen::Vector3d gait_center =
      0.5 * (left_foot.p + right_foot.p);
  gait_center.z() = 0.5 * (left_foot.p.z() + right_foot.p.z());
  if (align_center_to_support_station) {
    const SE3& support_pose =
        first_support_foot == Foot::LEFT ? left_foot : right_foot;
    gait_center +=
        (support_pose.p - gait_center).dot(forward_axis) *
        forward_axis;
  }

  if (include_starting) {
    tail.emplace_back(
        DoubleSupportConfiguration(
            planned_left,
            planned_right,
            first_support_foot),
        0.0,
        parameters_.starting_duration_msec,
        WalkingState::Starting);
  }

  Foot support_foot = first_support_foot;
  if (translation_step_count > 0) {
    tail.emplace_back(
        DoubleSupportConfiguration(
            planned_left,
            planned_right,
            support_foot),
        parameters_.swing_foot_height_m,
        parameters_.single_support_duration_msec,
        WalkingState::SingleSupport);
  }

  for (int step = 0;
       step < translation_step_count;
       ++step) {
    gait_center += step_length_m * forward_axis;

    if (support_foot == Foot::RIGHT) {
      planned_left.p =
          gait_center +
          0.5 * left_side_sign * step_width * lateral_axis;
      planned_left.p.z() = left_foot.p.z();
    } else {
      planned_right.p =
          gait_center -
          0.5 * left_side_sign * step_width * lateral_axis;
      planned_right.p.z() = right_foot.p.z();
    }

    tail.emplace_back(
        DoubleSupportConfiguration(
            planned_left,
            planned_right,
            support_foot),
        0.0,
        parameters_.double_support_duration_msec,
        WalkingState::DoubleSupport);

    support_foot = oppositeFoot(support_foot);
    if (step + 1 < translation_step_count) {
      tail.emplace_back(
          DoubleSupportConfiguration(
              planned_left,
              planned_right,
              support_foot),
          parameters_.swing_foot_height_m,
          parameters_.single_support_duration_msec,
          WalkingState::SingleSupport);
    }
  }

  if (include_closing_step) {
    // The one-shot fallback retains its validated closing step. Continuous
    // mode instead stops from its final landed DS, so the candidate plan
    // itself cannot execute a swing beyond the remaining step budget.
    tail.emplace_back(
        DoubleSupportConfiguration(
            planned_left,
            planned_right,
            support_foot),
        parameters_.swing_foot_height_m,
        parameters_.single_support_duration_msec,
        WalkingState::SingleSupport);

    if (support_foot == Foot::RIGHT) {
      planned_left.p =
          gait_center +
          0.5 * left_side_sign * step_width * lateral_axis;
      planned_left.p.z() = left_foot.p.z();
    } else {
      planned_right.p =
          gait_center -
          0.5 * left_side_sign * step_width * lateral_axis;
      planned_right.p.z() = right_foot.p.z();
    }

    tail.emplace_back(
        DoubleSupportConfiguration(
            planned_left,
            planned_right,
            support_foot),
        0.0,
        parameters_.double_support_duration_msec,
        WalkingState::DoubleSupport);

    support_foot = oppositeFoot(support_foot);
  }
  tail.emplace_back(
      DoubleSupportConfiguration(
          planned_left,
          planned_right,
          support_foot),
      0.0,
      parameters_.stopping_duration_msec,
      WalkingState::Stopping);

  tail.emplace_back(
      DoubleSupportConfiguration(
          planned_left,
          planned_right,
          support_foot),
      0.0,
      parameters_.terminal_standing_duration_msec,
      WalkingState::Standing);

  return tail;
}

bool InteractionGuidedFootstepAdjuster::candidatePlanIsValid(
    const std::deque<FootstepPlanElement>& candidate,
    int64_t time_msec,
    int64_t current_phase_start_msec) const {
  const std::size_t maximum_plan_size =
      parameters_.continuous_straight_walking
          ? static_cast<std::size_t>(
                2 * parameters_.continuous_replanning_steps + 6)
          : static_cast<std::size_t>(
                2 * parameters_.number_of_translation_steps + 6);
  if (candidate.empty() ||
      candidate.size() > maximum_plan_size ||
      candidate.back().getWalkingState() != WalkingState::Standing) {
    return false;
  }

  int preview_samples = 0;
  for (std::size_t index = 0; index < candidate.size(); ++index) {
    const auto& element = candidate[index];
    const int64_t duration = element.getDuration();
    if (duration < parameters_.mpc_timestep_msec ||
        duration % parameters_.mpc_timestep_msec != 0) {
      return false;
    }
    if (!isFinitePose(
            element.getFeetPlacement().getLeftFootConfiguration()) ||
        !isFinitePose(
            element.getFeetPlacement().getRightFootConfiguration())) {
      return false;
    }

    int samples = static_cast<int>(
        duration / parameters_.mpc_timestep_msec);
    if (index == 0) {
      const int64_t elapsed =
          std::max<int64_t>(0, time_msec - current_phase_start_msec);
      samples -= static_cast<int>(
          elapsed / parameters_.mpc_timestep_msec);
    }
    preview_samples += std::max(0, samples);
  }

  const int required_samples = static_cast<int>(
      parameters_.mpc_preview_horizon_msec /
      parameters_.mpc_timestep_msec);
  return preview_samples >= required_samples;
}

}  // namespace labrob
