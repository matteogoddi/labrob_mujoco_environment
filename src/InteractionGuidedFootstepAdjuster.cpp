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

bool isProperRotation(const Eigen::Matrix3d& rotation) {
  return rotation.allFinite() &&
         (rotation.transpose() * rotation)
             .isApprox(Eigen::Matrix3d::Identity(), 1.0e-8) &&
         std::abs(rotation.determinant() - 1.0) <= 1.0e-8;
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
  yaw_gate_.reset();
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
  last_applied_yaw_step_rad_ = 0.0;
  cumulative_yaw_rad_ = 0.0;
  plan_revision_ = 0;
  completed_translation_steps_ = 0;
}

void InteractionGuidedFootstepAdjuster::setParameters(
    const Parameters& parameters) {
  validateParameters(parameters);
  parameters_ = parameters;
  yaw_gate_.setParameters(parameters_.yaw_gate);
  interaction_diagnostic_emitted_ = false;
  interaction_active_since_msec_ = -1;
  one_shot_plan_submitted_ = false;
  continuous_plan_active_ = false;
  interaction_engaged_ = false;
  restart_requires_command_release_ = false;
  last_replanned_phase_start_msec_ = -1;
  last_applied_step_length_m_ = 0.0;
  last_applied_yaw_step_rad_ = 0.0;
  cumulative_yaw_rad_ = 0.0;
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
  yaw_gate_.reset();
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
    yaw_gate_.reset();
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
  yaw_gate_.reset();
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
  result.desired_yaw_step_rad = desiredYawStep(planar_command);
  bool yaw_step_slew_limited = false;
  bool yaw_cumulative_limit_reached = false;
  const double applied_yaw_step = rateLimitedYawStep(
      result.desired_yaw_step_rad,
      yaw_step_slew_limited,
      yaw_cumulative_limit_reached);
  result.applied_yaw_step_rad = applied_yaw_step;
  result.yaw_step_slew_limited = yaw_step_slew_limited;
  result.yaw_cumulative_limit_reached =
      yaw_cumulative_limit_reached;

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
  const bool turning =
      parameters_.yaw_gate.enabled &&
      (parameters_.fixed_transport_stance_width_m > 0 || std::abs(applied_yaw_step) > 1.0e-12);
  const auto tail = turning
      ? buildTurningPlanTail(
            planned_standing_feet.getLeftFootConfiguration(),
            planned_standing_feet.getRightFootConfiguration(),
            parameters_.initial_support_foot,
            applied_step_length,
            applied_yaw_step,
            parameters_.number_of_translation_steps,
            true,
            false,
            true)
      : buildStraightPlanTail(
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
  last_applied_yaw_step_rad_ = applied_yaw_step;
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
  result.cumulative_yaw_rad = cumulative_yaw_rad_;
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
    last_applied_yaw_step_rad_ = 0.0;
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
    last_applied_yaw_step_rad_ = 0.0;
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
    // A new bounded engagement defines a fresh cumulative-yaw origin.
    cumulative_yaw_rad_ = 0.0;
    result.cumulative_yaw_rad = 0.0;
    result.desired_yaw_step_rad = desiredYawStep(planar_command);
    bool yaw_step_slew_limited = false;
    bool yaw_cumulative_limit_reached = false;
    const double applied_yaw_step = rateLimitedYawStep(
        result.desired_yaw_step_rad,
        yaw_step_slew_limited,
        yaw_cumulative_limit_reached);
    result.applied_yaw_step_rad = applied_yaw_step;
    result.yaw_step_slew_limited = yaw_step_slew_limited;
    result.yaw_cumulative_limit_reached =
        yaw_cumulative_limit_reached;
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
    const int initial_step_count = std::min(
        parameters_.continuous_replanning_steps,
        parameters_.maximum_continuous_translation_steps);
    const bool turning =
        parameters_.yaw_gate.enabled &&
        (parameters_.fixed_transport_stance_width_m > 0 || std::abs(applied_yaw_step) > 1.0e-12);
    const auto tail = turning
        ? buildTurningPlanTail(
              planned_standing_feet.getLeftFootConfiguration(),
              planned_standing_feet.getRightFootConfiguration(),
              parameters_.initial_support_foot,
              applied_step_length,
              applied_yaw_step,
              initial_step_count,
              true,
              false,
              false)
        : buildStraightPlanTail(
              planned_standing_feet.getLeftFootConfiguration(),
              planned_standing_feet.getRightFootConfiguration(),
              parameters_.initial_support_foot,
              applied_step_length,
              initial_step_count,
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
    last_applied_yaw_step_rad_ = applied_yaw_step;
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
  if (entered_new_double_support) {
    cumulative_yaw_rad_ = std::clamp(
        cumulative_yaw_rad_ + last_applied_yaw_step_rad_,
        -parameters_.maximum_cumulative_yaw_rad,
        parameters_.maximum_cumulative_yaw_rad);
    result.cumulative_yaw_rad = cumulative_yaw_rad_;
  }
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
  double applied_yaw_step = 0.0;
  int translation_step_count = 0;
  if (keep_walking) {
    result.desired_step_length_m = desiredStepLength(planar_command);
    applied_step_length =
        rateLimitedStepLength(result.desired_step_length_m);
    result.desired_yaw_step_rad = desiredYawStep(planar_command);
    bool yaw_step_slew_limited = false;
    bool yaw_cumulative_limit_reached = false;
    applied_yaw_step = rateLimitedYawStep(
        result.desired_yaw_step_rad,
        yaw_step_slew_limited,
        yaw_cumulative_limit_reached);
    result.applied_yaw_step_rad = applied_yaw_step;
    result.yaw_step_slew_limited = yaw_step_slew_limited;
    result.yaw_cumulative_limit_reached =
        yaw_cumulative_limit_reached;
    translation_step_count = std::min(
        parameters_.continuous_replanning_steps,
        parameters_.maximum_continuous_translation_steps -
            completed_translation_steps);
  }

  // At the last landing transfer directly from the supporting foot to the
  // midpoint. A full transfer to the opposite foot followed by a reversal
  // injects a second lateral load transfer with a heavy grasp still closed.
  const bool center_stop = !keep_walking && entered_new_double_support &&
      parameters_.fixed_transport_stance_width_m > 0;
  std::deque<FootstepPlanElement> candidate;
  if (!center_stop) candidate.push_back(current_phase);
  if (keep_walking) {
    const bool turning =
        parameters_.yaw_gate.enabled &&
        (parameters_.fixed_transport_stance_width_m > 0 || std::abs(applied_yaw_step) > 1.0e-12);
    const auto tail = turning
        ? buildTurningPlanTail(
              current_feet.getLeftFootConfiguration(),
              current_feet.getRightFootConfiguration(),
              next_support_foot,
              applied_step_length,
              applied_yaw_step,
              translation_step_count,
              false,
              true,
              false)
        : buildStraightPlanTail(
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
        center_stop ? current_feet.getSupportFoot() : next_support_foot);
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
  last_applied_yaw_step_rad_ =
      keep_walking ? applied_yaw_step : 0.0;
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
  result.applied_yaw_step_rad = applied_yaw_step;
  result.cumulative_yaw_rad = cumulative_yaw_rad_;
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
      parameters_.allow_backward_steps ? -parameters_.maximum_step_length_m : 0.0,
      parameters_.maximum_step_length_m);
}

double InteractionGuidedFootstepAdjuster::rateLimitedStepLength(
    double desired_step_length_m) const {
  const double lower_bound = std::max(
      parameters_.allow_backward_steps ? -parameters_.maximum_step_length_m : 0.0,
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

double InteractionGuidedFootstepAdjuster::desiredYawStep(
    const Eigen::Vector3d& planar_command) const {
  if (!parameters_.yaw_gate.enabled) {
    return 0.0;
  }
  const double step_period_sec =
      0.001 * static_cast<double>(
          parameters_.single_support_duration_msec +
          parameters_.double_support_duration_msec);
  return std::clamp(
      planar_command.z() * step_period_sec,
      -parameters_.maximum_yaw_step_rad,
      parameters_.maximum_yaw_step_rad);
}

double InteractionGuidedFootstepAdjuster::rateLimitedYawStep(
    double desired_yaw_step_rad,
    bool& slew_limited,
    bool& cumulative_limit_reached) const {
  slew_limited = false;
  cumulative_limit_reached = false;
  if (!parameters_.yaw_gate.enabled) {
    return 0.0;
  }

  const double slew_lower =
      last_applied_yaw_step_rad_ -
      parameters_.maximum_yaw_step_change_rad;
  const double slew_upper =
      last_applied_yaw_step_rad_ +
      parameters_.maximum_yaw_step_change_rad;
  double applied = std::clamp(
      desired_yaw_step_rad,
      slew_lower,
      slew_upper);
  slew_limited =
      std::abs(applied - desired_yaw_step_rad) > 1.0e-12;

  const double cumulative_lower =
      -parameters_.maximum_cumulative_yaw_rad -
      cumulative_yaw_rad_;
  const double cumulative_upper =
      parameters_.maximum_cumulative_yaw_rad -
      cumulative_yaw_rad_;
  const double cumulative_limited =
      std::clamp(applied, cumulative_lower, cumulative_upper);
  cumulative_limit_reached =
      std::abs(cumulative_limited - applied) > 1.0e-12 ||
      std::abs(cumulative_yaw_rad_) >=
          parameters_.maximum_cumulative_yaw_rad - 1.0e-12;
  return cumulative_limited;
}

Foot InteractionGuidedFootstepAdjuster::oppositeFoot(Foot foot) {
  return foot == Foot::LEFT ? Foot::RIGHT : Foot::LEFT;
}

void InteractionGuidedFootstepAdjuster::validateParameters(
    const Parameters& parameters) const {
  // Reuse the independent gate's validation before mutating this object's
  // parameter state.
  const CooperativeYawGaitGate validated_yaw_gate(
      parameters.yaw_gate);
  (void)validated_yaw_gate;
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
  const bool fixed_formation = parameters.fixed_transport_stance_width_m > 0;
  if (!std::isfinite(parameters.fixed_transport_stance_width_m) ||
      parameters.fixed_transport_stance_width_m < 0 ||
      (fixed_formation && (!parameters.continuous_straight_walking || !parameters.yaw_gate.enabled ||
       parameters.payload_forward_offset_m <= 0 ||
       parameters.fixed_transport_stance_width_m < parameters.minimum_step_width_m ||
       parameters.fixed_transport_stance_width_m > parameters.maximum_step_width_m))) {
    throw std::invalid_argument("Invalid fixed formation stance width");
  }
  const double yaw_step_limit = fixed_formation ? 0.065 :
      (parameters.payload_forward_offset_m > 0 ? 0.035 : 0.008);
  const double heading_limit = fixed_formation ? 0.7 :
      (parameters.payload_forward_offset_m > 0 ? 0.35 : 0.035);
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
      !std::isfinite(parameters.minimum_yaw_hand_separation_m) ||
      parameters.minimum_yaw_hand_separation_m < 0.10 ||
      parameters.minimum_yaw_hand_separation_m > 1.0 ||
      !std::isfinite(parameters.maximum_yaw_step_rad) ||
      parameters.maximum_yaw_step_rad <= 0.0 ||
      !std::isfinite(parameters.payload_forward_offset_m) ||
      parameters.payload_forward_offset_m < 0 || parameters.payload_forward_offset_m > 1 ||
      parameters.maximum_yaw_step_rad > yaw_step_limit ||
      !std::isfinite(parameters.maximum_yaw_step_change_rad) ||
      parameters.maximum_yaw_step_change_rad <= 0.0 ||
      parameters.maximum_yaw_step_change_rad >
          parameters.maximum_yaw_step_rad ||
      !std::isfinite(parameters.maximum_cumulative_yaw_rad) ||
      parameters.maximum_cumulative_yaw_rad <
          parameters.maximum_yaw_step_rad ||
      parameters.maximum_cumulative_yaw_rad > heading_limit ||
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
  const bool yaw_supported =
      parameters_.yaw_gate.enabled
          ? std::abs(command.z()) <=
                parameters_.yaw_gate.maximum_yaw_rate_rad_per_sec +
                    unsupported_component_tolerance
          : std::abs(command.z()) <=
                unsupported_component_tolerance;
  return std::abs(command.y()) <=
             unsupported_component_tolerance &&
         yaw_supported &&
         command.x() >= (parameters_.allow_backward_steps
                             ? -parameters_.maximum_forward_velocity_mps
                             : -unsupported_component_tolerance) &&
         command.x() <= parameters_.maximum_forward_velocity_mps;
}

bool InteractionGuidedFootstepAdjuster::commandIsActive(
    const Eigen::Vector3d& command) const {
  const double speed = parameters_.allow_backward_steps ? std::abs(command.x()) : command.x();
  return speed > parameters_.command_deadband_mps;
}

bool InteractionGuidedFootstepAdjuster::handInteractionInputIsValid() const {
  if (!hand_interaction_input_.valid ||
      !hand_interaction_input_.left_displacement_world_m.allFinite() ||
      !hand_interaction_input_.right_displacement_world_m.allFinite()) {
    return false;
  }

  if (parameters_.yaw_gate.enabled &&
      (!hand_interaction_input_.use_pair_yaw_moment ||
       !std::isfinite(
           hand_interaction_input_.pair_yaw_moment_nm))) {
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
    const double minimum_planar_separation =
        parameters_.yaw_gate.enabled
            ? parameters_.minimum_yaw_hand_separation_m
            : 1.0e-4;
    if (planar_hand_baseline.norm() <
        minimum_planar_separation) {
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

  const auto update_yaw_gate =
      [this, &result](bool valid) {
        CooperativeYawGaitGate::Input gate_input;
        gate_input.valid =
            valid &&
            hand_interaction_input_.use_pair_yaw_moment;
        gate_input.pair_yaw_moment_nm =
            hand_interaction_input_.pair_yaw_moment_nm;
        gate_input.cooperative_yaw_error_rad =
            result.cooperative_yaw_error_rad;
        const auto gate_output = yaw_gate_.update(gate_input);
        result.pair_yaw_moment_nm =
            std::isfinite(gate_input.pair_yaw_moment_nm)
                ? gate_input.pair_yaw_moment_nm
                : 0.0;
        result.yaw_gate_input_valid = gate_output.input_valid;
        result.yaw_gate_active = gate_output.active;
        result.yaw_gate_activated = gate_output.activated;
        result.yaw_gate_deactivated = gate_output.deactivated;
        return gate_output.commanded_wz_rad_per_sec;
      };

  if (!hand_interaction_input_.enabled) {
    (void)update_yaw_gate(false);
    return Eigen::Vector3d::Zero();
  }
  if (!handInteractionInputIsValid() ||
      !isFinitePose(measured_left_foot) ||
      !isFinitePose(measured_right_foot)) {
    result.command_rejected = true;
    (void)update_yaw_gate(false);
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
  const double gated_yaw_rate = update_yaw_gate(true);
  // No in-place turning: thresholded yaw is subordinate to a valid forward
  // cooperative walking command.
  if (command.x() > parameters_.command_deadband_mps) {
    command.z() = gated_yaw_rate;
  }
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

std::deque<FootstepPlanElement>
InteractionGuidedFootstepAdjuster::buildTurningPlanTail(
    const SE3& left_foot,
    const SE3& right_foot,
    Foot first_support_foot,
    double step_length_m,
    double yaw_step_rad,
    int translation_step_count,
    bool include_starting,
    bool align_center_to_support_station,
    bool include_closing_step) const {
  const bool fixed_formation = parameters_.fixed_transport_stance_width_m > 0;
  if (!fixed_formation && std::abs(yaw_step_rad) <= 1.0e-12) {
    return buildStraightPlanTail(
        left_foot,
        right_foot,
        first_support_foot,
        step_length_m,
        translation_step_count,
        include_starting,
        align_center_to_support_station,
        include_closing_step);
  }

  std::deque<FootstepPlanElement> tail;
  const double initial_heading_yaw =
      averageFootYaw(left_foot, right_foot);
  const Eigen::Vector3d initial_forward_axis(
      std::cos(initial_heading_yaw),
      std::sin(initial_heading_yaw),
      0.0);
  const Eigen::Vector3d initial_lateral_axis(
      -std::sin(initial_heading_yaw),
      std::cos(initial_heading_yaw),
      0.0);
  const double signed_measured_step_width =
      (left_foot.p - right_foot.p).dot(
          initial_lateral_axis);
  const double step_width = fixed_formation ? parameters_.fixed_transport_stance_width_m : std::clamp(
      std::abs(signed_measured_step_width),
      parameters_.minimum_step_width_m,
      parameters_.maximum_step_width_m);
  const double left_side_sign =
      signed_measured_step_width >= 0.0 ? 1.0 : -1.0;

  SE3 planned_left = left_foot;
  SE3 planned_right = right_foot;
  Eigen::Vector3d gait_station =
      0.5 * (left_foot.p + right_foot.p);
  gait_station.z() =
      0.5 * (left_foot.p.z() + right_foot.p.z());
  if (align_center_to_support_station) {
    const SE3& support_pose =
        first_support_foot == Foot::LEFT
            ? left_foot
            : right_foot;
    gait_station +=
        (support_pose.p - gait_station).dot(
            initial_forward_axis) *
        initial_forward_axis;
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

  const auto setPoseYaw =
      [](SE3& pose, double target_yaw) {
        const double current_yaw =
            yawFromRotation(pose.R);
        pose.R =
            yawRotation(
                wrapAngle(target_yaw - current_yaw)) *
            pose.R;
      };

  for (int step = 0;
       step < translation_step_count;
       ++step) {
    const SE3& station_foot = support_foot == Foot::LEFT ? planned_left : planned_right;
    const double current_heading = fixed_formation ? yawFromRotation(station_foot.R) :
        averageFootYaw(planned_left, planned_right);
    if (fixed_formation) {
      // The support foot was the last foot to land. Recover the exact station
      // center from its known lateral offset instead of accumulating half-step
      // heading/width errors across opposite turns and repeated replanning.
      const double side = support_foot == Foot::LEFT ? left_side_sign : -left_side_sign;
      const Eigen::Vector3d station_lateral(-std::sin(current_heading), std::cos(current_heading), 0);
      gait_station = station_foot.p - 0.5 * side * step_width * station_lateral;
    }
    const double next_heading =
        current_heading + yaw_step_rad;
    const double travel_heading =
        current_heading + 0.5 * yaw_step_rad;
    const Eigen::Vector3d travel_axis(
        std::cos(travel_heading),
        std::sin(travel_heading),
        0.0);
    const Eigen::Vector3d next_lateral_axis(
        -std::sin(next_heading),
        std::cos(next_heading),
        0.0);
    gait_station += step_length_m * travel_axis;
    // The feet lie behind the payload in each robot's own heading. Subtract
    // the rotation of the lever so both robots transport a common point.
    gait_station.x() += parameters_.payload_forward_offset_m *
        (std::cos(current_heading) - std::cos(next_heading));
    gait_station.y() += parameters_.payload_forward_offset_m *
        (std::sin(current_heading) - std::sin(next_heading));

    if (support_foot == Foot::RIGHT) {
      const double support_yaw =
          yawFromRotation(planned_right.R);
      planned_left.p =
          gait_station +
          0.5 * left_side_sign * step_width *
              next_lateral_axis;
      planned_left.p.z() = left_foot.p.z();
      setPoseYaw(
          planned_left,
          fixed_formation ? next_heading : 2.0 * next_heading - support_yaw);
    } else {
      const double support_yaw =
          yawFromRotation(planned_left.R);
      planned_right.p =
          gait_station -
          0.5 * left_side_sign * step_width *
              next_lateral_axis;
      planned_right.p.z() = right_foot.p.z();
      setPoseYaw(
          planned_right,
          fixed_formation ? next_heading : 2.0 * next_heading - support_yaw);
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
    tail.emplace_back(
        DoubleSupportConfiguration(
            planned_left,
            planned_right,
            support_foot),
        parameters_.swing_foot_height_m,
        parameters_.single_support_duration_msec,
        WalkingState::SingleSupport);

    const double closing_heading =
        averageFootYaw(planned_left, planned_right);
    const Eigen::Vector3d closing_lateral_axis(
        -std::sin(closing_heading),
        std::cos(closing_heading),
        0.0);
    if (support_foot == Foot::RIGHT) {
      planned_left.p =
          gait_station +
          0.5 * left_side_sign * step_width *
              closing_lateral_axis;
      planned_left.p.z() = left_foot.p.z();
      setPoseYaw(
          planned_left,
          yawFromRotation(planned_right.R));
    } else {
      planned_right.p =
          gait_station -
          0.5 * left_side_sign * step_width *
              closing_lateral_axis;
      planned_right.p.z() = right_foot.p.z();
      setPoseYaw(
          planned_right,
          yawFromRotation(planned_left.R));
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

  const auto& initial_candidate_feet =
      candidate.front().getFeetPlacement();
  const double initial_relative_foot_yaw =
      wrapAngle(
          yawFromRotation(
              initial_candidate_feet
                  .getLeftFootConfiguration()
                  .R) -
          yawFromRotation(
              initial_candidate_feet
                  .getRightFootConfiguration()
                  .R));
  int preview_samples = 0;
  for (std::size_t index = 0; index < candidate.size(); ++index) {
    const auto& element = candidate[index];
    const int64_t duration = element.getDuration();
    if (duration < parameters_.mpc_timestep_msec ||
        duration % parameters_.mpc_timestep_msec != 0) {
      return false;
    }
    const auto& left_pose =
        element.getFeetPlacement().getLeftFootConfiguration();
    const auto& right_pose =
        element.getFeetPlacement().getRightFootConfiguration();
    if (!isFinitePose(left_pose) ||
        !isFinitePose(right_pose) ||
        !isProperRotation(left_pose.R) ||
        !isProperRotation(right_pose.R)) {
      return false;
    }
    if (parameters_.yaw_gate.enabled) {
      const double heading_yaw =
          averageFootYaw(left_pose, right_pose);
      const Eigen::Vector3d lateral_axis(
          -std::sin(heading_yaw),
          std::cos(heading_yaw),
          0.0);
      const double stance_width =
          std::abs(
              (left_pose.p - right_pose.p).dot(
                  lateral_axis));
      const double relative_foot_yaw =
          wrapAngle(
              yawFromRotation(left_pose.R) -
              yawFromRotation(right_pose.R));
      const double added_relative_foot_yaw =
          std::abs(
              wrapAngle(
                  relative_foot_yaw -
                  initial_relative_foot_yaw));
      if (stance_width <
              0.5 * parameters_.minimum_step_width_m ||
          stance_width >
              1.25 * parameters_.maximum_step_width_m ||
          added_relative_foot_yaw >
              2.0 * parameters_.maximum_yaw_step_rad +
                  1.0e-8) {
        return false;
      }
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
