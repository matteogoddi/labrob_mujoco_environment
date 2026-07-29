#include <hrp4_locomotion/CooperativeYawGaitGate.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace labrob {

CooperativeYawGaitGate::CooperativeYawGaitGate() {
  validateParameters(parameters_);
}

CooperativeYawGaitGate::CooperativeYawGaitGate(
    const Parameters& parameters)
    : parameters_(parameters) {
  validateParameters(parameters_);
}

void CooperativeYawGaitGate::reset() {
  active_ = false;
}

void CooperativeYawGaitGate::setParameters(
    const Parameters& parameters) {
  validateParameters(parameters);
  parameters_ = parameters;
  reset();
}

const CooperativeYawGaitGate::Parameters&
CooperativeYawGaitGate::getParameters() const {
  return parameters_;
}

CooperativeYawGaitGate::Output CooperativeYawGaitGate::update(
    const Input& input) {
  Output output;
  output.input_valid =
      input.valid &&
      std::isfinite(input.pair_yaw_moment_nm) &&
      std::isfinite(input.cooperative_yaw_error_rad);

  if (!parameters_.enabled || !output.input_valid) {
    output.deactivated = active_;
    active_ = false;
    return output;
  }

  const double absolute_moment_nm =
      std::abs(input.pair_yaw_moment_nm);
  if (!active_ &&
      absolute_moment_nm >=
          parameters_.activation_moment_threshold_nm) {
    active_ = true;
    output.activated = true;
  } else if (
      active_ &&
      absolute_moment_nm <=
          parameters_.deactivation_moment_threshold_nm) {
    active_ = false;
    output.deactivated = true;
  }

  output.active = active_;
  if (!active_) {
    return output;
  }

  const double absolute_yaw_error_rad =
      std::abs(input.cooperative_yaw_error_rad);
  if (absolute_yaw_error_rad <=
      parameters_.yaw_error_deadband_rad) {
    return output;
  }

  const double effective_yaw_error_rad =
      std::copysign(
          absolute_yaw_error_rad -
              parameters_.yaw_error_deadband_rad,
          input.cooperative_yaw_error_rad);
  const double unconstrained_yaw_rate_rad_per_sec =
      parameters_.yaw_error_kp_per_sec *
      effective_yaw_error_rad;
  output.commanded_wz_rad_per_sec = std::clamp(
      unconstrained_yaw_rate_rad_per_sec,
      -parameters_.maximum_yaw_rate_rad_per_sec,
      parameters_.maximum_yaw_rate_rad_per_sec);
  return output;
}

void CooperativeYawGaitGate::validateParameters(
    const Parameters& parameters) {
  if (!std::isfinite(parameters.activation_moment_threshold_nm) ||
      !std::isfinite(parameters.deactivation_moment_threshold_nm) ||
      parameters.deactivation_moment_threshold_nm < 0.0 ||
      parameters.activation_moment_threshold_nm <=
          parameters.deactivation_moment_threshold_nm) {
    throw std::invalid_argument(
        "CooperativeYawGaitGate moment thresholds must be finite and "
        "satisfy enter > exit >= 0");
  }

  if (!std::isfinite(parameters.yaw_error_deadband_rad) ||
      parameters.yaw_error_deadband_rad < 0.0) {
    throw std::invalid_argument(
        "CooperativeYawGaitGate yaw-error deadband must be finite and "
        "non-negative");
  }

  if (!std::isfinite(parameters.yaw_error_kp_per_sec) ||
      parameters.yaw_error_kp_per_sec <= 0.0) {
    throw std::invalid_argument(
        "CooperativeYawGaitGate yaw-error gain must be finite and positive");
  }

  if (!std::isfinite(parameters.maximum_yaw_rate_rad_per_sec) ||
      parameters.maximum_yaw_rate_rad_per_sec <= 0.0) {
    throw std::invalid_argument(
        "CooperativeYawGaitGate maximum yaw rate must be finite and "
        "positive");
  }
}

}  // namespace labrob
