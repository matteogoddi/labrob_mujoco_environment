#include <hrp4_locomotion/CooperativeYawGaitGate.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

bool require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    return false;
  }
  return true;
}

bool expectInvalidParameters(
    const labrob::CooperativeYawGaitGate::Parameters& parameters,
    const std::string& message) {
  try {
    labrob::CooperativeYawGaitGate gate(parameters);
  } catch (const std::invalid_argument&) {
    return true;
  }
  std::cerr << "FAIL: " << message << std::endl;
  return false;
}

labrob::CooperativeYawGaitGate::Input makeInput(
    double pair_yaw_moment_nm,
    double cooperative_yaw_error_rad) {
  labrob::CooperativeYawGaitGate::Input input;
  input.valid = true;
  input.pair_yaw_moment_nm = pair_yaw_moment_nm;
  input.cooperative_yaw_error_rad = cooperative_yaw_error_rad;
  return input;
}

}  // namespace

int main() {
  bool ok = true;

  // The default is deliberately disabled, even for a large valid input.
  labrob::CooperativeYawGaitGate default_gate;
  const auto default_output = default_gate.update(makeInput(10.0, 1.0));
  ok &= require(
      default_output.input_valid,
      "a finite enabled input must still be diagnosed as valid");
  ok &= require(
      !default_output.active && !default_output.activated &&
          default_output.commanded_wz_rad_per_sec == 0.0,
      "the default-disabled gate must never produce a yaw command");

  labrob::CooperativeYawGaitGate::Parameters parameters;
  parameters.enabled = true;
  parameters.activation_moment_threshold_nm = 0.60;
  parameters.deactivation_moment_threshold_nm = 0.40;
  parameters.yaw_error_deadband_rad = 0.01;
  parameters.yaw_error_kp_per_sec = 2.0;
  parameters.maximum_yaw_rate_rad_per_sec = 0.20;
  labrob::CooperativeYawGaitGate gate(parameters);

  const auto below_output = gate.update(makeInput(0.59, 0.20));
  ok &= require(
      !below_output.active && !below_output.activated &&
          below_output.commanded_wz_rad_per_sec == 0.0,
      "a moment below the enter threshold must not activate the gate");

  const auto enter_output = gate.update(makeInput(-0.60, 0.06));
  ok &= require(
      enter_output.active && enter_output.activated &&
          !enter_output.deactivated,
      "the absolute moment at the enter threshold must activate the gate");
  ok &= require(
      std::abs(enter_output.commanded_wz_rad_per_sec - 0.10) <
          1.0e-12,
      "the command must use the deadband-compensated yaw error");

  // Moment sign must not override the geometry-derived yaw-error sign.
  const auto negative_error_output =
      gate.update(makeInput(0.50, -0.06));
  ok &= require(
      negative_error_output.active &&
          !negative_error_output.activated &&
          !negative_error_output.deactivated,
      "the gate must remain active inside the hysteresis band");
  ok &= require(
      std::abs(
          negative_error_output.commanded_wz_rad_per_sec + 0.10) <
          1.0e-12,
      "yaw command direction must follow cooperative yaw error");

  const auto deadband_output = gate.update(makeInput(0.50, -0.01));
  ok &= require(
      deadband_output.active &&
          deadband_output.commanded_wz_rad_per_sec == 0.0,
      "yaw error at the deadband boundary must produce zero command");

  const auto positive_saturation_output =
      gate.update(makeInput(0.50, 1.0));
  ok &= require(
      positive_saturation_output.commanded_wz_rad_per_sec == 0.20,
      "positive yaw command must saturate at the maximum rate");
  const auto negative_saturation_output =
      gate.update(makeInput(0.50, -1.0));
  ok &= require(
      negative_saturation_output.commanded_wz_rad_per_sec == -0.20,
      "negative yaw command must saturate at the maximum rate");

  const auto exit_output = gate.update(makeInput(0.40, 0.20));
  ok &= require(
      !exit_output.active && exit_output.deactivated &&
          exit_output.commanded_wz_rad_per_sec == 0.0,
      "the absolute moment at the exit threshold must deactivate the gate");

  // Invalid data is a hard safety release, including from an active state.
  (void)gate.update(makeInput(0.80, 0.10));
  labrob::CooperativeYawGaitGate::Input invalid_input;
  invalid_input.valid = false;
  invalid_input.pair_yaw_moment_nm = 0.80;
  invalid_input.cooperative_yaw_error_rad = 0.10;
  const auto invalid_output = gate.update(invalid_input);
  ok &= require(
      !invalid_output.input_valid && !invalid_output.active &&
          invalid_output.deactivated &&
          invalid_output.commanded_wz_rad_per_sec == 0.0,
      "invalid input must immediately clear an active gate");

  (void)gate.update(makeInput(0.80, 0.10));
  auto nonfinite_input = makeInput(
      std::numeric_limits<double>::quiet_NaN(),
      0.10);
  const auto nonfinite_output = gate.update(nonfinite_input);
  ok &= require(
      !nonfinite_output.input_valid && !nonfinite_output.active &&
          nonfinite_output.deactivated,
      "non-finite input must immediately clear an active gate");

  // reset() must clear history so the hysteresis band cannot retain activity.
  (void)gate.update(makeInput(0.80, 0.10));
  gate.reset();
  const auto reset_output = gate.update(makeInput(0.50, 0.10));
  ok &= require(
      !reset_output.active &&
          reset_output.commanded_wz_rad_per_sec == 0.0,
      "reset must clear the gate's hysteresis state");

  auto invalid_parameters = parameters;
  invalid_parameters.activation_moment_threshold_nm = 0.40;
  ok &= expectInvalidParameters(
      invalid_parameters,
      "equal enter/exit thresholds must be rejected");

  invalid_parameters = parameters;
  invalid_parameters.deactivation_moment_threshold_nm = -0.01;
  ok &= expectInvalidParameters(
      invalid_parameters,
      "a negative exit threshold must be rejected");

  invalid_parameters = parameters;
  invalid_parameters.activation_moment_threshold_nm =
      std::numeric_limits<double>::infinity();
  ok &= expectInvalidParameters(
      invalid_parameters,
      "a non-finite enter threshold must be rejected");

  invalid_parameters = parameters;
  invalid_parameters.yaw_error_deadband_rad = -0.01;
  ok &= expectInvalidParameters(
      invalid_parameters,
      "a negative yaw-error deadband must be rejected");

  invalid_parameters = parameters;
  invalid_parameters.yaw_error_kp_per_sec = 0.0;
  ok &= expectInvalidParameters(
      invalid_parameters,
      "a non-positive yaw-error gain must be rejected");

  invalid_parameters = parameters;
  invalid_parameters.maximum_yaw_rate_rad_per_sec =
      std::numeric_limits<double>::quiet_NaN();
  ok &= expectInvalidParameters(
      invalid_parameters,
      "a non-finite maximum yaw rate must be rejected");

  // setParameters() validates before mutation and resets active state.
  (void)gate.update(makeInput(0.80, 0.10));
  auto updated_parameters = parameters;
  updated_parameters.activation_moment_threshold_nm = 0.70;
  gate.setParameters(updated_parameters);
  const auto after_set_output = gate.update(makeInput(0.65, 0.10));
  ok &= require(
      !after_set_output.active,
      "setParameters must install the new threshold and reset state");

  if (!ok) {
    return EXIT_FAILURE;
  }

  std::cout << "Cooperative yaw gait gate validation passed." << std::endl;
  return EXIT_SUCCESS;
}
