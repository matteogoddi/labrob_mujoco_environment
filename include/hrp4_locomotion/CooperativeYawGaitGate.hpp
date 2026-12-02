#ifndef LABROB_COOPERATIVE_YAW_GAIT_GATE_HPP_
#define LABROB_COOPERATIVE_YAW_GAIT_GATE_HPP_

namespace labrob {

/**
 * Converts a cooperative hand-pair yaw interaction into a bounded gait yaw
 * command only after the measured yaw moment crosses a hysteretic threshold.
 *
 * The yaw moment decides whether gait rotation is allowed. Its sign is not
 * used to choose the turn direction: the direction and magnitude of the
 * command come from the geometry-consistent cooperative yaw error.
 */
class CooperativeYawGaitGate {
 public:
  struct Parameters {
    // Opt-in so the validated straight-walking behavior remains the default.
    bool enabled = false;

    // Activate at or above the enter threshold and remain active until the
    // moment falls to or below the exit threshold.
    double activation_moment_threshold_nm = 0.55;
    double deactivation_moment_threshold_nm = 0.40;

    // A continuous, deadband-compensated proportional map is used outside the
    // deadband:
    //   wz = kp * sign(error) * (abs(error) - deadband).
    double yaw_error_deadband_rad = 0.002;
    double yaw_error_kp_per_sec = 1.5;
    double maximum_yaw_rate_rad_per_sec = 0.12;
  };

  struct Input {
    bool valid = false;
    double pair_yaw_moment_nm = 0.0;
    double cooperative_yaw_error_rad = 0.0;
  };

  struct Output {
    // True only when input.valid is true and both scalar inputs are finite.
    bool input_valid = false;
    bool active = false;
    bool activated = false;
    bool deactivated = false;
    double commanded_wz_rad_per_sec = 0.0;
  };

  CooperativeYawGaitGate();
  explicit CooperativeYawGaitGate(const Parameters& parameters);

  void reset();

  void setParameters(const Parameters& parameters);
  const Parameters& getParameters() const;

  Output update(const Input& input);

 private:
  static void validateParameters(const Parameters& parameters);

  Parameters parameters_;
  bool active_ = false;
};

}  // namespace labrob

#endif  // LABROB_COOPERATIVE_YAW_GAIT_GATE_HPP_
