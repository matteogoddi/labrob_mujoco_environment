#ifndef LABROB_COLLABORATIVE_TRANSPORT_FORCE_PROFILE_HPP_
#define LABROB_COLLABORATIVE_TRANSPORT_FORCE_PROFILE_HPP_

namespace labrob {

/**
 * Deterministic, symmetric hand-force profile for straight cooperative
 * transport experiments.
 *
 * The profile contains interpretable transport phases: nominal cruise, a
 * smooth increase that represents leader acceleration, a smooth decrease that
 * represents deceleration/correction, and recovery to nominal cruise. Quintic
 * smoothstep transitions make the target C2-continuous. Both hands receive the
 * same target so this profile contains no yaw intent.
 *
 * Loading and unloading envelopes are deliberately kept outside this class:
 * the MuJoCo experiment applies its existing external-force ramp to the target
 * returned here.
 */
class CollaborativeTransportForceProfile {
 public:
  struct Parameters {
    double mean_force_newton = 5.0;
    double variation_amplitude_newton = 0.5;

    // Profile time is relative to the start of the external-force window.
    // The existing outer force ramp loads 0 -> mean during the early portion
    // of initial_hold_sec and unloads mean -> 0 after the profile has
    // recovered to nominal.
    double initial_hold_sec = 5.0;
    double rise_sec = 1.5;
    double high_hold_sec = 1.5;
    double high_to_low_sec = 2.0;
    double low_hold_sec = 1.5;
    double recovery_sec = 1.5;

    double minimum_force_newton = 0.0;
    double maximum_force_newton = 8.0;
  };

  struct Sample {
    double left_fx_newton = 0.0;
    double right_fx_newton = 0.0;
    int phase_index = 0;
    double phase_progress = 0.0;
    bool saturated = false;
  };

  CollaborativeTransportForceProfile();
  explicit CollaborativeTransportForceProfile(
      const Parameters& parameters);

  void setParameters(const Parameters& parameters);
  const Parameters& getParameters() const;

  Sample evaluate(double elapsed_sec) const;

  // Conservative bounds before the configured output clamp is applied.
  double unconstrainedMinimumForceNewtons() const;
  double unconstrainedMaximumForceNewtons() const;
  double minimumProfileDurationSec() const;

 private:
  static void validateParameters(const Parameters& parameters);

  Parameters parameters_;
};

}  // namespace labrob

#endif  // LABROB_COLLABORATIVE_TRANSPORT_FORCE_PROFILE_HPP_
