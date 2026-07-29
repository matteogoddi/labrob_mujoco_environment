#include <hrp4_locomotion/CollaborativeTransportForceProfile.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

bool isFinite(double value) {
  return std::isfinite(value);
}

double quinticSmoothstep(double progress) {
  const double u = std::clamp(progress, 0.0, 1.0);
  return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

}  // namespace

namespace labrob {

CollaborativeTransportForceProfile::
    CollaborativeTransportForceProfile()
    : CollaborativeTransportForceProfile(Parameters()) {}

CollaborativeTransportForceProfile::
    CollaborativeTransportForceProfile(
        const Parameters& parameters) {
  setParameters(parameters);
}

void CollaborativeTransportForceProfile::setParameters(
    const Parameters& parameters) {
  validateParameters(parameters);
  parameters_ = parameters;
}

const CollaborativeTransportForceProfile::Parameters&
CollaborativeTransportForceProfile::getParameters() const {
  return parameters_;
}

CollaborativeTransportForceProfile::Sample
CollaborativeTransportForceProfile::evaluate(
    double elapsed_sec) const {
  if (!isFinite(elapsed_sec)) {
    throw std::invalid_argument(
        "Collaborative transport profile time must be finite");
  }

  const double canonical_time_sec = std::max(0.0, elapsed_sec);
  const double mean = parameters_.mean_force_newton;
  const double high =
      mean + parameters_.variation_amplitude_newton;
  const double low =
      mean - parameters_.variation_amplitude_newton;

  Sample sample;
  double unconstrained_force_newton = mean;
  double phase_start_sec = 0.0;
  double phase_end_sec = parameters_.initial_hold_sec;
  if (canonical_time_sec < phase_end_sec) {
    sample.phase_index = 0;
    sample.phase_progress =
        canonical_time_sec / parameters_.initial_hold_sec;
  } else {
    phase_start_sec = phase_end_sec;
    phase_end_sec += parameters_.rise_sec;
    if (canonical_time_sec < phase_end_sec) {
      sample.phase_index = 1;
      sample.phase_progress =
          (canonical_time_sec - phase_start_sec) /
          parameters_.rise_sec;
      unconstrained_force_newton =
          mean +
          (high - mean) *
              quinticSmoothstep(sample.phase_progress);
    } else {
      phase_start_sec = phase_end_sec;
      phase_end_sec += parameters_.high_hold_sec;
      if (canonical_time_sec < phase_end_sec) {
        sample.phase_index = 2;
        sample.phase_progress =
            (canonical_time_sec - phase_start_sec) /
            parameters_.high_hold_sec;
        unconstrained_force_newton = high;
      } else {
        phase_start_sec = phase_end_sec;
        phase_end_sec += parameters_.high_to_low_sec;
        if (canonical_time_sec < phase_end_sec) {
          sample.phase_index = 3;
          sample.phase_progress =
              (canonical_time_sec - phase_start_sec) /
              parameters_.high_to_low_sec;
          unconstrained_force_newton =
              high +
              (low - high) *
                  quinticSmoothstep(sample.phase_progress);
        } else {
          phase_start_sec = phase_end_sec;
          phase_end_sec += parameters_.low_hold_sec;
          if (canonical_time_sec < phase_end_sec) {
            sample.phase_index = 4;
            sample.phase_progress =
                (canonical_time_sec - phase_start_sec) /
                parameters_.low_hold_sec;
            unconstrained_force_newton = low;
          } else {
            phase_start_sec = phase_end_sec;
            phase_end_sec += parameters_.recovery_sec;
            if (canonical_time_sec < phase_end_sec) {
              sample.phase_index = 5;
              sample.phase_progress =
                  (canonical_time_sec - phase_start_sec) /
                  parameters_.recovery_sec;
              unconstrained_force_newton =
                  low +
                  (mean - low) *
                      quinticSmoothstep(sample.phase_progress);
            } else {
              sample.phase_index = 6;
              sample.phase_progress = 1.0;
              unconstrained_force_newton = mean;
            }
          }
        }
      }
    }
  }

  const double force_newton = std::clamp(
      unconstrained_force_newton,
      parameters_.minimum_force_newton,
      parameters_.maximum_force_newton);
  sample.left_fx_newton = force_newton;
  sample.right_fx_newton = force_newton;
  sample.saturated =
      std::abs(force_newton - unconstrained_force_newton) > 1.0e-12;
  return sample;
}

double CollaborativeTransportForceProfile::
    unconstrainedMinimumForceNewtons() const {
  return parameters_.mean_force_newton -
         parameters_.variation_amplitude_newton;
}

double CollaborativeTransportForceProfile::
    unconstrainedMaximumForceNewtons() const {
  return parameters_.mean_force_newton +
         parameters_.variation_amplitude_newton;
}

double CollaborativeTransportForceProfile::
    minimumProfileDurationSec() const {
  return parameters_.initial_hold_sec +
         parameters_.rise_sec +
         parameters_.high_hold_sec +
         parameters_.high_to_low_sec +
         parameters_.low_hold_sec +
         parameters_.recovery_sec;
}

void CollaborativeTransportForceProfile::validateParameters(
    const Parameters& parameters) {
  const double values[] = {
      parameters.mean_force_newton,
      parameters.variation_amplitude_newton,
      parameters.initial_hold_sec,
      parameters.rise_sec,
      parameters.high_hold_sec,
      parameters.high_to_low_sec,
      parameters.low_hold_sec,
      parameters.recovery_sec,
      parameters.minimum_force_newton,
      parameters.maximum_force_newton,
  };
  for (const double value : values) {
    if (!isFinite(value)) {
      throw std::invalid_argument(
          "Collaborative transport force parameters must be finite");
    }
  }
  if (parameters.mean_force_newton < 0.0 ||
      parameters.variation_amplitude_newton <= 0.0 ||
      parameters.initial_hold_sec <= 0.0 ||
      parameters.rise_sec <= 0.0 ||
      parameters.high_hold_sec <= 0.0 ||
      parameters.high_to_low_sec <= 0.0 ||
      parameters.low_hold_sec <= 0.0 ||
      parameters.recovery_sec <= 0.0 ||
      parameters.minimum_force_newton < 0.0 ||
      parameters.maximum_force_newton <=
          parameters.minimum_force_newton) {
    throw std::invalid_argument(
        "Collaborative transport force parameters require non-negative "
        "mean, positive variation/phase durations, and min < max");
  }
}

}  // namespace labrob
