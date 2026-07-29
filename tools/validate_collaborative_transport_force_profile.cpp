#include <hrp4_locomotion/CollaborativeTransportForceProfile.hpp>

#include <cmath>
#include <iostream>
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

}  // namespace

int main() {
  using Profile = labrob::CollaborativeTransportForceProfile;
  constexpr double kTolerance = 1.0e-12;
  bool ok = true;

  Profile profile;
  const auto at_zero = profile.evaluate(0.0);
  ok &= require(
      std::abs(at_zero.left_fx_newton - 5.0) < kTolerance &&
          std::abs(at_zero.right_fx_newton - 5.0) < kTolerance,
      "the default profile must start at its 5 N mean");
  ok &= require(
      std::abs(
          profile.unconstrainedMinimumForceNewtons() - 4.5) <
          kTolerance &&
          std::abs(
              profile.unconstrainedMaximumForceNewtons() - 5.5) <
          kTolerance,
      "the default force bounds must be 4.5--5.5 N");
  ok &= require(
      std::abs(profile.minimumProfileDurationSec() - 13.0) <
          kTolerance,
      "the default varying phases must finish after 13 s");

  const auto high = profile.evaluate(7.0);
  const auto low = profile.evaluate(10.5);
  ok &= require(
      std::abs(high.left_fx_newton - 5.5) < kTolerance &&
          high.phase_index == 2,
      "the high-intent hold must be 5.5 N");
  ok &= require(
      std::abs(low.left_fx_newton - 4.5) < kTolerance &&
          low.phase_index == 4,
      "the low-intent hold must be 4.5 N");

  constexpr double kDtSec = 0.002;
  constexpr double kDurationSec = 24.0;
  double force_sum = 0.0;
  int sample_count = 0;
  for (double time_sec = 0.0;
       time_sec < kDurationSec - 0.5 * kDtSec;
       time_sec += kDtSec) {
    const auto sample = profile.evaluate(time_sec);
    ok &= require(
        std::isfinite(sample.left_fx_newton) &&
            std::isfinite(sample.right_fx_newton),
        "all generated forces must be finite");
    ok &= require(
        std::abs(
            sample.left_fx_newton -
            sample.right_fx_newton) < kTolerance,
        "the straight profile must remain exactly bimanually symmetric");
    ok &= require(
        sample.left_fx_newton >= 4.5 - kTolerance &&
            sample.left_fx_newton <= 5.5 + kTolerance,
        "the default profile must stay within its force bounds");
    ok &= require(
        !sample.saturated,
        "the default profile must not use its emergency clamp");
    force_sum += sample.left_fx_newton;
    ++sample_count;
  }
  ok &= require(
      std::abs(force_sum / sample_count - 5.0) < 1.0e-9,
      "the complete phased experiment must retain a 5 N time mean");

  bool invalid_rejected = false;
  try {
    auto invalid = Profile::Parameters();
    invalid.rise_sec = 0.0;
    Profile rejected(invalid);
    (void)rejected;
  } catch (const std::invalid_argument&) {
    invalid_rejected = true;
  }
  ok &= require(
      invalid_rejected,
      "non-positive transition durations must be rejected");

  if (!ok) {
    return 1;
  }
  std::cout
      << "Collaborative transport force profile validation passed."
      << std::endl;
  return 0;
}
