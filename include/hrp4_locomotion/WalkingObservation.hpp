#pragma once

#include <hrp4_locomotion/LIPState.hpp>
#include <array>
#include <optional>
#include <vector>

namespace labrob {

// Controller coordinates, fixed at the robot's initial heading and position.
struct WalkingObservation {
  struct Force {
    Eigen::Vector3d point;
    Eigen::Vector3d force;
  };
  int mpc_status = -1;
  double mpc_period = 0.0;
  std::optional<LIPState> initial;
  std::optional<LIPState> command;
  std::vector<LIPState> horizon;
  std::array<std::optional<Force>, 2> wbc, residual;
};

}  // namespace labrob
