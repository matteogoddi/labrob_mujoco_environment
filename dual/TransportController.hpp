#pragma once

#include <map>
#include <memory>
#include <string>

#include <hrp4_locomotion/JointCommand.hpp>
#include <hrp4_locomotion/RobotState.hpp>
#include <hrp4_locomotion/WalkingObservation.hpp>

namespace labrob { class WalkingData; }

namespace transport {

using Wrench = Eigen::Matrix<double, 6, 1>;

// Coordinates use a gravity-aligned world frame fixed at this robot's initial
// heading. Wrenches are box-on-hand, expressed about the respective wrists.
class TransportController {
 public:
  TransportController(const labrob::RobotState& initial,
                      std::map<std::string, double> armatures, bool follower,
                      double payload_forward_offset_m = 0.52, bool s_course = false);
  ~TransportController();

  // Call once every 2 ms. The command is longitudinal speed (m/s), zero
  // lateral speed, and yaw rate (rad/s), in the walking plan's heading.
  void update(const labrob::RobotState& state, const Eigen::VectorXd& measured_output,
              const Wrench& left_world, const Wrench& right_world,
              const Eigen::Vector3d& gait_command, bool enable_compliance,
              labrob::JointCommand& torque);
  int solverStatus() const;
  labrob::WalkingObservation observation() const;
  const labrob::WalkingData& walkingData() const;
  double torsoYawReference() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace transport
