#ifndef LABROB_WRIST_ADMITTANCE_STATE_HPP_
#define LABROB_WRIST_ADMITTANCE_STATE_HPP_

#include <Eigen/Geometry>

namespace labrob {

// Translation of the wrist frame origin, expressed in world axes. Velocity is
// J_LOCAL_WORLD_ALIGNED(q) * qdot, not a difference of commanded positions.
struct WristMotion {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
  bool allFinite() const {
    return position.allFinite() && velocity.allFinite() && acceleration.allFinite();
  }
};

struct MeasuredWristState {
  WristMotion actual;
  WristMotion nominal;
  bool allFinite() const { return actual.allFinite() && nominal.allFinite(); }
};

// Planned CoM translation and torso orientation BEFORE compliance is added.
// A fixed lever arm in this frame follows nominal walking, not actual sway.
struct NominalBodyMotion {
  WristMotion origin;
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d angular_acceleration = Eigen::Vector3d::Zero();
  bool valid = false;

  NominalBodyMotion advanced(double dt) const {
    NominalBodyMotion result = *this;
    result.origin.position += dt * origin.velocity +
        0.5 * dt * dt * origin.acceleration;
    result.origin.velocity += dt * origin.acceleration;
    const Eigen::Vector3d increment = dt * angular_velocity +
        0.5 * dt * dt * angular_acceleration;
    const double angle = increment.norm();
    if (angle > 1e-12) {
      result.rotation = Eigen::AngleAxisd(angle, increment / angle) * rotation;
    }
    result.angular_velocity += dt * angular_acceleration;
    return result;
  }

  WristMotion wrist(const Eigen::Vector3d& lever) const {
    const Eigen::Vector3d r = rotation * lever;
    WristMotion result;
    result.position = origin.position + r;
    result.velocity = origin.velocity + angular_velocity.cross(r);
    result.acceleration = origin.acceleration + angular_acceleration.cross(r) +
        angular_velocity.cross(angular_velocity.cross(r));
    return result;
  }
};

}  // namespace labrob
#endif
