#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace transport {

struct HandContact {
  Eigen::Vector3d force = Eigen::Vector3d::Zero();
  Eigen::Vector3d moment = Eigen::Vector3d::Zero();
  double slip = 0.0;  // 3-D displacement of nominally coincident grasp and rail sites [m].
  int points = 0;
  bool pinched = false;
  double min_jaw_normal = 0.0;  // Smaller opposing jaw load along its slide axis [N].
  double max_jaw_friction_fraction = 0.0;  // Tangential translation only, on compression faces.
};

class Grasp {
 public:
  explicit Grasp(const mjModel* model) : model_(model) {
    box_ = id(mjOBJ_BODY, "carry_box");
    const std::array<std::string, 4> names = {"r1_left", "r1_right", "r2_left", "r2_right"};
    for (size_t i = 0; i < names.size(); ++i) {
      auto& hand = hands_[i];
      const auto& name = names[i];
      hand.wrist = id(mjOBJ_BODY, name + "_wrist_yaw_link");
      hand.grip = id(mjOBJ_SITE, name + "_grip_center");
      hand.rail = id(mjOBJ_SITE, name + "_rail_center");
      for (int j = 0; j < 2; ++j) {
        const auto jaw = name + (j == 0 ? "_jaw_plus" : "_jaw_minus");
        hand.actuator[j] = id(mjOBJ_ACTUATOR, jaw);
        hand.pad[j] = id(mjOBJ_GEOM, jaw + "_pad");
        hand.slide[j] = id(mjOBJ_JOINT, jaw);
      }
    }
  }

  void command(mjData* data, double closure = 1.0) const {
    // At 15 mm target and 8 mm contact travel, nominal preload is 12.6 N per jaw.
    const double position = 0.015 * std::clamp(closure, 0.0, 1.0);
    for (const auto& hand : hands_)
      for (int actuator : hand.actuator)
        data->ctrl[actuator] = position;
  }

  // r1 left/right, then r2 left/right. World axes, moment about the wrist joint
  // origin. Positive force points FROM the contacted object INTO the robot.
  std::array<HandContact, 4> read(const mjData* data) const {
    std::array<HandContact, 4> out{};
    struct JawLoad {
      double compression = 0.0;
      double normal = 0.0;
      double tangential_equivalent = 0.0;
    };
    std::array<std::array<JawLoad, 2>, 4> loads{};
    using Vec = Eigen::Map<const Eigen::Matrix<mjtNum, 3, 1>>;
    using Mat = Eigen::Map<const Eigen::Matrix<mjtNum, 3, 3, Eigen::RowMajor>>;
    for (size_t i = 0; i < hands_.size(); ++i) {
      out[i].slip = (Vec(data->site_xpos + 3 * hands_[i].grip)
                    - Vec(data->site_xpos + 3 * hands_[i].rail)).norm();
    }
    for (int k = 0; k < data->ncon; ++k) {
      const auto& contact = data->contact[k];
      const int g1 = contact.geom1, g2 = contact.geom2;
      if (g1 < 0 || g2 < 0 || contact.efc_address < 0) continue;
      const bool box_first = model_->geom_bodyid[g1] == box_;
      if (!box_first && model_->geom_bodyid[g2] != box_) continue;
      const int pad = box_first ? g2 : g1;
      for (size_t i = 0; i < hands_.size(); ++i) {
        const auto& hand = hands_[i];
        const int jaw = pad == hand.pad[0] ? 0 : 1;
        if (pad != hand.pad[jaw]) continue;
        mjtNum local[6]{};
        mj_contactForce(model_, data, k, local);
        if (local[0] <= 0.0) continue;
        // MuJoCo reports the wrench on geom2, in the row-oriented contact frame.
        const double sign = box_first ? 1.0 : -1.0;
        const Eigen::Vector3d force = sign * Mat(contact.frame).transpose() * Vec(local);
        const Eigen::Vector3d torque = sign * Mat(contact.frame).transpose() * Vec(local + 3);
        const Eigen::Vector3d arm = Vec(contact.pos) - Vec(data->xpos + 3 * hand.wrist);
        out[i].force += force;
        out[i].moment += torque + arm.cross(force);
        ++out[i].points;
        // A pad against an end collar can transmit force without compressing
        // the grip. Count a pinch only if both contact normals oppose closure.
        const double normal_alignment =
            sign * Vec(contact.frame).dot(Vec(data->xaxis + 3 * hand.slide[jaw]));
        if (normal_alignment < -0.5) {
          auto& load = loads[i][jaw];
          load.compression -= normal_alignment * local[0];
          load.normal += local[0];
          // Sum each contact's anisotropic translational friction-cone usage
          // weighted by its normal load. Do not mix in torque or end-stop loads.
          if (contact.dim >= 3 && contact.friction[0] > 0.0 && contact.friction[1] > 0.0)
            load.tangential_equivalent += std::hypot(local[1] / contact.friction[0],
                                                      local[2] / contact.friction[1]);
        }
        break;
      }
    }
    for (size_t i = 0; i < hands_.size(); ++i) {
      out[i].min_jaw_normal = std::min(loads[i][0].compression, loads[i][1].compression);
      out[i].pinched = out[i].min_jaw_normal > 0.0;
      for (const auto& jaw : loads[i])
        if (jaw.normal > 0.0)
          out[i].max_jaw_friction_fraction = std::max(out[i].max_jaw_friction_fraction,
                                                      jaw.tangential_equivalent / jaw.normal);
    }
    return out;
  }

 private:
  struct Hand {
    int wrist, grip, rail;
    std::array<int, 2> actuator, pad, slide;
  };

  int id(mjtObj type, const std::string& name) const {
    const int value = mj_name2id(model_, type, name.c_str());
    if (value < 0) throw std::runtime_error("Transport scene is missing " + name);
    return value;
  }

  const mjModel* model_;
  int box_;
  std::array<Hand, 4> hands_;
};

}  // namespace transport
