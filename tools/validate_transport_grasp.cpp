#include "TransportGrasp.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// Static grasp regression in the FULL floating-base scene. The body motors hold
// the initial joint angles with PD and gravity bias; all contacts evolve in MuJoCo.
namespace {

struct JointHold {
  int actuator;
  int qpos;
  int dof;
  double target;
  double kp;
  double kd;
};

std::vector<JointHold> getBodyTargets(const mjModel* model, const mjData* data) {
  std::vector<JointHold> holds;
  for (int a = 0; a < model->nu; ++a) {
    const std::string name = mj_id2name(model, mjOBJ_ACTUATOR, a);
    if (name.find("_jaw_") != std::string::npos) continue;
    const int j = model->actuator_trnid[2 * a];
    const int q = model->jnt_qposadr[j];
    const bool wrist = name.find("wrist") != std::string::npos;
    const bool arm = name.find("shoulder") != std::string::npos || name.find("elbow") != std::string::npos;
    holds.push_back({a, q, model->jnt_dofadr[j], data->qpos[q],
                     wrist ? 22. : (arm ? 65. : 220.), wrist ? 0.55 : (arm ? 1.8 : 4.5)});
  }
  return holds;
}

bool run(const mjModel* model, mjData* data, bool close) {
  const int initial = mj_name2id(model, mjOBJ_KEY, "pregrasp");
  const int box = mj_name2id(model, mjOBJ_BODY, "carry_box");
  if (initial < 0 || box < 0 || model->neq != 0) return false;
  mj_resetDataKeyframe(model, data, initial);
  mj_forward(model, data);
  transport::Grasp grasp(model);
  const auto holds = getBodyTargets(model, data);
  double averaged_fz = 0;
  int samples = 0;
  while (data->time < 2.0) {
    for (const JointHold& j : holds) {
      const double pd = j.kp * (j.target - data->qpos[j.qpos]) - j.kd * data->qvel[j.dof];
      data->ctrl[j.actuator] = data->qfrc_bias[j.dof] + std::clamp(pd, -30., 30.);
    }
    grasp.command(data, close ? 1.0 : 0.0);
    mj_step(model, data);
    if (data->time >= 1.5) {
      for (const auto& hand : grasp.read(data)) averaged_fz += hand.force.z();
      ++samples;
    }
  }
  mj_forward(model, data);
  averaged_fz /= samples;
  int pinched = 0;
  double slip = 0.0;
  double weakest_jaw = std::numeric_limits<double>::infinity(), friction_fraction = 0.0;
  for (const auto& hand : grasp.read(data)) {
    if (hand.pinched) ++pinched;
    slip = std::max(slip, hand.slip);
    weakest_jaw = std::min(weakest_jaw, hand.min_jaw_normal);
    friction_fraction = std::max(friction_fraction, hand.max_jaw_friction_fraction);
  }
  const double box_z = data->xpos[3 * box + 2];
  bool floor_contact = false;
  const int floor = mj_name2id(model, mjOBJ_GEOM, "floor");
  for (int k = 0; k < data->ncon; ++k) {
    const mjContact& c = data->contact[k];
    if (c.geom1 < 0 || c.geom2 < 0 || c.efc_address < 0) continue;
    if ((c.geom1 == floor && model->geom_bodyid[c.geom2] == box) ||
        (c.geom2 == floor && model->geom_bodyid[c.geom1] == box)) floor_contact = true;
  }
  std::cout << (close ? "closed" : "open") << " box_z_m=" << box_z << " pinched=" << pinched
            << " max_site_offset_m=" << slip << " mean_hand_fz_N=" << averaged_fz
            << " min_jaw_normal_N=" << weakest_jaw << " max_jaw_friction_fraction=" << friction_fraction
            << " payload_floor_contact=" << floor_contact << '\n';
  const double weight = model->body_mass[box] * model->opt.gravity[2];
  if (close) return !floor_contact && pinched == 4 && weakest_jaw > 1.0 && friction_fraction <= 1.01
                    && slip < 0.012 && std::abs(averaged_fz - weight) < 0.05 * std::abs(weight);
  return floor_contact && pinched == 0 && weakest_jaw == 0.0 && std::abs(averaged_fz) < 0.1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: validate_transport_grasp <generated-scene.xml>\n";
    return 2;
  }
  char error[1024] = {};
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(mj_loadXML(argv[1], nullptr, error, sizeof(error)), mj_deleteModel);
  if (!model) {
    std::cerr << error << '\n';
    return 1;
  }
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data(mj_makeData(model.get()), mj_deleteData);
  const bool closed_pass = run(model.get(), data.get(), true);
  const bool open_pass = run(model.get(), data.get(), false);
  return closed_pass && open_pass ? 0 : 1;
}
