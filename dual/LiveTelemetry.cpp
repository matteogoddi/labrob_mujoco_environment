#include "LiveTelemetry.hpp"
#include "TransportController.hpp"

#include <hrp4_locomotion/WalkingData.hpp>
#include <json/json.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

namespace transport {
namespace {
using Vec = Eigen::Vector3d;
using VectorMap = Eigen::Map<const Vec>;
using RotationMap = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>;

int named(const mjModel* m, mjtObj kind, const std::string& name) {
  const int index = mj_name2id(m, kind, name.c_str());
  if (index < 0) throw std::runtime_error("Missing telemetry object " + name);
  return index;
}

Json::Value xyz(const Vec& v) {
  Json::Value a(Json::arrayValue);
  for (int i = 0; i < 3; ++i) a.append(v[i]);
  return a;
}

Json::Value pose(const mjData* d, int body) {
  auto a = xyz(VectorMap(d->xpos + 3 * body));
  const auto* q = d->xquat + 4 * body;
  for (int i : {1, 2, 3, 0}) a.append(q[i]);
  return a;
}

struct RobotView {
  int pelvis, waist_q;
  std::array<int, 2> feet;
  std::vector<std::pair<std::string, int>> joints;
  Vec origin;
  Eigen::Matrix3d orientation;

  RobotView(const mjModel* m, const std::string& prefix) {
    pelvis = named(m, mjOBJ_BODY, prefix + "pelvis");
    waist_q = m->jnt_qposadr[named(m, mjOBJ_JOINT, prefix + "waist_yaw_joint")];
    feet = {named(m, mjOBJ_BODY, prefix + "left_ankle_roll_link"),
            named(m, mjOBJ_BODY, prefix + "right_ankle_roll_link")};
    const int key = named(m, mjOBJ_KEY, "pregrasp");
    const double* q = m->key_qpos + key*m->nq + m->jnt_qposadr[m->body_jntadr[pelvis]];
    origin = Vec(q[0], q[1], 0);
    const auto r = Eigen::Quaterniond(q[3], q[4], q[5], q[6]).toRotationMatrix();
    orientation = Eigen::AngleAxisd(std::atan2(r(1,0), r(0,0)), Vec::UnitZ());
    for (int j = 0; j < m->njnt; ++j) {
      const auto* name = mj_id2name(m, mjOBJ_JOINT, j);
      if (name && m->jnt_type[j] != mjJNT_FREE && std::strncmp(name, prefix.c_str(), prefix.size()) == 0)
        joints.emplace_back(name + prefix.size(), m->jnt_qposadr[j]);
    }
  }

  Json::Value footsteps(const labrob::WalkingData& walking) const {
    // Every single support swings the opposite foot into the next placement.
    Json::Value out(Json::arrayValue);
    const auto& phases = walking.footstep_plan;
    for (size_t i = 0; i + 1 < phases.size() && out.size() < 12; ++i) {
      if (phases[i].getWalkingState() != labrob::WalkingState::SingleSupport) continue;
      const bool left = phases[i].getFeetPlacement().getSupportFoot() == labrob::Foot::RIGHT;
      const auto& next = phases[i+1].getFeetPlacement();
      const auto& foot = left ? next.getLeftFootConfiguration() : next.getRightFootConfiguration();
      const Vec p = orientation * foot.p + origin;
      const Eigen::Matrix3d r = orientation * foot.R;
      Json::Value step(Json::arrayValue);
      step.append(left ? 0 : 1);
      for (int axis = 0; axis < 3; ++axis) step.append(p[axis]);
      step.append(std::atan2(r(1,0), r(0,0)));
      out.append(std::move(step));
    }
    return out;
  }
};

struct GroundWrench {
  Vec force = Vec::Zero(), moment = Vec::Zero(); // world origin, z=0 ground plane
  Vec pressureCentre() const { return Vec(-moment.y()/force.z(), moment.x()/force.z(), 0); }
};
}  // namespace

struct LiveTelemetry::Impl {
  const mjModel* m;
  int box, floor;
  std::array<RobotView, 2> robots;
  sockaddr_un destination{};
  int fd = -1;
  uint64_t sent = 0, dropped = 0;
  std::chrono::steady_clock::time_point last_sample{};
  Json::StreamWriterBuilder writer;

  Impl(const std::string& path, const mjModel* model) : m(model),
      box(named(m, mjOBJ_BODY, "carry_box")), floor(named(m, mjOBJ_GEOM, "floor")),
      robots{RobotView(m, "r1_"), RobotView(m, "r2_")} {
    if (path.size() >= sizeof(destination.sun_path))
      throw std::invalid_argument("Telemetry socket path too long");
    destination.sun_family = AF_UNIX;
    std::memcpy(destination.sun_path, path.c_str(), path.size()+1);
    writer["indentation"] = "";
    writer["precision"] = 9;
    fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) throw std::runtime_error(std::string("Telemetry socket: ") + std::strerror(errno));
  }
  ~Impl() {
    ::close(fd);
    std::cerr << "Observer datagrams sent=" << sent << " dropped=" << dropped << '\n';
  }

  std::array<GroundWrench, 4> ground(const mjData* d) const {
    std::array<GroundWrench, 4> loads;
    for (int i = 0; i < d->ncon; ++i) {
      const auto& c = d->contact[i];
      if (c.efc_address < 0 || c.geom1 < 0 || c.geom2 < 0 || (c.geom1 != floor && c.geom2 != floor)) continue;
      const bool floor_first = c.geom1 == floor;
      const int body = m->geom_bodyid[floor_first ? c.geom2 : c.geom1];
      for (size_t j = 0; j < loads.size(); ++j) {
        if (robots[j/2].feet[j%2] != body) continue;
        double w[6];
        mj_contactForce(m, d, i, w);
        const double sign = floor_first ? 1 : -1;
        const RotationMap rot(c.frame);
        const Vec f = sign * rot.transpose() * VectorMap(w);
        loads[j].force += f;
        loads[j].moment += VectorMap(c.pos).cross(f) + sign * rot.transpose() * VectorMap(w+3);
      }
    }
    return loads;
  }
};

LiveTelemetry::LiveTelemetry(const std::string& path, const mjModel* model) {
  if (!path.empty()) impl_ = std::make_unique<Impl>(path, model);
}
LiveTelemetry::~LiveTelemetry() = default;

bool LiveTelemetry::due(int tick) const {
  if (!impl_) return false;
  // Keep the display fed even if the solver is slower than real time. Under
  // light load sample every four ticks; under load use the next fresh state.
  const auto now = std::chrono::steady_clock::now();
  if (tick % 4 && now - impl_->last_sample < std::chrono::milliseconds(6)) return false;
  impl_->last_sample = now;
  return true;
}

void LiveTelemetry::publish(const mjData* d, const TransportController& follower,
    const TransportController& leader, const std::array<HandContact, 4>& hands,
    double yaw, bool crg) {
  auto& state = *impl_;
  Json::Value snapshot;
  snapshot["v"] = 1;
  snapshot["t"] = d->time;
  snapshot["box"] = pose(d, state.box);
  snapshot["crg"] = crg;
  snapshot["crg_yaw"] = yaw;
  const auto loads = state.ground(d);
  for (int r = 0; r < 2; ++r) {
    const auto& robot = state.robots[r];
    Json::Value obs;
    obs["base"] = pose(d, robot.pelvis);
    obs["waist"] = d->qpos[robot.waist_q];
    for (const auto& joint : robot.joints) obs["joints"][joint.first] = d->qpos[joint.second];
    const auto& controller = r == 0 ? follower : leader;
    const auto& walking = controller.walkingData();
    const auto control = controller.observation();
    const auto position = [&](const Vec& local) { return xyz(robot.origin + robot.orientation * local); };
    const auto phase = walking.footstep_plan.empty() ? labrob::WalkingState::Init : walking.getWalkingState();
    obs["phase"] = labrob::to_string(phase);
    obs["support"] = walking.footstep_plan.empty() ? "unknown" : "both";
    if (phase == labrob::WalkingState::SingleSupport)
      obs["support"] = walking.footstep_plan.front().getFeetPlacement().getSupportFoot() == labrob::Foot::LEFT ? "left" : "right";
    obs["mpc_status"] = control.mpc_status;
    obs["zmp_plan_dt"] = control.mpc_period;
    obs["zmp_command"] = control.command ? position(control.command->zmp_pos_) : Json::Value();
    obs["com_command"] = control.command ? position(control.command->com_pos_) : Json::Value();
    obs["zmp_mpc_origin"] = control.initial ? position(control.initial->zmp_pos_) : Json::Value();
    obs["com_mpc_origin"] = control.initial ? position(control.initial->com_pos_) : Json::Value();
    auto& zmp_plan = obs["zmp_plan"] = Json::Value(Json::arrayValue);
    auto& com_plan = obs["com_plan"] = Json::Value(Json::arrayValue);
    for (const auto& step : control.horizon) {
      zmp_plan.append(position(step.zmp_pos_));
      com_plan.append(position(step.com_pos_));
    }
    GroundWrench total;
    for (int side = 0; side < 2; ++side) {
      obs["hands"].append(xyz(hands[2*r+side].force));
      const auto& w = loads[2*r+side];
      total.force += w.force;
      total.moment += w.moment;
      Json::Value foot;
      foot["p"] = xyz(w.force.z() > 1 ? w.pressureCentre() : Vec(VectorMap(d->xpos + 3*robot.feet[side])));
      foot["f"] = xyz(w.force);
      const auto& wbc = control.wbc[side];
      const auto& estimated = control.residual[side];
      foot["wbc_p"] = wbc ? position(wbc->point) : Json::Value();
      foot["wbc_f"] = wbc ? xyz(robot.orientation * wbc->force) : Json::Value();
      foot["estimated_p"] = estimated ? position(estimated->point) : Json::Value();
      foot["estimated_f"] = estimated ? xyz(robot.orientation * estimated->force) : Json::Value();
      obs["feet"].append(std::move(foot));
    }
    obs["zmp"] = total.force.z() > 1 ? xyz(total.pressureCentre()) : Json::Value();
    obs["plan"] = robot.footsteps(walking);
    snapshot["robots"].append(std::move(obs));
  }
  const auto packet = Json::writeString(state.writer, snapshot);
  const auto n = ::sendto(state.fd, packet.data(), packet.size(), MSG_DONTWAIT | MSG_NOSIGNAL,
                          reinterpret_cast<const sockaddr*>(&state.destination), sizeof(state.destination));
  if (n >= 0) ++state.sent;
  else ++state.dropped;
}
}  // namespace transport
