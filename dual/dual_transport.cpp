#include "TransportController.hpp"
#include "LiveTelemetry.hpp"
#include <TransportGrasp.hpp>
#include "TransportViewer.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Vec3 = Eigen::Vector3d;
using VecMap = Eigen::Map<const Vec3>;
using RotMap = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>;
constexpr double control_period = 0.002;
constexpr double walk_start = 2.2;
constexpr double arc_walk_end = 14.0;
constexpr double s_walk_end = 49.3;
constexpr double follower_delay = 0.65; // s, legacy arc only, same in both comparison trials
constexpr double transport_speed = 0.028; // m/s at the midpoint
constexpr double turn_rate = 0.024; // rad/s
constexpr std::array<const char*, 4> hands = {"fl", "fr", "ll", "lr"};

constexpr char usage[] =
    "Usage: dual_transport --output CSV [--scene PATH] [--crg on|off] [--course s|arc] [--duration SEC] [--poses CSV] [--telemetry-socket PATH] [--viewer] [--render-hz HZ]";

struct Options {
    std::string scene = DUAL_TRANSPORT_SCENE, output, poses, telemetry_socket;
    bool crg = true, viewer = false, s_course = true;
    double duration = 0.0, render_hz = 100.0;
};

Options options(int argc, char** argv) {
    Options out;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--viewer") {
            out.viewer = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i];
        if (key == "--crg" && (value == "on" || value == "off")) out.crg = value == "on";
        else if (key == "--course" && (value == "s" || value == "arc")) out.s_course = value == "s";
        else if (key == "--scene") out.scene = value;
        else if (key == "--output") out.output = value;
        else if (key == "--poses") out.poses = value;
        else if (key == "--telemetry-socket") out.telemetry_socket = value;
        else if (key == "--render-hz") {
            size_t end = 0;
            out.render_hz = std::stod(value, &end);
            if (end != value.size() || !std::isfinite(out.render_hz) || out.render_hz < 1 || out.render_hz > 500)
                throw std::invalid_argument("Render rate must be between 1 and 500 Hz");
        } else if (key == "--duration") {
            size_t end = 0;
            out.duration = std::stod(value, &end);
            if (end != value.size() || !std::isfinite(out.duration) || out.duration <= 0
                || out.duration >= (std::numeric_limits<int>::max() - 1) * control_period)
                throw std::invalid_argument("Duration is outside the supported positive range");
        } else throw std::invalid_argument("Invalid argument " + key + " " + value);
    }
    if (out.duration == 0) out.duration = out.s_course ? 55.0 : 18.0;
    if (out.scene.empty() || out.output.empty())
        throw std::invalid_argument(usage);
    if (!out.poses.empty() && out.poses == out.output)
        throw std::invalid_argument("Pose and telemetry outputs must use different filenames");
    return out;
}

int requireId(const mjModel* m, mjtObj kind, const std::string& name) {
    const int id = mj_name2id(m, kind, name.c_str());
    if (id < 0) throw std::runtime_error("Missing scene object " + name);
    return id;
}

struct Motor {
    std::string name;
    int actuator, q, v;
};

struct Foot {
    int body;
    double normal_load = 0;
};

// Each WBC sees its own initial heading and planar origin. Body-local base
// twists need no change of basis when the inertial coordinate system changes.
struct Robot {
    int pelvis;
    int root_q, root_v;
    std::array<int, 2> wrists;
    std::array<Foot, 2> feet;
    std::vector<Motor> motors;
    std::map<std::string, double> armatures;
    Eigen::Quaterniond local_from_world;
    Vec3 origin;

    Robot(const mjModel* m, const mjData* d, const std::string& prefix) {
        pelvis = requireId(m, mjOBJ_BODY, prefix + "pelvis");
        const int joint = m->body_jntadr[pelvis];
        if (joint < 0 || m->jnt_type[joint] != mjJNT_FREE)
            throw std::runtime_error(prefix + "pelvis requires a free joint");
        root_q = m->jnt_qposadr[joint];
        root_v = m->jnt_dofadr[joint];
        origin = VecMap(d->qpos + root_q);
        origin.z() = 0;
        const double* rot = d->xmat + 9 * pelvis;
        local_from_world = Eigen::AngleAxisd(-std::atan2(rot[3], rot[0]), Vec3::UnitZ());
        for (int side = 0; side < 2; ++side) {
            const std::string lr = side == 0 ? "left_" : "right_";
            wrists[side] = requireId(m, mjOBJ_BODY, prefix + lr + "wrist_yaw_link");
            feet[side].body = requireId(m, mjOBJ_BODY, prefix + lr + "ankle_roll_link");
        }
        // Only original G1 hinge motors belong to WBC. The gripper slides
        // have a separate actuator owner.
        for (int i = 0; i < m->nu; ++i) {
            if (m->actuator_trntype[i] != mjTRN_JOINT) continue;
            const int j = m->actuator_trnid[2 * i];
            const char* raw_name = mj_id2name(m, mjOBJ_JOINT, j);
            if (m->jnt_type[j] != mjJNT_HINGE || !raw_name) continue;
            const std::string full(raw_name);
            if (full.compare(0, prefix.size(), prefix) != 0) continue;
            const std::string name = full.substr(prefix.size());
            const int v = m->jnt_dofadr[j];
            if (m->actuator_gear[6 * i] != 1)
                throw std::runtime_error("Expected a unit-gear torque motor on " + full);
            motors.push_back({name, i, m->jnt_qposadr[j], v});
            armatures[name] = m->dof_armature[v];
        }
        if (motors.size() != 29 || armatures.size() != 29)
            throw std::runtime_error(prefix + "expected 29 unique body motors");
    }

    labrob::RobotState state(const mjModel* m, const mjData* d, int floor) {
        labrob::RobotState s;
        const mjtNum* q = d->qpos + root_q;
        const Eigen::Quaterniond orientation(q[3], q[4], q[5], q[6]);
        s.position = local_from_world * (VecMap(q) - origin);
        s.orientation = local_from_world * orientation;
        s.linear_velocity = orientation.conjugate() * VecMap(d->qvel + root_v);
        s.angular_velocity = VecMap(d->qvel + root_v + 3);
        s.total_force.setZero();
        for (const auto& motor : motors) {
            auto& out = s.joint_state[motor.name];
            out.pos = d->qpos[motor.q];
            out.vel = d->qvel[motor.v];
            out.acc = d->qacc[motor.v];
            out.eff = d->qfrc_actuator[motor.v];
        }
        for (auto& foot : feet) foot.normal_load = 0;
        for (int i = 0; i < d->ncon; ++i) {
            const auto& c = d->contact[i];
            if (c.geom1 != floor && c.geom2 != floor) continue;
            if (c.geom1 < 0 || c.geom2 < 0) continue;
            const bool floor_first = c.geom1 == floor;
            const int body = m->geom_bodyid[floor_first ? c.geom2 : c.geom1];
            for (auto& foot : feet) {
                if (foot.body != body) continue;
                mjtNum wrench[6];
                mj_contactForce(m, d, i, wrench);
                foot.normal_load += wrench[0];
                const Vec3 force = local_from_world * (RotMap(c.frame).transpose() * VecMap(wrench));
                s.contact_forces.push_back(floor_first ? force : -force);
                s.contact_points.push_back(local_from_world * (VecMap(c.pos) - origin));
                s.total_force += s.contact_forces.back();
            }
        }
        return s;
    }

    transport::Wrench wrenchLocal(const transport::HandContact& hand) const {
        transport::Wrench out;
        out.head<3>() = local_from_world * hand.force;
        out.tail<3>() = local_from_world * hand.moment;
        return out;
    }

    void apply(mjData* d, const labrob::JointCommand& torque) const {
        for (const auto& motor : motors) {
            const double value = torque[motor.name];
            if (!std::isfinite(value))
                throw std::runtime_error("Non-finite WBC torque " + motor.name);
            d->ctrl[motor.actuator] = value; // G1 MJCF limits actuator forces.
        }
    }

    double payloadYawMoment(const mjData* d, const Vec3& com,
                            const transport::HandContact* h) const {
        double mz = 0;
        for (int i = 0; i < 2; ++i) {
            const Vec3 arm = VecMap(d->xpos + wrists[i] * 3) - com;
            mz -= h[i].moment.z() + arm.cross(h[i].force).z();
        }
        return mz;
    }
};

double yaw(const mjData* d, int body) {
    const auto* rot = d->xmat + 9 * body;
    return std::atan2(rot[3], rot[0]);
}

// Independent Newton-Euler check on the net contact moment about the free
// payload COM. The free joint stores angular velocity and acceleration in the
// body axes, whereas its diagonal inertia is expressed in principal axes.
double inertialYawMoment(const mjModel* m, const mjData* d, int box) {
    const int angular = m->jnt_dofadr[m->body_jntadr[box]] + 3;
    const RotMap body_rotation(d->xmat + 9 * box);
    const RotMap principal_rotation(d->ximat + 9 * box);
    const Eigen::Matrix3d inertia = principal_rotation * VecMap(m->body_inertia + 3 * box).asDiagonal()
        * principal_rotation.transpose();
    const Vec3 omega = body_rotation * VecMap(d->qvel + angular);
    const Vec3 alpha = body_rotation * VecMap(d->qacc + angular);
    return (inertia * alpha + omega.cross(inertia * omega)).z();
}

void csvHeader(std::ostream& out) {
    out << "time,crg_on,walk_cmd,turn_cmd,box_x,box_y,box_z,box_yaw"
           ",follower_x,follower_y,follower_z,follower_yaw,leader_x,leader_y,leader_z,leader_yaw"
           ",follower_waist_yaw,leader_waist_yaw,follower_crg_yaw_ref,follower_box_mz,leader_box_mz"
           ",follower_qp,leader_qp";
    for (auto hand : hands)
        for (auto field : {"points", "slip", "fx", "fy", "fz", "mx", "my", "mz", "pinched", "min_jaw_normal", "max_jaw_friction_fraction"})
            out << ',' << hand << '_' << field;
    for (auto foot : hands)
        for (auto field : {"x", "y", "z", "load"}) out << ',' << foot << "_foot_" << field;
    out << ",box_floor_contact,follower_up,leader_up,follower_qp_streak,leader_qp_streak,crg_active,follower_turn_cmd,box_inertial_mz\n";
}

void writeVec(std::ostream& out, const Vec3& v) {
    out << ',' << v.x() << ',' << v.y() << ',' << v.z();
}

bool boxOnFloor(const mjModel* m, const mjData* d, int box, int floor) {
    for (int i = 0; i < d->ncon; ++i) {
        const auto& c = d->contact[i];
        if (c.efc_address < 0 || c.geom1 < 0 || c.geom2 < 0) continue;
        if ((c.geom1 == floor && m->geom_bodyid[c.geom2] == box)
            || (c.geom2 == floor && m->geom_bodyid[c.geom1] == box)) return true;
    }
    return false;
}

int simulate(const Options& o, mjModel* m, mjData* d, int substeps, int floor, int box,
             transport::Grasp& grasp, transport::TransportViewer* viewer) {
    Robot follower(m, d, "r1_"), leader(m, d, "r2_");
    const Vec3 box_start = VecMap(d->xipos + 3 * box);
    // Each planner steers the same load midpoint. Its body-local offset gives
    // the base a lateral displacement when the desired formation rotates.
    const double follower_offset = (follower.local_from_world * (box_start - follower.origin)).x();
    const double leader_offset = (leader.local_from_world * (box_start - leader.origin)).x();
    transport::TransportController fctrl(follower.state(m, d, floor), follower.armatures, true, follower_offset, o.s_course);
    transport::TransportController lctrl(leader.state(m, d, floor), leader.armatures, false, leader_offset, o.s_course);
    transport::LiveTelemetry telemetry(o.telemetry_socket, m);
    std::ofstream out(o.output);
    if (!out) throw std::runtime_error("Cannot write CSV " + o.output);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(10);
    csvHeader(out);
    std::ofstream poses;
    if (!o.poses.empty()) {
        poses.exceptions(std::ios::failbit | std::ios::badbit);
        poses.open(o.poses);
        poses << std::setprecision(10) << "time";
        for (int j = 0; j < m->nq; ++j) poses << ",qpos_" << j;
        poses << '\n';
    }
    int follower_failures = 0, leader_failures = 0;
    const Eigen::VectorXd sensor = Eigen::VectorXd::Zero(76);
    const int ticks = static_cast<int>(std::ceil(o.duration / control_period));
    for (int k = 0; k <= ticks; ++k) {
        // Evaluate the physical contacts at the logged configuration under the
        // last issued control. Both WBCs consume the same causal snapshot.
        mj_forward(m, d);
        const double t = d->time;
        if (std::abs(t - k * control_period) > 1e-6)
            throw std::runtime_error("MuJoCo clock discontinuity");
        for (int i = mjWARN_BADQPOS; i <= mjWARN_BADCTRL; ++i)
            if (d->warning[i].number) throw std::runtime_error("MuJoCo numerical instability");
        const auto h = grasp.read(d);
        const auto fs = follower.state(m, d, floor);
        const auto ls = leader.state(m, d, floor);
        const double elapsed = k * control_period;
        // A finite maneuver lets the gait planner finish its current swing
        // and enter guarded double support. Keep the four grips closed.
        const double walk_end = o.s_course ? s_walk_end : arc_walk_end;
        const bool walking = elapsed >= walk_start && elapsed < walk_end;
        // Reduce both yaw rate and step length over the last five steps.
        const double taper = o.s_course && walking ? std::clamp((walk_end - elapsed) / 10.0, 0.02, 1.0) : 1.0;
        const double speed = walking ? (o.s_course ? 0.035 * taper : transport_speed) : 0.0;
        const auto yawRate = [&](double time) {
            if (!walking || time < walk_start) return 0.0;
            if (!o.s_course) return turn_rate;
            return (time < 12.0 || time >= 36.0 ? 0.027 : -0.027) * taper;
        };
        const double steering = yawRate(elapsed);
        const double follower_steer = yawRate(elapsed - (o.s_course ? 0.0 : follower_delay));
        const bool crg_active = o.crg && k * control_period >= walk_start;
        labrob::JointCommand ft, lt;
        fctrl.update(fs, sensor, follower.wrenchLocal(h[0]), follower.wrenchLocal(h[1]),
                     Vec3(speed, 0, follower_steer), crg_active, ft);
        lctrl.update(ls, sensor, leader.wrenchLocal(h[2]), leader.wrenchLocal(h[3]),
                     Vec3(-speed, 0, steering), false, lt);

        if (telemetry.due(k))
            telemetry.publish(d, fctrl.walkingData(), lctrl.walkingData(), h, fctrl.torsoYawReference(), crg_active);

        follower_failures = fctrl.solverStatus() == 0 ? 0 : follower_failures + 1;
        leader_failures = lctrl.solverStatus() == 0 ? 0 : leader_failures + 1;
        // The S replay retains 125 measured poses/s for smooth 60 Hz playback.
        // Keep the original arc recording cadence for existing analyses.
        if (poses.is_open() && (k % (o.s_course ? 4 : 20) == 0 || k == ticks)) {
            poses << t;
            for (int j = 0; j < m->nq; ++j) poses << ',' << d->qpos[j];
            poses << '\n';
        }
        const Vec3 com = VecMap(d->xipos + 3 * box);
        const bool floor_contact = boxOnFloor(m, d, box, floor);
        out << t << ',' << o.crg << ',' << speed << ',' << steering;
        writeVec(out, com);
        out << ',' << yaw(d, box);
        for (const auto* robot : {&follower, &leader}) {
            writeVec(out, VecMap(d->xpos + 3 * robot->pelvis));
            out << ',' << yaw(d, robot->pelvis);
        }
        out << ',' << fs.joint_state["waist_yaw_joint"].pos << ',' << ls.joint_state["waist_yaw_joint"].pos
            << ',' << fctrl.torsoYawReference() << ',' << follower.payloadYawMoment(d, com, h.data())
            << ',' << leader.payloadYawMoment(d, com, h.data() + 2)
            << ',' << fctrl.solverStatus() << ',' << lctrl.solverStatus();
        for (const auto& hand : h) {
            out << ',' << hand.points << ',' << hand.slip;
            writeVec(out, hand.force);
            writeVec(out, hand.moment);
            out << ',' << hand.pinched << ',' << hand.min_jaw_normal
                << ',' << hand.max_jaw_friction_fraction;
        }
        for (const auto* robot : {&follower, &leader}) {
            for (const auto& foot : robot->feet) {
                writeVec(out, VecMap(d->xpos + foot.body * 3));
                out << ',' << foot.normal_load;
            }
        }
        out << ',' << floor_contact << ',' << d->xmat[9 * follower.pelvis + 8]
            << ',' << d->xmat[9 * leader.pelvis + 8] << ',' << follower_failures << ',' << leader_failures
            << ',' << crg_active << ',' << follower_steer << ',' << inertialYawMoment(m, d, box) << '\n';
        if (k % 100 == 0) out.flush();
        if (std::max(follower_failures, leader_failures) >= 20) {
            std::cerr << "WBC failed for 20 consecutive updates at " << t << " s.\n";
            return 2;
        }
        if (floor_contact || fs.position.z() < 0.45 || ls.position.z() < 0.45) {
            std::cerr << "Transport lost at " << t << " s, inspect the final CSV row.\n";
            return 2;
        }
        if (viewer && !viewer->publish(d)) return 3;
        if (k == ticks) break;
        follower.apply(d, ft);
        leader.apply(d, lt);
        grasp.command(d);
        for (int j = 0; j < substeps; ++j) mj_step(m, d);
    }
    return 0;
}
int run(const Options& o) {
    char error[1024] = {};
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
        mj_loadXML(o.scene.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
    if (!model) throw std::runtime_error(error);
    const auto m = model.get();
    std::unique_ptr<mjData, decltype(&mj_deleteData)> data(mj_makeData(m), mj_deleteData);
    const auto d = data.get();
    const int substeps = std::lround(control_period / m->opt.timestep);
    if (substeps < 1 || std::abs(substeps * m->opt.timestep - control_period) > 1e-10)
        throw std::runtime_error("Physics timestep must divide 0.002 s");
    const int floor = requireId(m, mjOBJ_GEOM, "floor");
    const int box = requireId(m, mjOBJ_BODY, "carry_box");
    if (m->neq != 0 || m->body_jntadr[box] < 0 || m->jnt_type[m->body_jntadr[box]] != mjJNT_FREE)
        throw std::runtime_error("Transport requires a free payload and no equality constraints");
    mj_resetDataKeyframe(m, d, requireId(m, mjOBJ_KEY, "pregrasp"));
    transport::Grasp grasp(m);
    grasp.command(d);
    mj_forward(m, d);
    std::unique_ptr<transport::TransportViewer> viewer;
    if (o.viewer) viewer = std::make_unique<transport::TransportViewer>(m, d, box, o.render_hz);
    auto advance = [&] { return simulate(o, m, d, substeps, floor, box, grasp, viewer.get()); };
    return viewer ? viewer->run(advance) : advance();
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    try {
        return run(options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "Dual transport: " << e.what() << '\n';
        return 1;
    }
}
