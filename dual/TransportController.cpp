#include "TransportController.hpp"

#include <cmath>
#include <stdexcept>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <hrp4_locomotion/ComplianceReferenceGenerator.hpp>
#include <hrp4_locomotion/WalkingManager.hpp>
#include <hrp4_locomotion/globals.h>

// The existing walking library reads these process-wide launch settings.
// Both robots use their measured MuJoCo state directly for inverse dynamics.
bool useSim = true, useRobot = false, switchWalkingState = false;
bool isTotalBodyLoopClosed = false, isCoMLoopClosed = false, isEKFactive = false;
bool isIMUcalibrating = false, oneTimepress = false;
double startTimeCoMCL = 0, startTimeTotalBodyCL = 0, startTimeEKF = 0;
double startTimeIMUcalibrating = 0;
Eigen::Vector3d imu_accelerometer = Eigen::Vector3d::Zero();
double torso_spring_kp = 50, torso_spring_kd = 10;
double torso_spring_roll_kp = 800, torso_spring_pitch_kp = 800, torso_spring_yaw_kp = 800;
double torso_spring_roll_kd = 85, torso_spring_pitch_kd = 85, torso_spring_yaw_kd = 85;
double torso_spring_weight = 0.05;
// Match the single-robot torso WBC test: only the torso task commands yaw.
double waist_yaw_compliance_kp = 0, waist_yaw_compliance_kd = 0;
double waist_roll_compliance_kp = 0, waist_roll_compliance_kd = 0;
double waist_pitch_compliance_kp = 0, waist_pitch_compliance_kd = 0;

namespace transport {
namespace {
using CRG = labrob::ComplianceReferenceGenerator;
constexpr double dt = 0.002;
constexpr double wrist_mass = 5.0;
constexpr double wrist_damping = 63.25;
constexpr double wrist_stiffness = 200.0;
constexpr double wrist_acceleration_limit = 2.0;

CRG::Parameters yawCompliance() {
  CRG::Parameters p;
  p.compliance_mode = CRG::ComplianceMode::HAND_AND_TORSO;
  p.use_measured_wrist_state = true;
  // Use the V2 walking experiment's rho and admittance scale. Scaling M,D,K
  // together changes the response to load while preserving nominal feedback.
  constexpr double admittance_scale = 0.25;
  p.rho_left = p.rho_right = 0.5;
  // Measured horizontal wrist displacement and force excite torso yaw.
  // Leave the vertical preload in the inverse dynamics load compensation.
  p.S_left.setZero();
  p.S_left.diagonal().head<2>().setOnes();
  p.S_right = p.S_allocation_left = p.S_allocation_right = p.S_left;
  p.Ma_left.diagonal().head<3>().setConstant(wrist_mass / admittance_scale);
  p.Da_left.diagonal().head<3>().setConstant(wrist_damping / admittance_scale);
  p.Ka_left.diagonal().head<3>().setConstant(wrist_stiffness / admittance_scale);
  p.measured_acceleration_limit.setConstant(wrist_acceleration_limit);
  p.Ma_right = p.Ma_left;
  p.Da_right = p.Da_left;
  p.Ka_right = p.Ka_left;
  p.Kb.diagonal().tail<3>().setConstant(0.001);
  p.W_smooth.bottomRightCorner<3, 3>() = 0.02 * Eigen::Matrix3d::Identity();
  p.delta_xc_left_limit.head<3>().setConstant(0.045);
  p.delta_xc_right_limit = p.delta_xc_left_limit;
  p.delta_xb_max.tail<3>() << 0, 0, 0.16;
  p.delta_xb_min.tail<3>() = -p.delta_xb_max.tail<3>();
  p.filter_alpha = 0.98;
  return p;
}
}  // namespace

struct TransportController::Impl {
  labrob::WalkingManager walking;
  bool follower;
  std::unique_ptr<CRG> crg;
  std::unique_ptr<pinocchio::Data> data;
  pinocchio::FrameIndex torso, wrists[2];
  Eigen::Vector3d lever[2];
  Wrench preload[2] = {Wrench::Zero(), Wrench::Zero()};
  bool calibrated = false;
  bool crg_active = false;
  double yaw = 0;

  Impl(const labrob::RobotState& initial, std::map<std::string, double>& armatures,
       bool is_follower, double payload_forward_offset_m, bool s_course) : follower(is_follower) {
    if (!walking.init(initial, armatures, s_course, false)) throw std::runtime_error("WalkingManager init failed");
    labrob::InteractionGuidedFootstepAdjuster::Parameters gait;
    gait.enabled = true;
    gait.continuous_straight_walking = true;
    gait.allow_backward_steps = true;
    gait.payload_forward_offset_m = payload_forward_offset_m;
    gait.initial_support_foot = follower ? labrob::Foot::LEFT : labrob::Foot::RIGHT;
    gait.maximum_forward_velocity_mps = 0.04;
    gait.maximum_step_length_m = 0.04;
    gait.maximum_step_length_change_m = 0.008;
    gait.maximum_continuous_translation_steps = 32;
    gait.swing_foot_height_m = 0.025;
    // Keep the V2 walking validation's long weight-transfer phase while
    // both partners carry a load and switch support at the same instant.
    gait.double_support_duration_msec = 1500;
    gait.stopping_duration_msec = 2000;
    gait.yaw_gate.enabled = true;
    gait.maximum_yaw_step_rad = s_course ? 0.048 : 0.03;
    gait.maximum_yaw_step_change_rad = s_course ? 0.015 : 0.012;
    gait.maximum_cumulative_yaw_rad = s_course ? 0.7 : 0.32;
    gait.fixed_transport_stance_width_m = s_course ? 0.270 : 0.0;
    walking.setInteractionGuidedGaitParameters(gait);

    if (follower) {
      crg = std::make_unique<CRG>();
      crg->setParameters(yawCompliance());
      const auto& model = walking.getRobotModel();
      data = std::make_unique<pinocchio::Data>(model);
      torso = model.getFrameId("torso_link");
      wrists[0] = model.getFrameId("left_wrist_yaw_joint");
      wrists[1] = model.getFrameId("right_wrist_yaw_joint");
      if (torso >= model.nframes || wrists[0] >= model.nframes || wrists[1] >= model.nframes)
        throw std::runtime_error("Missing torso or wrist frame in transport model");
    }
  }

  void updateCompliance(const labrob::RobotState& state, const Wrench& left,
                        const Wrench& right, bool enable) {
    // Same physical load feedforward in both follower A/B trials.
    walking.setInteractionWrenches(left, right);
    const auto body = walking.getNominalBodyMotion().advanced(dt);
    if (!enable || !body.valid) {
      // Smooth the static grip/load bias until the motion trial is armed.
      preload[0] += 0.025 * (left - preload[0]);
      preload[1] += 0.025 * (right - preload[1]);
      if (crg_active) crg->reset();
      crg_active = false;
      yaw = 0;
      walking.clearTorsoComplianceReference();
    }
    if (!body.valid) return;
    const auto& model = walking.getRobotModel();
    pinocchio::forwardKinematics(model, *data,
        labrob::robot_state_to_pinocchio_joint_configuration(model, state),
        labrob::robot_state_to_pinocchio_joint_velocity(model, state));
    pinocchio::updateFramePlacements(model, *data);
    CRG::Input input;
    input.dt = dt;
    input.measured_wrist_state_valid = true;
    input.use_explicit_Ab = true;
    input.wrench_left = left;
    input.wrench_right = right;
    input.wrench_left_ref = preload[0];
    input.wrench_right_ref = preload[1];
    for (int i = 0; i < 2; ++i) {
      auto& wrist = i == 0 ? input.left_wrist : input.right_wrist;
      wrist.actual.position = data->oMf[wrists[i]].translation();
      wrist.actual.velocity = pinocchio::getFrameVelocity(
          model, *data, wrists[i], pinocchio::LOCAL_WORLD_ALIGNED).linear();
      if (!calibrated)
        lever[i] = body.rotation.transpose() * (wrist.actual.position - body.origin.position);
      wrist.nominal = body.wrist(lever[i]);
      auto& map = i == 0 ? input.Ab_left : input.Ab_right;
      map = CRG::makeTorsoRotationMap(wrist.actual.position - data->oMf[torso].translation());
    }
    calibrated = true;
    if (!enable) {
      // The A/B baseline tracks the same nominal wrist motion with the same
      // measured-wrist WBC task and bounded restoring gains as the CRG.
      // No wrist force enters the reference, and the torso offset is zero.
      const auto nominalTracking = [](const labrob::MeasuredWristState& wrist) -> Eigen::Vector3d {
        const Eigen::Vector3d restoring =
            (wrist_stiffness / wrist_mass) * (wrist.nominal.position - wrist.actual.position) +
            (wrist_damping / wrist_mass) * (wrist.nominal.velocity - wrist.actual.velocity);
        return wrist.nominal.acceleration +
            restoring.cwiseMax(-wrist_acceleration_limit).cwiseMin(wrist_acceleration_limit);
      };
      walking.setMeasuredWristAdmittanceReferences(input.left_wrist.nominal.position,
          input.right_wrist.nominal.position, nominalTracking(input.left_wrist),
          nominalTracking(input.right_wrist));
      return;
    }
    crg_active = true;
    const auto out = crg->update(input);
    if (!out.valid || !out.qp_solved)
      throw std::runtime_error(std::string("Follower CRG failed: ") + crg->getDebugInfo().qpStatus());
    yaw = out.delta_xb_final[5];
    walking.setTorsoComplianceReference(out.delta_xb_final.tail<3>(), out.delta_dxb.tail<3>(),
                                        out.delta_ddxb.tail<3>());
    walking.setMeasuredWristAdmittanceReferences(out.x_left_ref_world.head<3>(),
        out.x_right_ref_world.head<3>(), out.left_wrist_acceleration_world,
        out.right_wrist_acceleration_world);
  }
};

TransportController::TransportController(const labrob::RobotState& initial,
    std::map<std::string, double> armatures, bool follower, double payload_forward_offset_m, bool s_course)
    : impl_(std::make_unique<Impl>(initial, armatures, follower, payload_forward_offset_m, s_course)) {}
TransportController::~TransportController() = default;

void TransportController::update(const labrob::RobotState& state,
    const Eigen::VectorXd& measured_output, const Wrench& left_world, const Wrench& right_world,
    const Eigen::Vector3d& gait_command, bool enable_compliance, labrob::JointCommand& torque) {
  if (!left_world.allFinite() || !right_world.allFinite() || !gait_command.allFinite())
    throw std::invalid_argument("Non-finite transport input");
  impl_->walking.setPrescribedPlanarGaitCommand(gait_command);
  if (impl_->follower)
    impl_->updateCompliance(state, left_world, right_world, enable_compliance);
  const int n = 2 * (impl_->walking.getRobotModel().nv - 6) + 18;
  if (measured_output.size() && measured_output.size() != n)
    throw std::invalid_argument("Unexpected sensor vector dimension");
  impl_->walking.update(state, torque, measured_output.size() ? measured_output : Eigen::VectorXd::Zero(n), false);
}

int TransportController::solverStatus() const { return impl_->walking.getWBCSolverStatus(); }
const labrob::WalkingData& TransportController::walkingData() const { return impl_->walking.walkingData(); }
labrob::WalkingObservation TransportController::observation() const { return impl_->walking.observation(); }
double TransportController::torsoYawReference() const { return impl_->yaw; }
}  // namespace transport
