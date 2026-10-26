#include <hrp4_locomotion/WholeBodyController.hpp>
#include <hrp4_locomotion/utils.hpp>
#include <pinocchio/algorithm/jacobian.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>

namespace {
void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}
}

int main() {
  pinocchio::Model full;
  const auto project = std::filesystem::path(__FILE__).parent_path().parent_path();
  pinocchio::urdf::buildModel(
      (project / "g1_description/g1_29dof_with_hand.urdf").string(),
      pinocchio::JointModelFreeFlyer(), full);
  std::vector<pinocchio::JointIndex> locked;
  for (pinocchio::JointIndex id = 2; id < full.njoints; ++id) {
    if (full.names[id].find("_hand_") != std::string::npos) locked.push_back(id);
  }
  auto model = pinocchio::buildReducedModel(full, locked, pinocchio::neutral(full));
  for (const std::string side : {"left", "right"}) {
    const auto parent_id = model.getFrameId(side + "_ankle_roll_link");
    const auto parent = model.frames[parent_id];
    model.addFrame(pinocchio::Frame(side + "_foot_link", parent.parentJoint,
        parent_id, parent.placement * pinocchio::SE3(Eigen::Matrix3d::Identity(),
            Eigen::Vector3d(0.035, 0.0, -0.03)), pinocchio::OP_FRAME));
  }
  labrob::RobotState state;
  state.position = Eigen::Vector3d(0.0, 0.0, 0.75);
  state.orientation.setIdentity();
  state.linear_velocity = Eigen::Vector3d(0.03, 0.01, 0.0);
  state.angular_velocity = Eigen::Vector3d(0.02, 0.05, 0.0);
  std::map<std::string, double> armatures;
  for (pinocchio::JointIndex id = 2; id < model.njoints; ++id) {
    auto& joint = state.joint_state[model.names[id]];
    if (model.names[id].find("knee") != std::string::npos) joint.pos = 0.4;
    if (model.names[id].find("hip_pitch") != std::string::npos ||
        model.names[id].find("ankle_pitch") != std::string::npos) joint.pos = -0.2;
    armatures[model.names[id]] = 0.01;
  }
  const auto q = labrob::robot_state_to_pinocchio_joint_configuration(model, state);
  const auto v = labrob::robot_state_to_pinocchio_joint_velocity(model, state);
  pinocchio::Data data(model), feedback(model);
  pinocchio::forwardKinematics(model, data, q, v);
  pinocchio::updateFramePlacements(model, data);
  pinocchio::centerOfMass(model, data, q, v);
  labrob::GaitConfiguration current{};
  current.com = {data.com[0], data.vcom[0], Eigen::Vector3d::Zero()};
  current.qjnt = q.tail(model.nv - 6);
  current.qjntdot = v.tail(model.nv - 6);
  current.qjntddot = Eigen::VectorXd::Zero(model.nv - 6);
  const auto set_foot = [&](const char* name, labrob::ee6& foot) {
    const auto id = model.getFrameId(name);
    foot.pos = labrob::SE3(data.oMf[id].rotation(), data.oMf[id].translation());
    foot.vel = pinocchio::getFrameVelocity(model, data, id,
        pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED).toVector();
    foot.acc.setZero();
  };
  set_foot("left_foot_link", current.lsole);
  set_foot("right_foot_link", current.rsole);
  current.torso.pos = data.oMf[model.getFrameId("torso_link")].rotation();
  current.torso.vel = state.angular_velocity;
  current.torso.acc.setZero();
  current.is_left_foot_support = current.is_right_foot_support = true;
  auto desired = current;
  desired.use_hand_compliance = true;
  desired.use_measured_wrist_admittance = true;
  // Deliberately unrelated diagnostic positions/velocities: they must not
  // introduce a second PD loop into measured-state acceleration tracking.
  desired.lhand_compliance_offset.setConstant(3.0);
  desired.rhand_compliance_offset.setConstant(-2.0);
  desired.lhand_compliance_velocity.setConstant(0.5);
  desired.lhand_compliance_acceleration << 0.2, -0.1, 0.05, 1.0, 2.0, 3.0;
  desired.rhand_compliance_acceleration << -0.1, 0.2, 0.03, 3.0, 2.0, 1.0;
  auto params = labrob::WholeBodyControllerParams::getDefaultParams();
  labrob::WholeBodyController wbc(params, model, current.qjnt, 0.002, armatures);
  wbc.compute_inverse_dynamics(model, state, state, data, feedback, current, desired,
      Eigen::Matrix<double, 6, 1>::Zero(), Eigen::Matrix<double, 6, 1>::Zero());
  check(wbc.getSolverStatus() == 0, "real WBC QP solves");
  check(wbc.getLeftHandComplianceAccelerationReference().isApprox(
      params.S_hand_compliance * desired.lhand_compliance_acceleration, 1e-12),
      "left absolute acceleration is not modified by residual PD");
  check(wbc.getRightHandComplianceAccelerationReference().isApprox(
      params.S_hand_compliance * desired.rhand_compliance_acceleration, 1e-12),
      "right absolute acceleration is not modified by residual PD");
  pinocchio::computeJointJacobiansTimeVariation(model, data, q, v);
  pinocchio::framesForwardKinematics(model, data, q);
  for (const bool left : {true, false}) {
    const auto id = model.getFrameId(left ? "left_wrist_yaw_joint" : "right_wrist_yaw_joint");
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, model.nv), Jdot = J;
    pinocchio::getFrameJacobian(model, data, id,
        pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED, J);
    pinocchio::getFrameJacobianTimeVariation(model, data, id,
        pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED, Jdot);
    const Eigen::Matrix<double, 6, 1> expected =
        params.S_hand_compliance * (J * wbc.get_q_ddot() + Jdot * v);
    const auto& achieved = left ? wbc.getLeftHandComplianceAccelerationAchieved() :
        wbc.getRightHandComplianceAccelerationAchieved();
    check(achieved.isApprox(expected, 1e-10), "achieved acceleration uses full Jacobian and full drift");
    const auto& position = left ? wbc.getLeftHandCompliancePositionAchieved() :
        wbc.getRightHandCompliancePositionAchieved();
    check(position.isApprox(data.oMf[id].translation(), 1e-12), "measured log is absolute wrist position");
  }
  // Exercise all fixed-dimension solver instances. Inactive feet retain
  // exact zero-force equalities but must not add redundant friction rows.
  for (const bool measured : {false, true}) {
    desired.use_measured_wrist_admittance = measured;
    desired.lhand_compliance_offset.setZero();
    desired.rhand_compliance_offset.setZero();
    desired.lhand_compliance_velocity.setZero();
    for (int support_mask = 0; support_mask < 4; ++support_mask) {
      current.is_left_foot_support = (support_mask & 1) != 0;
      current.is_right_foot_support = (support_mask & 2) != 0;
      wbc.compute_inverse_dynamics(model, state, state, data, feedback, current, desired,
          Eigen::Matrix<double, 6, 1>::Zero(), Eigen::Matrix<double, 6, 1>::Zero());
      check(wbc.getSolverStatus() == 0, "all support counts solve in legacy and measured modes");
      check(wbc.getEqualityResidualInfinityNorm() < 1e-6 &&
          wbc.getInequalityViolationInfinityNorm() < 1e-6, "hard physical constraints remain satisfied");
      if (!current.is_left_foot_support)
        check(wbc.getLeftFootWrench().norm() < 1e-6, "left swing-foot wrench is still zero");
      if (!current.is_right_foot_support)
        check(wbc.getRightFootWrench().norm() < 1e-6, "right swing-foot wrench is still zero");
    }
  }
  std::cout << "PASS: measured wrist WBC acceleration interface and full kinematics\n";
  return EXIT_SUCCESS;
}
