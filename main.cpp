// std
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <csignal>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <array>
#include <cerrno>
#include <limits>
#include <stdexcept>

#include <thread>
#include <iomanip>
#include <cstdlib>
#include <cmath>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

// Pinocchio
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/parsers/urdf.hpp>

// Labrob
#include <hrp4_locomotion/JointCommand.hpp>
#include <hrp4_locomotion/RobotState.hpp>
#include <hrp4_locomotion/WalkingManager.hpp>
#include <hrp4_locomotion/utils.hpp>
#include <hrp4_locomotion/gamepad.hpp>


#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

#include <hrp4_locomotion/globals.h>

#include <hrp4_locomotion/EstimateForce.hpp>
#include <hrp4_locomotion/CollaborativeTransportForceProfile.hpp>
#include <hrp4_locomotion/ComplianceReferenceGenerator.hpp>

bool isTotalBodyLoopClosed = false;
bool isCoMLoopClosed = false;
bool isEKFactive = false;
bool useSim = false;
bool useRobot = false;
bool oneTimepress = true;
bool isIMUcalibrating = false;


double startTimeTotalBodyCL = 15000.0;
double startTimeCoMCL = 15000.0;
double startTimeEKF = 0.0;
double startTimeIMUcalibrating = 0.0;

double torso_spring_kp = 50.0;
double torso_spring_kd = 10.0;
double torso_spring_roll_kp = 800.0;
double torso_spring_roll_kd = 85.0;
double torso_spring_pitch_kp = 800.0;
double torso_spring_pitch_kd = 85.0;
double torso_spring_yaw_kp = 800.0;
double torso_spring_yaw_kd = 85.0;
double torso_spring_weight = 5e-2;
double waist_yaw_compliance_kp = 1.2;
double waist_yaw_compliance_kd = 0.0;
double waist_roll_compliance_kp = 0.0;
double waist_roll_compliance_kd = 0.0;
double waist_pitch_compliance_kp = 0.0;
double waist_pitch_compliance_kd = 0.0;

Eigen::Vector3d imu_accelerometer = Eigen::Vector3d::Zero();

#include "MujocoUI.hpp"

using namespace unitree::robot;
using namespace unitree_hg::msg::dds_;
using namespace unitree::common;
using namespace unitree::robot::b2;

bool switchWalkingState = false;
bool IMUcalibrated = false;

Gamepad gamepad_;
REMOTE_DATA_RX rx_;

static const std::string HG_CMD_TOPIC = "rt/lowcmd";
static const std::string HG_IMU_TORSO = "rt/secondary_imu";
static const std::string HG_STATE_TOPIC = "rt/lowstate";
labrob::WalkingManager walking_manager;
labrob::EstimateForce estimate_force;

using ComplianceVector6d = labrob::ComplianceReferenceGenerator::Vector6d;
using ComplianceMatrix6d = labrob::ComplianceReferenceGenerator::Matrix6d;
using ComplianceMatrix6x3d =
    labrob::ComplianceReferenceGenerator::Matrix6x3d;

std::filesystem::path resolveProjectPath(const std::filesystem::path& relative_path) {
  const std::filesystem::path source_dir = std::filesystem::path(__FILE__).parent_path();
  const std::vector<std::filesystem::path> candidates{
      std::filesystem::current_path() / relative_path,
      std::filesystem::current_path() / ".." / relative_path,
      source_dir / relative_path,
  };

  for (const auto& candidate : candidates) {
    if (std::filesystem::exists(candidate)) {
      return std::filesystem::weakly_canonical(candidate);
    }
  }

  throw std::runtime_error("Cannot find project file: " + relative_path.string());
}

std::vector<Eigen::VectorXd> left_wrist_wrench_log;
std::vector<Eigen::VectorXd> right_wrist_wrench_log;
std::vector<Eigen::VectorXd> left_wrist_wrench_filtered_log;
std::vector<Eigen::VectorXd> right_wrist_wrench_filtered_log;
std::vector<Eigen::Matrix<double, 6, 1>> compliance_delta_x_left_log;
std::vector<Eigen::Matrix<double, 6, 1>> compliance_delta_x_right_log;
std::vector<Eigen::Matrix<double, 6, 1>> compliance_delta_dx_left_log;
std::vector<Eigen::Matrix<double, 6, 1>> compliance_delta_dx_right_log;
std::vector<Eigen::Matrix<double, 6, 1>> compliance_delta_ddx_left_log;
std::vector<Eigen::Matrix<double, 6, 1>> compliance_delta_ddx_right_log;
std::vector<double> compliance_time_log;
std::vector<double> crg_gait_input_time_log;
std::vector<int> crg_gait_input_valid_log;
std::vector<ComplianceVector6d> crg_gait_delta_xc_left_filtered_log;
std::vector<ComplianceVector6d> crg_gait_delta_xc_right_filtered_log;
std::vector<double> wrist_force_time_log;
std::vector<double> wrist_force_measurement_time_log;
std::vector<Eigen::Vector3d> left_wrist_force_gt_log;
std::vector<Eigen::Vector3d> right_wrist_force_gt_log;
std::vector<Eigen::Vector3d> left_wrist_torque_gt_log;
std::vector<Eigen::Vector3d> right_wrist_torque_gt_log;
std::vector<Eigen::Vector3d> left_wrist_force_point_log;
std::vector<Eigen::Vector3d> right_wrist_force_point_log;
std::vector<int> left_wrist_force_enabled_log;
std::vector<int> right_wrist_force_enabled_log;
std::vector<int> external_force_segment_index_log;
std::vector<double> external_force_target_left_fx_log;
std::vector<double> external_force_target_right_fx_log;
std::vector<double> external_force_envelope_scale_log;
std::vector<double> all_joint_motor_time_log;
std::map<std::string, std::vector<std::array<float, 5>>> all_joint_motor_log;
std::vector<double> compliance_torso_time_log;
std::vector<ComplianceVector6d> compliance_torso_wrench_left_log;
std::vector<ComplianceVector6d> compliance_torso_wrench_right_log;
std::vector<ComplianceVector6d> compliance_torso_manual_delta_xc_left_log;
std::vector<ComplianceVector6d> compliance_torso_manual_delta_xc_right_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xc_left_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xc_right_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xc_left_filtered_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xc_right_filtered_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xb_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xb_filtered_log;
std::vector<ComplianceVector6d> compliance_torso_delta_xb_final_log;
std::vector<ComplianceVector6d> compliance_torso_delta_dxb_log;
std::vector<ComplianceVector6d> compliance_torso_delta_x_left_arm_log;
std::vector<ComplianceVector6d> compliance_torso_delta_x_right_arm_log;
std::vector<ComplianceVector6d> compliance_torso_delta_dx_left_arm_log;
std::vector<ComplianceVector6d> compliance_torso_delta_dx_right_arm_log;
std::vector<int> compliance_torso_qp_solved_log;
std::vector<ComplianceMatrix6x3d> compliance_torso_Ab_left_log;
std::vector<ComplianceMatrix6x3d> compliance_torso_Ab_right_log;
std::vector<int> compliance_torso_Ab_valid_log;
std::string compliance_test_metadata;
// time, then per wrist: actual p/v, nominal p/v/a, commanded world acceleration.
std::vector<Eigen::Matrix<double, 37, 1>> measured_wrist_admittance_log;

std::vector<std::pair<std::string, int>> getValidJointNameIndexPairs();
int getControlledJointIndex(const std::string& joint_name);

ComplianceVector6d computeQuasiStaticComplianceDelta(
    const ComplianceVector6d& wrench,
    const ComplianceMatrix6d& stiffness,
    const ComplianceMatrix6d& selection) {
  ComplianceMatrix6d stiffness_reg = stiffness;
  stiffness_reg += 1e-10 * ComplianceMatrix6d::Identity();

  const ComplianceVector6d rhs = selection * wrench;
  ComplianceVector6d delta = stiffness_reg.ldlt().solve(rhs);
  if (!delta.allFinite()) {
    delta.setZero();
  }

  return delta;
}

bool computeTorsoToWristMaps(
    const pinocchio::Model& robot_model,
    const labrob::RobotState& robot_state,
    ComplianceMatrix6x3d& Ab_left,
    ComplianceMatrix6x3d& Ab_right,
    labrob::WristMotion* left_wrist = nullptr,
    labrob::WristMotion* right_wrist = nullptr) {
  const pinocchio::FrameIndex torso_frame_id =
      robot_model.existFrame("torso_link")
          ? robot_model.getFrameId("torso_link")
          : robot_model.nframes;
  const pinocchio::FrameIndex left_wrist_frame_id =
      robot_model.existFrame("left_wrist_yaw_joint")
          ? robot_model.getFrameId("left_wrist_yaw_joint")
          : robot_model.nframes;
  const pinocchio::FrameIndex right_wrist_frame_id =
      robot_model.existFrame("right_wrist_yaw_joint")
          ? robot_model.getFrameId("right_wrist_yaw_joint")
          : robot_model.nframes;

  if (torso_frame_id >= robot_model.nframes ||
      left_wrist_frame_id >= robot_model.nframes ||
      right_wrist_frame_id >= robot_model.nframes) {
    Ab_left.setZero();
    Ab_right.setZero();
    return false;
  }

  pinocchio::Data robot_data(robot_model);
  const Eigen::VectorXd q =
      labrob::robot_state_to_pinocchio_joint_configuration(robot_model, robot_state);
  const Eigen::VectorXd qdot =
      labrob::robot_state_to_pinocchio_joint_velocity(robot_model, robot_state);
  if (!q.allFinite() || !qdot.allFinite()) {
    return false;
  }

  pinocchio::computeJointJacobians(robot_model, robot_data, q);
  pinocchio::framesForwardKinematics(robot_model, robot_data, q);

  const auto read_wrist = [&](pinocchio::FrameIndex id, labrob::WristMotion* state) {
    if (!state) return true;
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, robot_model.nv);
    pinocchio::getFrameJacobian(robot_model, robot_data, id,
        pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED, J);
    state->position = robot_data.oMf[id].translation();
    state->velocity = (J * qdot).head<3>();
    return state->allFinite();
  };
  if (!read_wrist(left_wrist_frame_id, left_wrist) ||
      !read_wrist(right_wrist_frame_id, right_wrist)) {
    return false;
  }

  // Eq. (11), in the same LOCAL_WORLD_ALIGNED frame as EstimateForce and
  // the WBC tasks: A_b,i = [-[r_bi]x; I].
  const Eigen::Vector3d torso_position =
      robot_data.oMf[torso_frame_id].translation();
  const Eigen::Vector3d r_left =
      robot_data.oMf[left_wrist_frame_id].translation() - torso_position;
  const Eigen::Vector3d r_right =
      robot_data.oMf[right_wrist_frame_id].translation() - torso_position;
  Ab_left =
      labrob::ComplianceReferenceGenerator::makeTorsoRotationMap(r_left);
  Ab_right =
      labrob::ComplianceReferenceGenerator::makeTorsoRotationMap(r_right);

  if (!Ab_left.allFinite() || !Ab_right.allFinite()) {
    Ab_left.setZero();
    Ab_right.setZero();
    return false;
  }

  return true;
}

std::size_t torsoComplianceLogSampleCount() {
  std::size_t n = compliance_torso_time_log.size();
  n = std::min(n, compliance_torso_wrench_left_log.size());
  n = std::min(n, compliance_torso_wrench_right_log.size());
  n = std::min(n, compliance_torso_manual_delta_xc_left_log.size());
  n = std::min(n, compliance_torso_manual_delta_xc_right_log.size());
  n = std::min(n, compliance_torso_delta_xc_left_log.size());
  n = std::min(n, compliance_torso_delta_xc_right_log.size());
  n = std::min(n, compliance_torso_delta_xc_left_filtered_log.size());
  n = std::min(n, compliance_torso_delta_xc_right_filtered_log.size());
  n = std::min(n, compliance_torso_delta_xb_log.size());
  n = std::min(n, compliance_torso_delta_xb_filtered_log.size());
  n = std::min(n, compliance_torso_delta_xb_final_log.size());
  n = std::min(n, compliance_torso_delta_dxb_log.size());
  n = std::min(n, compliance_torso_delta_x_left_arm_log.size());
  n = std::min(n, compliance_torso_delta_x_right_arm_log.size());
  n = std::min(n, compliance_torso_delta_dx_left_arm_log.size());
  n = std::min(n, compliance_torso_delta_dx_right_arm_log.size());
  n = std::min(n, compliance_torso_qp_solved_log.size());
  n = std::min(n, compliance_torso_Ab_left_log.size());
  n = std::min(n, compliance_torso_Ab_right_log.size());
  n = std::min(n, compliance_torso_Ab_valid_log.size());
  return n;
}

void saveEstimateForceLogs() {
  if (!measured_wrist_admittance_log.empty()) {
    std::ofstream measured_file("/tmp/crg_measured_wrist_state.txt");
    measured_file << "time";
    for (const auto* hand : {"l", "r"}) {
      for (const auto* field : {"actual_p", "actual_v", "nominal_p", "nominal_v", "nominal_a", "command_a"}) {
        for (const auto* axis : {"x", "y", "z"})
          measured_file << " " << hand << "_" << field << "_" << axis;
      }
    }
    measured_file << "\n" << std::setprecision(17);
    for (const auto& row : measured_wrist_admittance_log)
      measured_file << row.transpose() << "\n";
  }
  std::ofstream metadata_file("/tmp/compliance_test_metadata.txt");
  metadata_file << compliance_test_metadata;

  std::ofstream left_wrist_file("/tmp/estimated_force_left_wrist.txt");
  for (const auto& v : left_wrist_wrench_log) {
    left_wrist_file << v.transpose() << "\n";
  }

  std::ofstream right_wrist_file("/tmp/estimated_force_right_wrist.txt");
  for (const auto& v : right_wrist_wrench_log) {
    right_wrist_file << v.transpose() << "\n";
  }

  std::ofstream left_wrist_filtered_file("/tmp/estimated_force_left_wrist_filtered.txt");
  for (const auto& v : left_wrist_wrench_filtered_log) {
    left_wrist_filtered_file << v.transpose() << "\n";
  }

  std::ofstream right_wrist_filtered_file("/tmp/estimated_force_right_wrist_filtered.txt");
  for (const auto& v : right_wrist_wrench_filtered_log) {
    right_wrist_filtered_file << v.transpose() << "\n";
  }

  std::ofstream compliance_file("/tmp/compliance_hand_state.txt");
  compliance_file << "time "
                  << "l_dx0 l_dx1 l_dx2 l_dx3 l_dx4 l_dx5 "
                  << "l_ddx0 l_ddx1 l_ddx2 l_ddx3 l_ddx4 l_ddx5 "
                  << "l_dddx0 l_dddx1 l_dddx2 l_dddx3 l_dddx4 l_dddx5 "
                  << "r_dx0 r_dx1 r_dx2 r_dx3 r_dx4 r_dx5 "
                  << "r_ddx0 r_ddx1 r_ddx2 r_ddx3 r_ddx4 r_ddx5 "
                  << "r_dddx0 r_dddx1 r_dddx2 r_dddx3 r_dddx4 r_dddx5\n";

  const std::size_t n_compliance = std::min(
      compliance_time_log.size(),
      std::min(
          compliance_delta_x_left_log.size(),
          std::min(
              compliance_delta_x_right_log.size(),
              std::min(
                  compliance_delta_dx_left_log.size(),
                  std::min(
                      compliance_delta_dx_right_log.size(),
                      std::min(
                          compliance_delta_ddx_left_log.size(),
                          compliance_delta_ddx_right_log.size()))))));

  for (std::size_t i = 0; i < n_compliance; ++i) {
    compliance_file << compliance_time_log[i] << " "
                    << compliance_delta_x_left_log[i].transpose() << " "
                    << compliance_delta_dx_left_log[i].transpose() << " "
                    << compliance_delta_ddx_left_log[i].transpose() << " "
                    << compliance_delta_x_right_log[i].transpose() << " "
                    << compliance_delta_dx_right_log[i].transpose() << " "
                    << compliance_delta_ddx_right_log[i].transpose() << "\n";
  }

  std::ofstream crg_gait_input_file("/tmp/crg_gait_input.txt");
  crg_gait_input_file << std::setprecision(17)
      << "time valid "
      << "l_dxf0 l_dxf1 l_dxf2 l_dxf3 l_dxf4 l_dxf5 "
      << "r_dxf0 r_dxf1 r_dxf2 r_dxf3 r_dxf4 r_dxf5\n";
  const std::size_t n_crg_gait_input = std::min(
      crg_gait_input_time_log.size(),
      std::min(
          crg_gait_input_valid_log.size(),
          std::min(
              crg_gait_delta_xc_left_filtered_log.size(),
              crg_gait_delta_xc_right_filtered_log.size())));
  for (std::size_t i = 0; i < n_crg_gait_input; ++i) {
    crg_gait_input_file
        << crg_gait_input_time_log[i] << " "
        << crg_gait_input_valid_log[i] << " "
        << crg_gait_delta_xc_left_filtered_log[i].transpose() << " "
        << crg_gait_delta_xc_right_filtered_log[i].transpose() << "\n";
  }

  std::ofstream torso_compliance_file("/tmp/compliance_torso_state.txt");
  torso_compliance_file << "time "
                        << "l_w0 l_w1 l_w2 l_w3 l_w4 l_w5 "
                        << "r_w0 r_w1 r_w2 r_w3 r_w4 r_w5 "
                        << "l_manual_dx0 l_manual_dx1 l_manual_dx2 l_manual_dx3 l_manual_dx4 l_manual_dx5 "
                        << "r_manual_dx0 r_manual_dx1 r_manual_dx2 r_manual_dx3 r_manual_dx4 r_manual_dx5 "
                        << "l_dx0 l_dx1 l_dx2 l_dx3 l_dx4 l_dx5 "
                        << "r_dx0 r_dx1 r_dx2 r_dx3 r_dx4 r_dx5 "
                        << "l_dxf0 l_dxf1 l_dxf2 l_dxf3 l_dxf4 l_dxf5 "
                        << "r_dxf0 r_dxf1 r_dxf2 r_dxf3 r_dxf4 r_dxf5 "
                        << "xb0 xb1 xb2 xb3 xb4 xb5 "
                        << "xbf0 xbf1 xbf2 xbf3 xbf4 xbf5 "
                        << "xbfinal0 xbfinal1 xbfinal2 xbfinal3 xbfinal4 xbfinal5 "
                        << "dxb0 dxb1 dxb2 dxb3 dxb4 dxb5 "
                        << "l_arm0 l_arm1 l_arm2 l_arm3 l_arm4 l_arm5 "
                        << "r_arm0 r_arm1 r_arm2 r_arm3 r_arm4 r_arm5 "
                        << "l_darm0 l_darm1 l_darm2 l_darm3 l_darm4 l_darm5 "
                        << "r_darm0 r_darm1 r_darm2 r_darm3 r_darm4 r_darm5 "
                        << "qp_solved\n";

  const std::size_t n_torso_compliance = torsoComplianceLogSampleCount();
  for (std::size_t i = 0; i < n_torso_compliance; ++i) {
    torso_compliance_file << compliance_torso_time_log[i] << " "
                          << compliance_torso_wrench_left_log[i].transpose() << " "
                          << compliance_torso_wrench_right_log[i].transpose() << " "
                          << compliance_torso_manual_delta_xc_left_log[i].transpose() << " "
                          << compliance_torso_manual_delta_xc_right_log[i].transpose() << " "
                          << compliance_torso_delta_xc_left_log[i].transpose() << " "
                          << compliance_torso_delta_xc_right_log[i].transpose() << " "
                          << compliance_torso_delta_xc_left_filtered_log[i].transpose() << " "
                          << compliance_torso_delta_xc_right_filtered_log[i].transpose() << " "
                          << compliance_torso_delta_xb_log[i].transpose() << " "
                          << compliance_torso_delta_xb_filtered_log[i].transpose() << " "
                          << compliance_torso_delta_xb_final_log[i].transpose() << " "
                          << compliance_torso_delta_dxb_log[i].transpose() << " "
                          << compliance_torso_delta_x_left_arm_log[i].transpose() << " "
                          << compliance_torso_delta_x_right_arm_log[i].transpose() << " "
                          << compliance_torso_delta_dx_left_arm_log[i].transpose() << " "
                          << compliance_torso_delta_dx_right_arm_log[i].transpose() << " "
                          << compliance_torso_qp_solved_log[i] << "\n";
  }

  std::ofstream torso_jacobian_file("/tmp/compliance_torso_jacobian.txt");
  torso_jacobian_file << "time valid ";
  for (int side = 0; side < 2; ++side) {
    const char prefix = (side == 0) ? 'l' : 'r';
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 3; ++c) {
        torso_jacobian_file << prefix << "_Ab_" << r << "_" << c;
        if (!(side == 1 && r == 5 && c == 2)) {
          torso_jacobian_file << " ";
        }
      }
    }
  }
  torso_jacobian_file << "\n";
  for (std::size_t i = 0; i < n_torso_compliance; ++i) {
    torso_jacobian_file << compliance_torso_time_log[i] << " "
                        << compliance_torso_Ab_valid_log[i] << " ";
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 3; ++c) {
        torso_jacobian_file << compliance_torso_Ab_left_log[i](r, c) << " ";
      }
    }
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 3; ++c) {
        torso_jacobian_file << compliance_torso_Ab_right_log[i](r, c);
        if (!(r == 5 && c == 2)) {
          torso_jacobian_file << " ";
        }
      }
    }
    torso_jacobian_file << "\n";
  }

  std::ofstream validation_file("/tmp/wrist_force_validation.txt");
  validation_file << std::setprecision(17)
                  << "command_time measurement_time "
                  << "l_gt_fx l_gt_fy l_gt_fz "
                  << "l_gt_tx l_gt_ty l_gt_tz "
                  << "l_est_fx l_est_fy l_est_fz "
                  << "l_est_tx l_est_ty l_est_tz "
                  << "l_estf_fx l_estf_fy l_estf_fz "
                  << "l_estf_tx l_estf_ty l_estf_tz "
                  << "r_gt_fx r_gt_fy r_gt_fz "
                  << "r_gt_tx r_gt_ty r_gt_tz "
                  << "r_est_fx r_est_fy r_est_fz "
                  << "r_est_tx r_est_ty r_est_tz "
                  << "r_estf_fx r_estf_fy r_estf_fz "
                  << "r_estf_tx r_estf_ty r_estf_tz\n";

  const std::size_t n = std::min(
      wrist_force_time_log.size(),
      std::min(
          wrist_force_measurement_time_log.size(),
          std::min(
            left_wrist_force_gt_log.size(),
            std::min(
              right_wrist_force_gt_log.size(),
              std::min(
                left_wrist_torque_gt_log.size(),
                std::min(
                  right_wrist_torque_gt_log.size(),
                  std::min(
                    left_wrist_wrench_log.size(),
                    std::min(
                      right_wrist_wrench_log.size(),
                      std::min(left_wrist_wrench_filtered_log.size(), right_wrist_wrench_filtered_log.size())
                    )
                  )
                )
              )
            ))
          )
        );

        for (std::size_t i = 0; i < n; ++i) {
        validation_file << wrist_force_time_log[i] << " "
                << wrist_force_measurement_time_log[i] << " "
                << left_wrist_force_gt_log[i].x() << " "
                << left_wrist_force_gt_log[i].y() << " "
                << left_wrist_force_gt_log[i].z() << " "
                << left_wrist_torque_gt_log[i].x() << " "
                << left_wrist_torque_gt_log[i].y() << " "
                << left_wrist_torque_gt_log[i].z() << " "
                << left_wrist_wrench_log[i](0) << " "
                << left_wrist_wrench_log[i](1) << " "
                << left_wrist_wrench_log[i](2) << " "
                << left_wrist_wrench_log[i](3) << " "
                << left_wrist_wrench_log[i](4) << " "
                << left_wrist_wrench_log[i](5) << " "
                << left_wrist_wrench_filtered_log[i](0) << " "
                << left_wrist_wrench_filtered_log[i](1) << " "
                << left_wrist_wrench_filtered_log[i](2) << " "
                << left_wrist_wrench_filtered_log[i](3) << " "
                << left_wrist_wrench_filtered_log[i](4) << " "
                << left_wrist_wrench_filtered_log[i](5) << " "
                << right_wrist_force_gt_log[i].x() << " "
                << right_wrist_force_gt_log[i].y() << " "
                << right_wrist_force_gt_log[i].z() << " "
                << right_wrist_torque_gt_log[i].x() << " "
                << right_wrist_torque_gt_log[i].y() << " "
                << right_wrist_torque_gt_log[i].z() << " "
                << right_wrist_wrench_log[i](0) << " "
                << right_wrist_wrench_log[i](1) << " "
                << right_wrist_wrench_log[i](2) << " "
                << right_wrist_wrench_log[i](3) << " "
                << right_wrist_wrench_log[i](4) << " "
                << right_wrist_wrench_log[i](5) << " "
                << right_wrist_wrench_filtered_log[i](0) << " "
                << right_wrist_wrench_filtered_log[i](1) << " "
                << right_wrist_wrench_filtered_log[i](2) << " "
                << right_wrist_wrench_filtered_log[i](3) << " "
                << right_wrist_wrench_filtered_log[i](4) << " "
                << right_wrist_wrench_filtered_log[i](5) << "\n";
        }

            std::ofstream applied_force_file("/tmp/applied_external_wrist_force.txt");
            applied_force_file << std::setprecision(17)
                     << "time segment_index target_l_fx target_r_fx envelope_scale "
                     << "l_enabled l_px l_py l_pz l_fx l_fy l_fz l_tx l_ty l_tz "
                     << "r_enabled r_px r_py r_pz r_fx r_fy r_fz r_tx r_ty r_tz\n";

            std::size_t n_applied = std::min(
              wrist_force_time_log.size(),
              std::min(
                left_wrist_force_point_log.size(),
                std::min(
                  right_wrist_force_point_log.size(),
                  std::min(
                    left_wrist_force_gt_log.size(),
                    std::min(
                      right_wrist_force_gt_log.size(),
                      std::min(
                        left_wrist_torque_gt_log.size(),
                        right_wrist_torque_gt_log.size()
                      )
                    )
                  )
                )
              )
            );
            n_applied = std::min(
                n_applied,
                std::min(
                    external_force_segment_index_log.size(),
                    std::min(
                        external_force_target_left_fx_log.size(),
                        std::min(
                            external_force_target_right_fx_log.size(),
                            external_force_envelope_scale_log.size()))));

            for (std::size_t i = 0; i < n_applied; ++i) {
            applied_force_file << wrist_force_time_log[i] << " "
                       << external_force_segment_index_log[i] << " "
                       << external_force_target_left_fx_log[i] << " "
                       << external_force_target_right_fx_log[i] << " "
                       << external_force_envelope_scale_log[i] << " "
                       << left_wrist_force_enabled_log[i] << " "
                       << left_wrist_force_point_log[i].x() << " "
                       << left_wrist_force_point_log[i].y() << " "
                       << left_wrist_force_point_log[i].z() << " "
                       << left_wrist_force_gt_log[i].x() << " "
                       << left_wrist_force_gt_log[i].y() << " "
                       << left_wrist_force_gt_log[i].z() << " "
                       << left_wrist_torque_gt_log[i].x() << " "
                       << left_wrist_torque_gt_log[i].y() << " "
                       << left_wrist_torque_gt_log[i].z() << " "
                       << right_wrist_force_enabled_log[i] << " "
                       << right_wrist_force_point_log[i].x() << " "
                       << right_wrist_force_point_log[i].y() << " "
                       << right_wrist_force_point_log[i].z() << " "
                       << right_wrist_force_gt_log[i].x() << " "
                       << right_wrist_force_gt_log[i].y() << " "
                       << right_wrist_force_gt_log[i].z() << " "
                       << right_wrist_torque_gt_log[i].x() << " "
                       << right_wrist_torque_gt_log[i].y() << " "
                       << right_wrist_torque_gt_log[i].z() << "\n";
            }

  const auto valid_joint_pairs = getValidJointNameIndexPairs();
  std::vector<std::pair<std::string, int>> available_joint_pairs;
  available_joint_pairs.reserve(valid_joint_pairs.size());
  for (const auto& [joint_name, idx] : valid_joint_pairs) {
    auto it = all_joint_motor_log.find(joint_name);
    if (it != all_joint_motor_log.end() && !it->second.empty()) {
      available_joint_pairs.emplace_back(joint_name, idx);
    }
  }

  std::ofstream motor_source_file("/tmp/all_joint_motor_source.txt");
  std::ofstream motor_joint_names_file("/tmp/all_joint_motor_names.txt");
  std::ofstream motor_time_file("/tmp/all_joint_motor_time.txt");
  std::ofstream motor_q_file("/tmp/all_joint_motor_q.txt");
  std::ofstream motor_dq_file("/tmp/all_joint_motor_dq.txt");
  std::ofstream motor_ddq_file("/tmp/all_joint_motor_ddq.txt");
  std::ofstream motor_tau_est_file("/tmp/all_joint_motor_tau_est.txt");
  std::ofstream motor_tau_applied_file("/tmp/all_joint_motor_tau_applied.txt");

  if (!available_joint_pairs.empty()) {
    std::size_t n_motor = all_joint_motor_time_log.size();
    for (const auto& [joint_name, idx] : available_joint_pairs) {
      auto it = all_joint_motor_log.find(joint_name);
      if (it == all_joint_motor_log.end()) {
        n_motor = 0;
        break;
      }
      n_motor = std::min(n_motor, it->second.size());
    }

    motor_source_file << "source=sdk_low_state\n";
    motor_source_file << "samples=" << n_motor << "\n";
    motor_source_file << "joints=" << available_joint_pairs.size() << "\n";

    for (const auto& [joint_name, idx] : available_joint_pairs) {
      motor_joint_names_file << joint_name << "\n";
    }

    for (std::size_t i = 0; i < n_motor; ++i) {
      motor_time_file << all_joint_motor_time_log[i] << "\n";

      for (std::size_t j = 0; j < available_joint_pairs.size(); ++j) {
        const auto& [joint_name, idx] = available_joint_pairs[j];
        const auto& sample = all_joint_motor_log[joint_name][i];
        motor_q_file << sample[0];
        motor_dq_file << sample[1];
        motor_ddq_file << sample[2];
        motor_tau_est_file << sample[3];
        motor_tau_applied_file << sample[4];
        if (j + 1 < available_joint_pairs.size()) {
          motor_q_file << " ";
          motor_dq_file << " ";
          motor_ddq_file << " ";
          motor_tau_est_file << " ";
          motor_tau_applied_file << " ";
        }
      }

      motor_q_file << "\n";
      motor_dq_file << "\n";
      motor_ddq_file << "\n";
      motor_tau_est_file << "\n";
      motor_tau_applied_file << "\n";
    }
  } else {
    motor_source_file << "source=sdk_low_state\n";
    motor_source_file << "samples=0\n";
    motor_source_file << "joints=0\n";
    motor_source_file << "note=no lowstate motor samples captured in this run\n";
  }

}

template <typename T>
class DataBuffer {
 public:
  void SetData(const T &newData) {
    std::unique_lock<std::shared_mutex> lock(mutex);
    data = std::make_shared<T>(newData);
  }

  std::shared_ptr<const T> GetData() {
    std::shared_lock<std::shared_mutex> lock(mutex);
    return data ? data : nullptr;
  }

  void Clear() {
    std::unique_lock<std::shared_mutex> lock(mutex);
    data = nullptr;
  }

 private:
  std::shared_ptr<T> data;
  std::shared_mutex mutex;
};

const int G1_NUM_MOTOR = 29;
struct ImuState {
  std::array<float, 4> quaternion = {};
  std::array<float, 3> rpy = {};
  std::array<float, 3> omega = {};
  std::array<float, 3> accelerometer = {};
};
struct MotorCommand {
  std::array<float, G1_NUM_MOTOR> q_target = {};
  std::array<float, G1_NUM_MOTOR> dq_target = {};
  std::array<float, G1_NUM_MOTOR> kp = {};
  std::array<float, G1_NUM_MOTOR> kd = {};
  std::array<float, G1_NUM_MOTOR> tau_ff = {};
};
struct MotorState {
  std::array<float, G1_NUM_MOTOR> q = {};
  std::array<float, G1_NUM_MOTOR> dq = {};
  std::array<float, G1_NUM_MOTOR> ddq = {};
  std::array<float, G1_NUM_MOTOR> tau_est = {};
};


// Stiffness for all G1 Joints
std::array<float, G1_NUM_MOTOR> Kp{
  700, 700, 700, 1000, 900, 500,      // legs sx
  700, 700, 700, 1000, 900, 500,      // legs dx
  400, 400, 400,                       // waist yaw/roll/pitch
  300, 300, 300, 300,  200, 200, 200,  // arms sx
  300, 300, 300, 300,  200, 200, 200   // arms dx
};

// std::array<float, G1_NUM_MOTOR> Kp = {
//   25, 25, 25, 25, 25, 25, // legs sx
//   25, 25, 25, 25, 25, 25, // legs dx
//   25, 25, 25,                   // waist
//   25, 25, 25, 25, 25, 25, 25,   // arms sx
//   25, 25, 25, 25, 25, 25, 25    // arms dx
// };

// Damping for all G1 Joints
std::array<float, G1_NUM_MOTOR> Kd{
  10, 10, 10, 10, 10, 10,     // legs sx
  10, 10, 10, 10, 10, 10,     // legs dx
  10, 10, 10,                  // waist yaw/roll/pitch
  10, 10, 10, 10, 10, 10, 10,  // arms sx
  10, 10, 10, 10, 10, 10, 10   // arms dx
};

//assign at each value of kd twice the square root of the corresponding kp value
// std::array<float, G1_NUM_MOTOR> Kd = {
//   2*sqrt(Kp[0]), 2*sqrt(Kp[1]), 2*sqrt(Kp[2]), 2*sqrt(Kp[3]), 2*sqrt(Kp[4]), 2*sqrt(Kp[5]), // legs sx
//   2*sqrt(Kp[6]), 2*sqrt(Kp[7]), 2*sqrt(Kp[8]), 2*sqrt(Kp[9]), 2*sqrt(Kp[10]), 2*sqrt(Kp[11]), // legs dx
//   2*sqrt(Kp[12]), 2*sqrt(Kp[13]), 2*sqrt(Kp[14]), // waist
//   2*sqrt(Kp[15]), 2*sqrt(Kp[16]), 2*sqrt(Kp[17]), 2*sqrt(Kp[18]), 2*sqrt(Kp[19]), 2*sqrt(Kp[20]), 2*sqrt(Kp[21]), // arms sx
//   2*sqrt(Kp[22]), 2*sqrt(Kp[23]), 2*sqrt(Kp[24]), 2*sqrt(Kp[25]), 2*sqrt(Kp[26]), 2*sqrt(Kp[27]), 2*sqrt(Kp[28]) // arms dx
// };

std::mutex stateMutex;
DataBuffer<MotorState> motor_state_buffer_;
DataBuffer<MotorCommand> motor_command_buffer_;
uint8_t mode_machine_ = 0;

enum class Mode {
PR = 0,  // Series Control for Ptich/Roll Joints
AB = 1   // Parallel Control for A/B Joints
};

// make a map between joint name and robot joint index
std::map<std::string, int> joint_name_to_index = {
  {"left_hip_pitch_joint", 0},
  {"left_hip_roll_joint", 1},
  {"left_hip_yaw_joint", 2},
  {"left_knee_joint", 3},
  {"left_ankle_pitch_joint", 4},
  {"left_ankle_roll_joint", 5},
  {"right_hip_pitch_joint", 6},
  {"right_hip_roll_joint", 7},
  {"right_hip_yaw_joint", 8},
  {"right_knee_joint", 9},
  {"right_ankle_pitch_joint", 10},
  {"right_ankle_roll_joint", 11},
  {"waist_yaw_joint", 12},
  {"waist_roll_joint", 13},
  {"waist_pitch_joint", 14},
  {"left_shoulder_pitch_joint", 15},
  {"left_shoulder_roll_joint", 16},
  {"left_shoulder_yaw_joint", 17},
  {"left_elbow_joint", 18},
  {"left_wrist_roll_joint", 19},
  {"left_wrist_pitch_joint", 20},   // NOTE INVALID for g1 23dof
  {"left_wrist_yaw_joint", 21},       // NOTE INVALID for g1 23dof
  {"right_shoulder_pitch_joint", 22},
  {"right_shoulder_roll_joint", 23},
  {"right_shoulder_yaw_joint", 24},
  {"right_elbow_joint", 25},
  {"right_wrist_roll_joint", 26},
  {"right_wrist_pitch_joint", 27}, // NOTE INVALID for g1 23dof
  {"right_wrist_yaw_joint", 28}      // NOTE INVALID for g1 23dof
};

int getControlledJointIndex(const std::string& joint_name) {
  auto it = joint_name_to_index.find(joint_name);
  if (it == joint_name_to_index.end()) {
    return -1;
  }

  const int idx = it->second;
  return (idx >= 0 && idx < G1_NUM_MOTOR) ? idx : -1;
}

bool isHandJoint(const std::string& joint_name) {
  return joint_name.find("_hand_") != std::string::npos;
}

double nominalTorqueLimitNm(const std::string& joint_name) {
  if (joint_name.find("_knee_joint") != std::string::npos) {
    return 139.0;
  }
  if (joint_name.find("_hip_") != std::string::npos) {
    return 88.0;
  }
  if (joint_name == "waist_yaw_joint") {
    return 88.0;
  }
  if (joint_name == "waist_roll_joint" || joint_name == "waist_pitch_joint") {
    return 50.0;
  }
  if (joint_name.find("_ankle_") != std::string::npos) {
    return 50.0;
  }
  if (joint_name.find("_wrist_pitch_joint") != std::string::npos ||
      joint_name.find("_wrist_yaw_joint") != std::string::npos) {
    return 5.0;
  }
  if (joint_name.find("_shoulder_") != std::string::npos ||
      joint_name.find("_elbow_joint") != std::string::npos ||
      joint_name.find("_wrist_roll_joint") != std::string::npos) {
    return 25.0;
  }
  if (joint_name.find("_hand_thumb_0_joint") != std::string::npos) {
    return 2.45;
  }
  if (isHandJoint(joint_name)) {
    return 1.4;
  }
  return 0.0;
}

double clampJointTorque(
    const std::string& joint_name,
    double tau,
    double limit_scale) {
  if (limit_scale <= 0.0) {
    return tau;
  }
  const double limit = nominalTorqueLimitNm(joint_name) * limit_scale;
  if (limit <= 0.0) {
    return tau;
  }
  return std::clamp(tau, -limit, limit);
}

struct FootContactPointDiag {
  std::string side;
  int geom_id;
  Eigen::Vector3d point;
  double normal_extent;
  double surface_z;
};

std::vector<FootContactPointDiag> getFootContactPointDiagnostics(
    const mjModel* model,
    const mjData* data) {
  std::vector<FootContactPointDiag> points;
  const int left_body_id = mj_name2id(model, mjOBJ_BODY, "left_ankle_roll_link");
  const int right_body_id = mj_name2id(model, mjOBJ_BODY, "right_ankle_roll_link");

  for (int geom_id = 0; geom_id < model->ngeom; ++geom_id) {
    const int body_id = model->geom_bodyid[geom_id];
    std::string side;
    if (body_id == left_body_id) {
      side = "left";
    } else if (body_id == right_body_id) {
      side = "right";
    } else {
      continue;
    }

    const Eigen::Vector3d center(
        data->geom_xpos[3 * geom_id + 0],
        data->geom_xpos[3 * geom_id + 1],
        data->geom_xpos[3 * geom_id + 2]);
    if (model->geom_type[geom_id] == mjGEOM_SPHERE) {
      const double radius = model->geom_size[3 * geom_id];
      const Eigen::Vector3d surface_point =
          center - radius * Eigen::Vector3d::UnitZ();
      points.push_back(
          {side, geom_id, surface_point, radius, surface_point.z()});
      continue;
    }

    const char* geom_name =
        mj_id2name(model, mjOBJ_GEOM, geom_id);
    if (model->geom_type[geom_id] != mjGEOM_BOX ||
        geom_name == nullptr ||
        std::string(geom_name).find("_foot_contact") ==
            std::string::npos) {
      continue;
    }

    Eigen::Matrix3d rotation;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        rotation(row, col) =
            data->geom_xmat[9 * geom_id + 3 * row + col];
      }
    }
    const double half_x = model->geom_size[3 * geom_id + 0];
    const double half_y = model->geom_size[3 * geom_id + 1];
    const double half_z = model->geom_size[3 * geom_id + 2];
    for (const double sx : {-1.0, 1.0}) {
      for (const double sy : {-1.0, 1.0}) {
        const Eigen::Vector3d surface_point =
            center +
            rotation * Eigen::Vector3d(
                sx * half_x, sy * half_y, -half_z);
        points.push_back(
            {side, geom_id, surface_point, half_z, surface_point.z()});
      }
    }
  }

  return points;
}

double computeMujocoTotalMass(const mjModel* model) {
  double total_mass = 0.0;
  for (int body_id = 1; body_id < model->nbody; ++body_id) {
    total_mass += std::max(0.0, static_cast<double>(model->body_mass[body_id]));
  }
  return total_mass;
}

Eigen::Vector3d computeMujocoCom(const mjModel* model, const mjData* data) {
  Eigen::Vector3d weighted_sum = Eigen::Vector3d::Zero();
  const double total_mass = computeMujocoTotalMass(model);
  if (total_mass <= 0.0) {
    return Eigen::Vector3d::Zero();
  }

  for (int body_id = 1; body_id < model->nbody; ++body_id) {
    const double mass = model->body_mass[body_id];
    if (mass <= 0.0) {
      continue;
    }
    weighted_sum += mass * Eigen::Vector3d(
        data->xipos[3 * body_id + 0],
        data->xipos[3 * body_id + 1],
        data->xipos[3 * body_id + 2]);
  }
  return weighted_sum / total_mass;
}

bool getFootSurfaceHeightRange(
    const mjModel* model,
    const mjData* data,
    double& min_surface_z,
    double& max_surface_z) {
  const auto points = getFootContactPointDiagnostics(model, data);
  if (points.empty()) {
    return false;
  }

  min_surface_z = std::numeric_limits<double>::infinity();
  max_surface_z = -std::numeric_limits<double>::infinity();
  for (const auto& point : points) {
    min_surface_z = std::min(min_surface_z, point.surface_z);
    max_surface_z = std::max(max_surface_z, point.surface_z);
  }
  return true;
}

double computeTotalContactForceZ(const mjModel* model, const mjData* data) {
  double total_fz = 0.0;
  double force_contact[6];
  for (int contact_id = 0; contact_id < data->ncon; ++contact_id) {
    mj_contactForce(model, data, contact_id, force_contact);
    double force_world_z = 0.0;
    for (int col = 0; col < 3; ++col) {
      force_world_z += data->contact[contact_id].frame[3 * col + 2] * force_contact[col];
    }
    total_fz += force_world_z;
  }
  return total_fz;
}

void printInitialStanceDiagnostics(
    const mjModel* model,
    const mjData* data,
    const std::string& label) {
  const auto points = getFootContactPointDiagnostics(model, data);
  const Eigen::Vector3d com = computeMujocoCom(model, data);
  const double total_mass = computeMujocoTotalMass(model);

  if (points.empty()) {
    std::cout << "[stance-diag] " << label
              << " no supported foot-contact geoms found on ankle roll bodies."
              << std::endl;
    return;
  }

  double min_x = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
  double min_surface_z = std::numeric_limits<double>::infinity();
  double max_surface_z = -std::numeric_limits<double>::infinity();

  for (const auto& point : points) {
    min_x = std::min(min_x, point.point.x());
    max_x = std::max(max_x, point.point.x());
    min_y = std::min(min_y, point.point.y());
    max_y = std::max(max_y, point.point.y());
    min_surface_z = std::min(min_surface_z, point.surface_z);
    max_surface_z = std::max(max_surface_z, point.surface_z);
  }

  const bool com_in_bbox =
      com.x() >= min_x && com.x() <= max_x &&
      com.y() >= min_y && com.y() <= max_y;
  const double support_margin = std::min({
      com.x() - min_x,
      max_x - com.x(),
      com.y() - min_y,
      max_y - com.y()
  });

  std::cout << "[stance-diag] " << label
            << " base_z=" << data->qpos[2]
            << " mass=" << total_mass
            << " weight=" << total_mass * 9.81
            << " com=[" << com.x() << ", " << com.y() << ", " << com.z() << "]"
            << " support_x=[" << min_x << ", " << max_x << "]"
            << " support_y=[" << min_y << ", " << max_y << "]"
            << " com_in_support_bbox=" << (com_in_bbox ? "yes" : "no")
            << " support_margin=" << support_margin
            << " min_foot_surface_z=" << min_surface_z
            << " max_foot_surface_z=" << max_surface_z
            << " foot_points=" << points.size()
            << std::endl;

  for (const auto& point : points) {
    std::cout << "[stance-foot] " << label
              << " side=" << point.side
              << " geom_id=" << point.geom_id
              << " support_point=[" << point.point.x()
              << ", " << point.point.y()
              << ", " << point.point.z() << "]"
              << " normal_extent=" << point.normal_extent
              << " surface_z=" << point.surface_z
              << std::endl;
  }
}

void printRuntimeStanceDiagnostics(
    const mjModel* model,
    const mjData* data) {
  double min_surface_z = 0.0;
  double max_surface_z = 0.0;
  const bool has_foot_height =
      getFootSurfaceHeightRange(model, data, min_surface_z, max_surface_z);
  const Eigen::Vector3d com = computeMujocoCom(model, data);
  const double total_mass = computeMujocoTotalMass(model);
  const Eigen::Quaterniond base_quat(
      data->qpos[3],
      data->qpos[4],
      data->qpos[5],
      data->qpos[6]);
  const Eigen::Vector3d base_rpy =
      base_quat.normalized().toRotationMatrix().eulerAngles(0, 1, 2);
  const auto points = getFootContactPointDiagnostics(model, data);
  bool has_support_bbox = !points.empty();
  double min_x = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
  for (const auto& point : points) {
    min_x = std::min(min_x, point.point.x());
    max_x = std::max(max_x, point.point.x());
    min_y = std::min(min_y, point.point.y());
    max_y = std::max(max_y, point.point.y());
  }
  const bool com_in_bbox =
      has_support_bbox &&
      com.x() >= min_x && com.x() <= max_x &&
      com.y() >= min_y && com.y() <= max_y;
  const double support_margin = has_support_bbox
      ? std::min({
            com.x() - min_x,
            max_x - com.x(),
            com.y() - min_y,
            max_y - com.y()})
      : 0.0;

  std::cout << "[runtime-stance] t=" << data->time
            << " base_z=" << data->qpos[2]
            << " base_rpy=[" << base_rpy.x()
            << ", " << base_rpy.y()
            << ", " << base_rpy.z() << "]"
            << " weight=" << total_mass * 9.81
            << " com=[" << com.x() << ", " << com.y() << ", " << com.z() << "]"
            << " com_in_support_bbox=" << (com_in_bbox ? "yes" : "no")
            << " support_margin=" << support_margin
            << " ncon=" << data->ncon
            << " contact_fz=" << computeTotalContactForceZ(model, data);
  if (has_foot_height) {
    std::cout << " foot_surface_z=[" << min_surface_z
              << ", " << max_surface_z << "]";
  }
  std::cout << std::endl;
}

std::vector<std::pair<std::string, int>> getValidJointNameIndexPairs() {
  std::vector<std::pair<std::string, int>> valid_joint_pairs;
  valid_joint_pairs.reserve(joint_name_to_index.size());

  for (const auto& [joint_name, idx] : joint_name_to_index) {
    if (idx >= 0 && idx < G1_NUM_MOTOR) {
      valid_joint_pairs.emplace_back(joint_name, idx);
    }
  }

  std::sort(valid_joint_pairs.begin(), valid_joint_pairs.end(),
            [](const auto& a, const auto& b) {
              return a.second < b.second;
            });

  return valid_joint_pairs;
}

inline uint32_t Crc32Core(uint32_t *ptr, uint32_t len) {
  uint32_t xbit = 0;
  uint32_t data = 0;
  uint32_t CRC32 = 0xFFFFFFFF;
  const uint32_t dwPolynomial = 0x04c11db7;
  for (uint32_t i = 0; i < len; i++) {
    xbit = 1 << 31;
    data = ptr[i];
    for (uint32_t bits = 0; bits < 32; bits++) {
      if (CRC32 & 0x80000000) {
        CRC32 <<= 1;
        CRC32 ^= dwPolynomial;
      } else
        CRC32 <<= 1;
      if (data & xbit) CRC32 ^= dwPolynomial;

      xbit >>= 1;
    }
  }
  return CRC32;
};

MotorState motor_state_data;
bool has_lowstate_data = false;
void LowStateHandler(const void* msg){
  LowState_ low_state = *(const LowState_*)msg;
  uint32_t crc_calc = Crc32Core((uint32_t*)&low_state, ((sizeof(LowState_) >> 2) -1));

  if (low_state.crc() != crc_calc) {
    std::cerr << "CRC32 mismatch in LowState message!" << std::endl;
    return;
  }

  std::lock_guard<std::mutex> lock(stateMutex);
  for (int i = 0; i < G1_NUM_MOTOR; ++i) {
    motor_state_data.q[i] = low_state.motor_state()[i].q();
    motor_state_data.dq[i] = low_state.motor_state()[i].dq();
    motor_state_data.ddq[i] = low_state.motor_state()[i].ddq();
    motor_state_data.tau_est[i] = low_state.motor_state()[i].tau_est();
  }
  has_lowstate_data = true;

  // update gamepad
  memcpy(rx_.buff, &low_state.wireless_remote()[0], 40);
  gamepad_.update(rx_.RF_RX);
  
  if (mode_machine_ != low_state.mode_machine()) {
    if (mode_machine_ == 0) {
      std::cout << "G1 type: " << unsigned(low_state.mode_machine()) << std::endl;
    }
    mode_machine_ = low_state.mode_machine();
  }
}

ImuState imu_state_data;
void imuTorsoHandler(const void* msg) {
  IMUState_ imu_state = *(const IMUState_*)msg;

  std::lock_guard<std::mutex> lock(stateMutex);
  imu_state_data.quaternion[0] = imu_state.quaternion()[0];
  imu_state_data.quaternion[1] = imu_state.quaternion()[1];
  imu_state_data.quaternion[2] = imu_state.quaternion()[2];
  imu_state_data.quaternion[3] = imu_state.quaternion()[3];

  imu_state_data.rpy[0] = imu_state.rpy()[0];
  imu_state_data.rpy[1] = imu_state.rpy()[1];
  imu_state_data.rpy[2] = imu_state.rpy()[2];

  imu_state_data.omega[0] = imu_state.gyroscope()[0];
  imu_state_data.omega[1] = imu_state.gyroscope()[1];
  imu_state_data.omega[2] = imu_state.gyroscope()[2];

  imu_state_data.accelerometer[0] = imu_state.accelerometer()[0];
  imu_state_data.accelerometer[1] = imu_state.accelerometer()[1];
  imu_state_data.accelerometer[2] = imu_state.accelerometer()[2];
}

std::string queryServiceName(std::string form,std::string name)
{
    if(form == "0")
    {
        if(name == "normal" ) return "sport_mode"; 
        if(name == "ai" ) return "ai_sport"; 
        if(name == "advanced" ) return "advanced_sport"; 
    }
    else
    {
        if(name == "ai-w" ) return "wheeled_sport(go2W)"; 
        if(name == "normal-w" ) return "wheeled_sport(b2W)";
    }
    return "";
}

int queryMotionStatus(std::shared_ptr<MotionSwitcherClient> msc)
{
    std::string robotForm,motionName;
    int motionStatus;
    int32_t ret = msc->CheckMode(robotForm,motionName);
    if (ret == 0) {
        std::cout << "CheckMode succeeded." << std::endl;
    } else {
        std::cout << "CheckMode failed. Error code: " << ret << std::endl;
    }
    if(motionName.empty())
    {
        std::cout << "The motion control-related service is deactivated." << std::endl;
        motionStatus = 0;
    }
    else
    {
        std::string serviceName = queryServiceName(robotForm,motionName);
        std::cout << "Service: "<< serviceName<< " is activate" << std::endl;
        motionStatus = 1;
    }
    return motionStatus;
};

void StandStillInfinete(const labrob::RobotState& infi_robot_state, mjModel* mj_model_ptr, mjData* mj_data_ptr){
      //   // update mujoco state with robot_state
        mj_data_ptr->qpos[0] = infi_robot_state.position.x();
        mj_data_ptr->qpos[1] = infi_robot_state.position.y();
        mj_data_ptr->qpos[2] = infi_robot_state.position.z();
        mj_data_ptr->qpos[3] = infi_robot_state.orientation.w();
        mj_data_ptr->qpos[4] = infi_robot_state.orientation.x();
        mj_data_ptr->qpos[5] = infi_robot_state.orientation.y();
        mj_data_ptr->qpos[6] = infi_robot_state.orientation.z();
        //rotate the linear velocity from world to body frame
        Eigen::Vector3d lin_vel_body = infi_robot_state.orientation.toRotationMatrix() * infi_robot_state.linear_velocity;
        mj_data_ptr->qvel[0] = lin_vel_body.x();
        mj_data_ptr->qvel[1] = lin_vel_body.y();
        mj_data_ptr->qvel[2] = lin_vel_body.z();
        mj_data_ptr->qvel[3] = infi_robot_state.angular_velocity.x();
        mj_data_ptr->qvel[4] = infi_robot_state.angular_velocity.y();
        mj_data_ptr->qvel[5] = infi_robot_state.angular_velocity.z();
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          std::string joint_name = std::string(mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id));
          mj_data_ptr->qpos[mj_model_ptr->jnt_qposadr[joint_id]] = infi_robot_state.joint_state[joint_name].pos;
          mj_data_ptr->qvel[mj_model_ptr->jnt_dofadr[joint_id]] = infi_robot_state.joint_state[joint_name].vel;
        }
}

void signalHandler(int signum) {
  std::cerr << "Received signal " << signum << ", exiting..." << std::endl;

  std::cout << "Exiting simulation loop." << std::endl;
  std::cout << "Do you want to save logs? [y/n]" << std::endl;
  std::string user_input;
  std::getline(std::cin, user_input);
  if(user_input == "y" || user_input == "Y" || user_input == "yes" || user_input == "Yes" || user_input == "YES"){
    std::cout << "Saving logs..." << std::endl;
    walking_manager.saveLogs();
    saveEstimateForceLogs();
    std::cout << "Logs saved." << std::endl;

    if(useRobot){
      std::string experiment_folder;
      bool experiment_folder_exists = true;
      int experiment_counter = 1;
      while (experiment_folder_exists) {
        if (!std::filesystem::exists("../experiments")) {
          std::filesystem::create_directory("../experiments");
          std::cout << "Created experiments directory." << std::endl;
        }
        experiment_folder = "../experiments/experiment_" + std::to_string(experiment_counter);
        experiment_folder_exists = std::filesystem::exists(experiment_folder);
        if (!experiment_folder_exists) {
          std::filesystem::create_directory(experiment_folder);
          std::cout << "Created experiment folder: " << experiment_folder << std::endl;
          break;
        }
        ++experiment_counter;
      }
      for (const auto& entry : std::filesystem::directory_iterator("/tmp")) {
        if (entry.is_regular_file() && entry.path().extension() == ".txt") {
            std::filesystem::path destination = experiment_folder / entry.path().filename();
            std::filesystem::copy_file(entry.path(), destination, std::filesystem::copy_options::overwrite_existing);
        }
      }
      // create a README file in the experiment folder
      std::ofstream readme_file(experiment_folder + "/README.txt");
      if (readme_file.is_open()) {
        readme_file << "This folder contains the results of the experiment.\n";
        readme_file << "The gains used for the experiment are:\n";
        readme_file << "Kp: ";
        for (const auto& kp : Kp) {
          readme_file << kp << " ";
        }
        readme_file << "\nKd: ";
        for (const auto& kd : Kd) {
          readme_file << kd << " ";
        }
        readme_file << "\n\n";
  
        //request text input from terminal and write the text on the readme file
        std::string user_input;
        std::cout << "Please enter a description of the experiment: ";
        std::getline(std::cin, user_input);
        if (user_input == "delete" || user_input == "remove" || user_input == "erase" || user_input == "trash") {
          std::cout << "Deleting experiment folder: " << experiment_folder << std::endl;
          std::filesystem::remove_all(experiment_folder);
          readme_file.close();
        }
        else{
          std::cout << "Experiment description: " << user_input << std::endl;
          readme_file << "Experiment description: " << user_input << "\n\n";
        }
  
        readme_file.close();
      }
    }
  }
  else{
    std::cout << "Logs not saved." << std::endl;
  }

  exit(signum);
}

labrob::RobotState
robot_state_from_mujoco(mjModel* m, mjData* d) {
  labrob::RobotState robot_state;

  robot_state.position = Eigen::Vector3d(
    d->qpos[0], d->qpos[1], d->qpos[2]
  );

  robot_state.orientation = Eigen::Quaterniond(
      d->qpos[3], d->qpos[4], d->qpos[5], d->qpos[6]
  );

  robot_state.linear_velocity = robot_state.orientation.toRotationMatrix().transpose() *
      Eigen::Vector3d(
          d->qvel[0], d->qvel[1], d->qvel[2]
      );

  robot_state.angular_velocity = Eigen::Vector3d(
    d->qvel[3], d->qvel[4], d->qvel[5]
  );

  for (int i = 1; i < m->njnt; ++i) {
    const char* name = mj_id2name(m, mjOBJ_JOINT, i);
    robot_state.joint_state[name].pos = d->qpos[m->jnt_qposadr[i]];
    robot_state.joint_state[name].vel = d->qvel[m->jnt_dofadr[i]];
    robot_state.joint_state[name].acc = d->qacc[m->jnt_dofadr[i]];
    robot_state.joint_state[name].eff = d->qfrc_actuator[m->jnt_dofadr[i]];
  }

  static double force[6];
  static double result[3];
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  robot_state.contact_points.resize(d->ncon);
  robot_state.contact_forces.resize(d->ncon);
  for (int i = 0; i < d->ncon; ++i) {
    mj_contactForce(m, d, i, force);
    //mju_rotVecMatT(result, force, d->contact[i].frame);
    mju_mulMatVec(result, d->contact[i].frame, force, 3, 3);
    for (int row = 0; row < 3; ++row) {
        result[row] = 0;
        for (int col = 0; col < 3; ++col) {
            result[row] += d->contact[i].frame[3 * col + row] * force[col];
        }
    }
    sum += Eigen::Vector3d(result);
    for (int j = 0; j < 3; ++j) {
      robot_state.contact_points[i](j) = d->contact[i].pos[j];
      robot_state.contact_forces[i](j) = result[j];
    }
  }

  robot_state.total_force = sum;

  return robot_state;
}

int main(const int argc, const char* argv[]) {

  struct ExternalFxSegment {
    double duration_sec = 0.0;
    double left_fx_newton = 0.0;
    double right_fx_newton = 0.0;
  };

  std::string netInterface;
  std::string sdkInterface;
  bool enable_external_left_force_test = false;
  bool external_left_fx_set = false;
  double external_left_fx_newton = 0.0;
  double external_left_fy_newton = 0.0;
  double external_left_fz_newton = 0.0;
  bool enable_external_left_torque_test = false;
  double external_left_tx_newton_meter = 0.0;
  double external_left_ty_newton_meter = 0.0;
  double external_left_tz_newton_meter = 0.0;
  bool enable_external_right_force_test = false;
  bool external_right_fx_set = false;
  double external_right_fx_newton = 0.0;
  double external_right_fy_newton = 0.0;
  double external_right_fz_newton = 0.0;
  bool enable_external_right_torque_test = false;
  double external_right_tx_newton_meter = 0.0;
  double external_right_ty_newton_meter = 0.0;
  double external_right_tz_newton_meter = 0.0;
  double external_force_start_sec = 5.0;
  double external_force_duration_sec = 2.0;
  bool external_force_duration_user_set = false;
  double external_force_ramp_sec = 0.2;
  std::vector<ExternalFxSegment> external_fx_segments;
  bool enable_collaborative_transport_force_profile = false;
  bool collaborative_transport_force_parameter_user_set = false;
  labrob::CollaborativeTransportForceProfile::Parameters
      collaborative_transport_force_parameters;
  bool enable_waist_yaw_sine_test = false;
  double waist_yaw_test_amp_nm = 0.0;
  double waist_yaw_test_freq_hz = 1.0;
  double waist_yaw_test_start_sec = 2.0;
  double waist_yaw_test_duration_sec = 5.0;
  double waist_yaw_test_max_tau_nm = 12.0;
  bool use_mujoco_step = false;
  double robot_opacity = 0.15;
  bool auto_save_logs = false;
  double stop_time_sec = -1.0;
  bool enable_torso_compliance_numeric_test = false;
  bool enable_torso_compliance_zero_input_test = false;
  bool enable_torso_compliance_wbc_test = false;
  bool wbc_use_interaction_wrench = true;
  double crg_rho = 1.0;
  double crg_admittance_scale = 1.0;
  constexpr double crg_admittance_scale_min = 0.1;
  constexpr double crg_admittance_scale_max = 2.0;
  constexpr double crg_base_ma_translation = 5.0;
  constexpr double crg_base_da_translation = 63.25;
  constexpr double crg_base_ka_translation = 200.0;
  double crg_admittance_translation_limit_m = 0.03;
  constexpr double crg_admittance_translation_limit_min_m = 0.005;
  constexpr double crg_admittance_translation_limit_max_m = 0.05;
  bool waist_yaw_compliance_kp_user_set = false;
  bool waist_yaw_compliance_kd_user_set = false;
  bool waist_roll_compliance_kp_user_set = false;
  bool waist_roll_compliance_kd_user_set = false;
  bool waist_pitch_compliance_kp_user_set = false;
  bool waist_pitch_compliance_kd_user_set = false;
  bool disable_feedback_loops = false;
  bool feedback_loop_option_user_set = false;
  bool enable_joint_pd_hold_test = false;
  double mujoco_torque_limit_scale = 1.0;
  bool auto_initial_base_height = false;
  double initial_foot_clearance = 0.001;
  bool enable_prescribed_gait_velocity_test = false;
  bool enable_crg_guided_gait_test = false;
  bool enable_thresholded_yaw_gait_test = false;
  bool thresholded_yaw_parameter_user_set = false;
  double gait_yaw_moment_enter_nm = 0.40;
  double gait_yaw_moment_exit_nm = 0.30;
  double gait_yaw_error_deadband_rad = 0.002;
  double gait_yaw_kp_per_sec = 0.35;
  double gait_yaw_rate_limit_radps = 0.004;
  double gait_yaw_step_limit_rad = 0.008;
  double gait_yaw_step_slew_rad = 0.003;
  double gait_yaw_total_limit_rad = 0.035;
  double prescribed_gait_vx_mps = 0.0;
  bool gait_both_hands_dx_set = false;
  bool gait_left_hand_dx_set = false;
  bool gait_right_hand_dx_set = false;
  double gait_both_hands_dx_m = 0.0;
  double gait_left_hand_dx_m = 0.0;
  double gait_right_hand_dx_m = 0.0;

  const auto parse_finite_double_argument =
      [](const char* option, const char* text, double& value) {
        char* end = nullptr;
        errno = 0;
        const double parsed = std::strtod(text, &end);
        if (end == text || end == nullptr || *end != '\0' ||
            errno == ERANGE || !std::isfinite(parsed)) {
          std::cerr
              << option << " requires a finite numeric value; received '"
              << text << "'." << std::endl;
          return false;
        }
        value = parsed;
        return true;
      };

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--sim") {
        useSim = true;
    } else if (a == "--robot" && i + 1 < argc) {
        useRobot = true;
        useSim = true;
        netInterface = argv[++i];
    } else if (a == "--sdk-interface" && i + 1 < argc) {
      sdkInterface = argv[++i];
    } else if (a == "--external-fx-segment") {
      if (i + 3 >= argc) {
        std::cerr
            << "--external-fx-segment requires exactly three values: "
            << "<duration_sec> <left_fx_N> <right_fx_N>."
            << std::endl;
        return -1;
      }
      if (external_fx_segments.size() >= 64) {
        std::cerr
            << "--external-fx-segment supports at most 64 segments."
            << std::endl;
        return -1;
      }
      ExternalFxSegment segment;
      if (!parse_finite_double_argument(
              "--external-fx-segment duration",
              argv[++i],
              segment.duration_sec) ||
          !parse_finite_double_argument(
              "--external-fx-segment left_fx",
              argv[++i],
              segment.left_fx_newton) ||
          !parse_finite_double_argument(
              "--external-fx-segment right_fx",
              argv[++i],
              segment.right_fx_newton)) {
        return -1;
      }
      external_fx_segments.push_back(segment);
      enable_external_left_force_test = true;
      enable_external_right_force_test = true;
    } else if (a == "--collaborative-transport-force-profile") {
      enable_collaborative_transport_force_profile = true;
      enable_external_left_force_test = true;
      enable_external_right_force_test = true;
    } else if (a == "--collaborative-force-mean" &&
               i + 1 < argc) {
      collaborative_transport_force_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--collaborative-force-mean",
              argv[++i],
              collaborative_transport_force_parameters
                  .mean_force_newton)) {
        return -1;
      }
    } else if (a == "--collaborative-force-variation" &&
               i + 1 < argc) {
      collaborative_transport_force_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--collaborative-force-variation",
              argv[++i],
              collaborative_transport_force_parameters
                  .variation_amplitude_newton)) {
        return -1;
      }
    } else if (a == "--external-left-fz" && i + 1 < argc) {
      enable_external_left_force_test = true;
      if (!parse_finite_double_argument(
              "--external-left-fz", argv[++i],
              external_left_fz_newton)) {
        return -1;
      }
    } else if (a == "--external-left-fx" && i + 1 < argc) {
      enable_external_left_force_test = true;
      external_left_fx_set = true;
      if (!parse_finite_double_argument(
              "--external-left-fx", argv[++i],
              external_left_fx_newton)) {
        return -1;
      }
    } else if (a == "--external-left-fy" && i + 1 < argc) {
      enable_external_left_force_test = true;
      if (!parse_finite_double_argument(
              "--external-left-fy", argv[++i],
              external_left_fy_newton)) {
        return -1;
      }
    } else if (a == "--external-left-tx" && i + 1 < argc) {
      enable_external_left_torque_test = true;
      if (!parse_finite_double_argument(
              "--external-left-tx", argv[++i],
              external_left_tx_newton_meter)) {
        return -1;
      }
    } else if (a == "--external-left-ty" && i + 1 < argc) {
      enable_external_left_torque_test = true;
      if (!parse_finite_double_argument(
              "--external-left-ty", argv[++i],
              external_left_ty_newton_meter)) {
        return -1;
      }
    } else if (a == "--external-left-tz" && i + 1 < argc) {
      enable_external_left_torque_test = true;
      if (!parse_finite_double_argument(
              "--external-left-tz", argv[++i],
              external_left_tz_newton_meter)) {
        return -1;
      }
    } else if (a == "--external-right-fz" && i + 1 < argc) {
      enable_external_right_force_test = true;
      if (!parse_finite_double_argument(
              "--external-right-fz", argv[++i],
              external_right_fz_newton)) {
        return -1;
      }
    } else if (a == "--external-right-fx" && i + 1 < argc) {
      enable_external_right_force_test = true;
      external_right_fx_set = true;
      if (!parse_finite_double_argument(
              "--external-right-fx", argv[++i],
              external_right_fx_newton)) {
        return -1;
      }
    } else if (a == "--external-right-fy" && i + 1 < argc) {
      enable_external_right_force_test = true;
      if (!parse_finite_double_argument(
              "--external-right-fy", argv[++i],
              external_right_fy_newton)) {
        return -1;
      }
    } else if (a == "--external-right-tx" && i + 1 < argc) {
      enable_external_right_torque_test = true;
      if (!parse_finite_double_argument(
              "--external-right-tx", argv[++i],
              external_right_tx_newton_meter)) {
        return -1;
      }
    } else if (a == "--external-right-ty" && i + 1 < argc) {
      enable_external_right_torque_test = true;
      if (!parse_finite_double_argument(
              "--external-right-ty", argv[++i],
              external_right_ty_newton_meter)) {
        return -1;
      }
    } else if (a == "--external-right-tz" && i + 1 < argc) {
      enable_external_right_torque_test = true;
      if (!parse_finite_double_argument(
              "--external-right-tz", argv[++i],
              external_right_tz_newton_meter)) {
        return -1;
      }
    } else if (a == "--external-force-start" && i + 1 < argc) {
      if (!parse_finite_double_argument(
              "--external-force-start", argv[++i],
              external_force_start_sec)) {
        return -1;
      }
    } else if (a == "--external-force-duration" && i + 1 < argc) {
      external_force_duration_user_set = true;
      if (!parse_finite_double_argument(
              "--external-force-duration", argv[++i],
              external_force_duration_sec)) {
        return -1;
      }
    } else if (a == "--external-force-ramp" && i + 1 < argc) {
      if (!parse_finite_double_argument(
              "--external-force-ramp", argv[++i],
              external_force_ramp_sec)) {
        return -1;
      }
    } else if (a == "--torso-spring-kp" && i + 1 < argc) {
      torso_spring_kp = std::atof(argv[++i]);
      torso_spring_roll_kp = torso_spring_kp;
      torso_spring_pitch_kp = torso_spring_kp;
      torso_spring_yaw_kp = torso_spring_kp;
    } else if (a == "--torso-spring-kd" && i + 1 < argc) {
      torso_spring_kd = std::atof(argv[++i]);
      torso_spring_roll_kd = torso_spring_kd;
      torso_spring_pitch_kd = torso_spring_kd;
      torso_spring_yaw_kd = torso_spring_kd;
    } else if (a == "--torso-spring-roll-kp" && i + 1 < argc) {
      torso_spring_roll_kp = std::atof(argv[++i]);
    } else if (a == "--torso-spring-roll-kd" && i + 1 < argc) {
      torso_spring_roll_kd = std::atof(argv[++i]);
    } else if (a == "--torso-spring-pitch-kp" && i + 1 < argc) {
      torso_spring_pitch_kp = std::atof(argv[++i]);
    } else if (a == "--torso-spring-pitch-kd" && i + 1 < argc) {
      torso_spring_pitch_kd = std::atof(argv[++i]);
    } else if (a == "--torso-spring-yaw-kp" && i + 1 < argc) {
      torso_spring_yaw_kp = std::atof(argv[++i]);
    } else if (a == "--torso-spring-yaw-kd" && i + 1 < argc) {
      torso_spring_yaw_kd = std::atof(argv[++i]);
    } else if (a == "--torso-spring-weight" && i + 1 < argc) {
      torso_spring_weight = std::atof(argv[++i]);
    } else if ((a == "--waist-yaw-compliance-kp" || a == "--waist-yaw-compliance-gain" || a == "--waist-yaw-spring-gain") && i + 1 < argc) {
      waist_yaw_compliance_kp = std::atof(argv[++i]);
      waist_yaw_compliance_kp_user_set = true;
    } else if (a == "--waist-yaw-compliance-kd" && i + 1 < argc) {
      waist_yaw_compliance_kd = std::atof(argv[++i]);
      waist_yaw_compliance_kd_user_set = true;
    } else if ((a == "--waist-roll-compliance-kp" || a == "--waist-roll-compliance-gain" || a == "--waist-roll-spring-gain") && i + 1 < argc) {
      waist_roll_compliance_kp = std::atof(argv[++i]);
      waist_roll_compliance_kp_user_set = true;
    } else if (a == "--waist-roll-compliance-kd" && i + 1 < argc) {
      waist_roll_compliance_kd = std::atof(argv[++i]);
      waist_roll_compliance_kd_user_set = true;
    } else if ((a == "--waist-pitch-compliance-kp" || a == "--waist-pitch-compliance-gain" || a == "--waist-pitch-spring-gain") && i + 1 < argc) {
      waist_pitch_compliance_kp = std::atof(argv[++i]);
      waist_pitch_compliance_kp_user_set = true;
    } else if (a == "--waist-pitch-compliance-kd" && i + 1 < argc) {
      waist_pitch_compliance_kd = std::atof(argv[++i]);
      waist_pitch_compliance_kd_user_set = true;
    } else if (a == "--waist-yaw-test-amp" && i + 1 < argc) {
      enable_waist_yaw_sine_test = true;
      waist_yaw_test_amp_nm = std::atof(argv[++i]);
    } else if (a == "--waist-yaw-test-freq" && i + 1 < argc) {
      enable_waist_yaw_sine_test = true;
      waist_yaw_test_freq_hz = std::atof(argv[++i]);
    } else if (a == "--waist-yaw-test-start" && i + 1 < argc) {
      enable_waist_yaw_sine_test = true;
      waist_yaw_test_start_sec = std::atof(argv[++i]);
    } else if (a == "--waist-yaw-test-duration" && i + 1 < argc) {
      enable_waist_yaw_sine_test = true;
      waist_yaw_test_duration_sec = std::atof(argv[++i]);
    } else if (a == "--waist-yaw-test-max-tau" && i + 1 < argc) {
      enable_waist_yaw_sine_test = true;
      waist_yaw_test_max_tau_nm = std::atof(argv[++i]);
    } else if (a == "--use-mujoco-step") {
      use_mujoco_step = true;
    } else if (a == "--robot-opacity" && i + 1 < argc) {
      if (!parse_finite_double_argument(
              "--robot-opacity", argv[++i], robot_opacity)) {
        return -1;
      }
      if (robot_opacity < 0.0 || robot_opacity > 1.0) {
        std::cerr << "--robot-opacity must be in [0, 1] "
                  << "(0 = hidden, 1 = original material opacity)."
                  << std::endl;
        return -1;
      }
    } else if (a == "--disable-feedback-loops") {
      disable_feedback_loops = true;
      feedback_loop_option_user_set = true;
    } else if (a == "--enable-feedback-loops") {
      disable_feedback_loops = false;
      feedback_loop_option_user_set = true;
    } else if (a == "--auto-save-logs") {
      auto_save_logs = true;
    } else if (a == "--stop-time" && i + 1 < argc) {
      const char* stop_text = argv[++i];
      char* stop_end = nullptr;
      errno = 0;
      const double parsed_stop = std::strtod(stop_text, &stop_end);
      if (stop_text == stop_end || stop_end == nullptr || *stop_end != '\0' ||
          errno == ERANGE || !std::isfinite(parsed_stop)) {
        std::cerr << "Invalid finite numeric value for --stop-time: "
                  << stop_text << std::endl;
        return -1;
      }
      stop_time_sec = parsed_stop;
    } else if (a == "--torso-compliance-numeric-test") {
      enable_torso_compliance_numeric_test = true;
    } else if (a == "--torso-compliance-zero-input-test") {
      enable_torso_compliance_numeric_test = true;
      enable_torso_compliance_zero_input_test = true;
    } else if (a == "--torso-compliance-wbc-test") {
      enable_torso_compliance_numeric_test = true;
      enable_torso_compliance_wbc_test = true;
    } else if (a == "--wbc-use-interaction-wrench") {
      wbc_use_interaction_wrench = true;
    } else if (a == "--no-wbc-interaction-wrench") {
      wbc_use_interaction_wrench = false;
    } else if ((a == "--crg-rho" || a == "--crg-rou" || a == "--rho") &&
               i + 1 < argc) {
      const char* rho_text = argv[++i];
      char* rho_end = nullptr;
      errno = 0;
      const double parsed_rho = std::strtod(rho_text, &rho_end);
      if (rho_text == rho_end || rho_end == nullptr || *rho_end != '\0' ||
          errno == ERANGE || !std::isfinite(parsed_rho)) {
        std::cerr << "Invalid finite numeric value for " << a << ": "
                  << rho_text << std::endl;
        return -1;
      }
      crg_rho = parsed_rho;
    } else if ((a == "--crg-admittance-scale" ||
                a == "--crg-arm-admittance-scale") &&
               i + 1 < argc) {
      const char* scale_text = argv[++i];
      char* scale_end = nullptr;
      errno = 0;
      const double parsed_scale = std::strtod(scale_text, &scale_end);
      if (scale_text == scale_end || scale_end == nullptr ||
          *scale_end != '\0' || errno == ERANGE ||
          !std::isfinite(parsed_scale)) {
        std::cerr << "Invalid finite numeric value for " << a << ": "
                  << scale_text << std::endl;
        return -1;
      }
      crg_admittance_scale = parsed_scale;
    } else if ((a == "--crg-admittance-translation-limit" ||
                a == "--crg-arm-translation-limit") &&
               i + 1 < argc) {
      const char* limit_text = argv[++i];
      char* limit_end = nullptr;
      errno = 0;
      const double parsed_limit = std::strtod(limit_text, &limit_end);
      if (limit_text == limit_end || limit_end == nullptr ||
          *limit_end != '\0' || errno == ERANGE ||
          !std::isfinite(parsed_limit)) {
        std::cerr << "Invalid finite numeric value for " << a << ": "
                  << limit_text << std::endl;
        return -1;
      }
      crg_admittance_translation_limit_m = parsed_limit;
    } else if (a == "--gait-test-vx" && i + 1 < argc) {
      const char* velocity_text = argv[++i];
      char* velocity_end = nullptr;
      errno = 0;
      const double parsed_velocity =
          std::strtod(velocity_text, &velocity_end);
      if (velocity_text == velocity_end || velocity_end == nullptr ||
          *velocity_end != '\0' || errno == ERANGE ||
          !std::isfinite(parsed_velocity)) {
        std::cerr << "Invalid finite numeric value for --gait-test-vx: "
                  << velocity_text << std::endl;
        return -1;
      }
      if (enable_prescribed_gait_velocity_test) {
        std::cerr << "--gait-test-vx may only be specified once."
                  << std::endl;
        return -1;
      }
      enable_prescribed_gait_velocity_test = true;
      prescribed_gait_vx_mps = parsed_velocity;
    } else if (a == "--gait-from-crg") {
      enable_crg_guided_gait_test = true;
    } else if (a == "--gait-thresholded-yaw") {
      enable_thresholded_yaw_gait_test = true;
    } else if (a == "--gait-yaw-moment-enter" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-moment-enter",
              argv[++i],
              gait_yaw_moment_enter_nm)) {
        return -1;
      }
    } else if (a == "--gait-yaw-moment-exit" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-moment-exit",
              argv[++i],
              gait_yaw_moment_exit_nm)) {
        return -1;
      }
    } else if (a == "--gait-yaw-error-deadband" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-error-deadband",
              argv[++i],
              gait_yaw_error_deadband_rad)) {
        return -1;
      }
    } else if (a == "--gait-yaw-kp" && i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-kp",
              argv[++i],
              gait_yaw_kp_per_sec)) {
        return -1;
      }
    } else if (a == "--gait-yaw-rate-limit" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-rate-limit",
              argv[++i],
              gait_yaw_rate_limit_radps)) {
        return -1;
      }
    } else if (a == "--gait-yaw-step-limit" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-step-limit",
              argv[++i],
              gait_yaw_step_limit_rad)) {
        return -1;
      }
    } else if (a == "--gait-yaw-step-slew" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-step-slew",
              argv[++i],
              gait_yaw_step_slew_rad)) {
        return -1;
      }
    } else if (a == "--gait-yaw-total-limit" &&
               i + 1 < argc) {
      thresholded_yaw_parameter_user_set = true;
      if (!parse_finite_double_argument(
              "--gait-yaw-total-limit",
              argv[++i],
              gait_yaw_total_limit_rad)) {
        return -1;
      }
    } else if (
        a == "--gait-test-both-hands-dx" &&
        i + 1 < argc) {
      const char* displacement_text = argv[++i];
      char* displacement_end = nullptr;
      errno = 0;
      const double parsed_displacement =
          std::strtod(displacement_text, &displacement_end);
      if (displacement_text == displacement_end ||
          displacement_end == nullptr ||
          *displacement_end != '\0' || errno == ERANGE ||
          !std::isfinite(parsed_displacement)) {
        std::cerr
            << "Invalid finite numeric value for "
            << "--gait-test-both-hands-dx: "
            << displacement_text << std::endl;
        return -1;
      }
      if (gait_both_hands_dx_set) {
        std::cerr
            << "--gait-test-both-hands-dx may only be specified once."
            << std::endl;
        return -1;
      }
      gait_both_hands_dx_set = true;
      gait_both_hands_dx_m = parsed_displacement;
    } else if (
        a == "--gait-test-left-hand-dx" &&
        i + 1 < argc) {
      const char* displacement_text = argv[++i];
      char* displacement_end = nullptr;
      errno = 0;
      const double parsed_displacement =
          std::strtod(displacement_text, &displacement_end);
      if (displacement_text == displacement_end ||
          displacement_end == nullptr ||
          *displacement_end != '\0' || errno == ERANGE ||
          !std::isfinite(parsed_displacement)) {
        std::cerr
            << "Invalid finite numeric value for "
            << "--gait-test-left-hand-dx: "
            << displacement_text << std::endl;
        return -1;
      }
      if (gait_left_hand_dx_set) {
        std::cerr
            << "--gait-test-left-hand-dx may only be specified once."
            << std::endl;
        return -1;
      }
      gait_left_hand_dx_set = true;
      gait_left_hand_dx_m = parsed_displacement;
    } else if (
        a == "--gait-test-right-hand-dx" &&
        i + 1 < argc) {
      const char* displacement_text = argv[++i];
      char* displacement_end = nullptr;
      errno = 0;
      const double parsed_displacement =
          std::strtod(displacement_text, &displacement_end);
      if (displacement_text == displacement_end ||
          displacement_end == nullptr ||
          *displacement_end != '\0' || errno == ERANGE ||
          !std::isfinite(parsed_displacement)) {
        std::cerr
            << "Invalid finite numeric value for "
            << "--gait-test-right-hand-dx: "
            << displacement_text << std::endl;
        return -1;
      }
      if (gait_right_hand_dx_set) {
        std::cerr
            << "--gait-test-right-hand-dx may only be specified once."
            << std::endl;
        return -1;
      }
      gait_right_hand_dx_set = true;
      gait_right_hand_dx_m = parsed_displacement;
    } else if (a == "--joint-pd-hold-test") {
      enable_joint_pd_hold_test = true;
      disable_feedback_loops = true;
      feedback_loop_option_user_set = true;
    } else if (a == "--mujoco-torque-limit-scale" && i + 1 < argc) {
      mujoco_torque_limit_scale = std::atof(argv[++i]);
    } else if (a == "--auto-initial-base-height") {
      auto_initial_base_height = true;
    } else if (a == "--initial-foot-clearance" && i + 1 < argc) {
      initial_foot_clearance = std::atof(argv[++i]);
    } else if (a == "--help" || a == "-h") {
      std::cout << "Usage:\n"
            << "  --sim\n"
            << "  --robot <network_interface>\n"
        << "  --sdk-interface <network_interface>\n"
            << "Optional external-force test params:\n"
            << "  --external-left-fz <newton>\n"
            << "  --external-left-fx <newton>\n"
            << "  --external-left-fy <newton>\n"
            << "  --external-left-tx <newton_meter>\n"
            << "  --external-left-ty <newton_meter>\n"
            << "  --external-left-tz <newton_meter>\n"
            << "  --external-right-fz <newton>\n"
            << "  --external-right-fx <newton>\n"
            << "  --external-right-fy <newton>\n"
            << "  --external-right-tx <newton_meter>\n"
            << "  --external-right-ty <newton_meter>\n"
            << "  --external-right-tz <newton_meter>\n"
            << "  --external-force-start <sec>\n"
            << "  --external-force-duration <sec>\n"
            << "  --external-force-ramp <sec>\n"
            << "  --external-fx-segment <duration_sec> <left_fx_N> <right_fx_N>\n"
            << "    Repeat for a piecewise-constant fx profile. Internal boundaries are steps;\n"
            << "    the outer ramp applies only to the first load and final unload.\n"
            << "    Without gait tests, each hand's world-x force may be in [-8, 8] N;\n"
            << "    gait tests retain the forward-only range [0, 8] N.\n"
            << "  --collaborative-transport-force-profile\n"
            << "    Applies the same continuously varying forward force to both hands.\n"
            << "    Default phases are 5 N cruise -> smooth 5.5 N lead -> smooth 4.5 N\n"
            << "    correction -> 5 N recovery; all internal transitions are C2-continuous.\n"
            << "  --collaborative-force-mean <N>\n"
            << "  --collaborative-force-variation <N>\n"
            << "Torso/waist tracking options:\n"
            << "  --torso-spring-kp <value> (sets roll/pitch/yaw kp)\n"
            << "  --torso-spring-kd <value> (sets roll/pitch/yaw kd)\n"
            << "  --torso-spring-roll-kp <value>\n"
            << "  --torso-spring-roll-kd <value>\n"
            << "  --torso-spring-pitch-kp <value>\n"
            << "  --torso-spring-pitch-kd <value>\n"
            << "  --torso-spring-yaw-kp <value>\n"
            << "  --torso-spring-yaw-kd <value>\n"
            << "  --torso-spring-weight <value>\n"
            << "  --waist-yaw-compliance-kp <value> (deprecated alias for --torso-spring-yaw-kp in torso WBC test)\n"
            << "  --waist-yaw-compliance-kd <value> (deprecated alias for --torso-spring-yaw-kd in torso WBC test)\n"
            << "  --waist-roll-compliance-kp <value> (deprecated alias for --torso-spring-roll-kp in torso WBC test)\n"
            << "  --waist-roll-compliance-kd <value> (deprecated alias for --torso-spring-roll-kd in torso WBC test)\n"
            << "  --waist-pitch-compliance-kp <value> (deprecated alias for --torso-spring-pitch-kp in torso WBC test)\n"
            << "  --waist-pitch-compliance-kd <value> (deprecated alias for --torso-spring-pitch-kd in torso WBC test)\n"
            << "    Legacy kp aliases: --waist-*-compliance-gain, --waist-*-spring-gain\n"
            << "  --waist-yaw-test-amp <N*m>\n"
            << "  --waist-yaw-test-freq <Hz>\n"
            << "  --waist-yaw-test-start <sec>\n"
            << "  --waist-yaw-test-duration <sec>\n"
            << "  --waist-yaw-test-max-tau <N*m>\n"
            << "Torso compliance tests:\n"
            << "  --torso-compliance-numeric-test\n"
            << "    Uses existing --external-left/right-* inputs and Eq. (11) lever-arm maps.\n"
            << "    CRG allocation selects hand translation; torque-only input does not create a CRG offset.\n"
            << "    The WBC test uses the applied MuJoCo wrench as an ideal simulated measurement;\n"
            << "    the log-only diagnostic uses the filtered EstimateForce output.\n"
            << "  --torso-compliance-zero-input-test\n"
            << "    Uses zero torso generator input with current Eq. (11) lever-arm maps.\n"
            << "  --torso-compliance-wbc-test\n"
            << "    Applies CRG torso and residual-arm outputs to the WBC.\n"
            << "  --no-wbc-interaction-wrench\n"
            << "    Diagnostic only: disables the Eq. (3) known-wrench feedforward in the WBC test.\n"
            << "  --crg-rho <0..1> (default 1; --crg-rou and --rho are aliases)\n"
            << "    0 = hand-only allocation, 1 = torso-dominant allocation.\n"
            << "  --crg-admittance-scale <0.1..2> (default 1; alias --crg-arm-admittance-scale)\n"
            << "    Scales both arms' unconstrained xyz response by dividing Ma/Da/Ka by this value.\n"
            << "  --crg-admittance-translation-limit <0.005..0.05 m> (default 0.03 m;\n"
            << "      alias --crg-arm-translation-limit)\n"
            << "    Independently clips each arm's pre-allocation delta_xc x/y/z component;\n"
            << "    this is a per-axis box limit, not a 3D translation-norm limit.\n"
            << "    The legacy log-only numeric diagnostic disables this limit.\n"
            << "Experimental gait phases 1-3 (MuJoCo only):\n"
            << "  --gait-test-vx <m/s>\n"
            << "    Enables one finite forward plan; phase-1 range is (0.0001, 0.01] m/s.\n"
            << "    It executes one translation step, one closing step, and then stops.\n"
            << "    The current Standing phase is preserved, so the plan starts after its safety delay.\n"
            << "  --gait-from-crg\n"
            << "    Streams both filtered pre-allocation CRG hand displacements into the gait module.\n"
            << "    In MuJoCo this uses the known applied wrist wrench as the CRG input.\n"
            << "    Requires --torso-compliance-wbc-test with its existing known-wrench feedforward,\n"
            << "    plus either explicit --external-left/right-fx or repeated\n"
            << "    --external-fx-segment entries, or --collaborative-transport-force-profile;\n"
            << "    every generated hand value must remain in [0, 8] N.\n"
            << "    Phase 3 rejects lateral/vertical force and direct wrist torque inputs.\n"
            << "    --auto-save-logs writes the streamed values to /tmp/crg_gait_input.txt.\n"
            << "  --gait-thresholded-yaw\n"
            << "    Opt-in small-angle turning during --gait-from-crg. The gate uses the\n"
            << "    measured two-hand yaw moment before rho allocation; no in-place turn.\n"
            << "  --gait-yaw-moment-enter <N*m> (default 0.40)\n"
            << "  --gait-yaw-moment-exit <N*m> (default 0.30, must be below enter)\n"
            << "  --gait-yaw-error-deadband <rad> (default 0.002)\n"
            << "  --gait-yaw-kp <1/s> (default 0.35)\n"
            << "  --gait-yaw-rate-limit <rad/s> (default 0.004)\n"
            << "  --gait-yaw-step-limit <rad> (default 0.008, hard maximum)\n"
            << "  --gait-yaw-step-slew <rad/landing> (default 0.003)\n"
            << "  --gait-yaw-total-limit <rad> (default 0.035, hard maximum)\n"
            << "  --gait-test-both-hands-dx <m>\n"
            << "    Applies the same prescribed world/LWA x displacement to both hands.\n"
            << "  --gait-test-left-hand-dx <m> --gait-test-right-hand-dx <m>\n"
            << "    Applies independent prescribed hand displacements; both options are required together.\n"
            << "    Hand displacement components are limited to [-0.03, 0.03] m.\n"
            << "    Mapping: 0.003 m deadband, Kp=0.5 1/s, vx saturation=0.01 m/s.\n"
            << "    A valid forward hand command must remain active for 0.25 s before submission.\n"
            << "    Differential motion and yaw intent are diagnostic only in phase 2.\n"
            << "Other:\n"
            << "  --robot-opacity <0..1> (default 0.15)\n"
            << "    Robot display opacity: 0 hides the body, 1 keeps original material opacity.\n"
            << "    Floor, force arrows and application-point markers are unaffected.\n"
            << "  --joint-pd-hold-test\n"
            << "    Bypasses WBC and holds the initial joint pose with bounded joint PD torques.\n"
            << "  --mujoco-torque-limit-scale <scale>\n"
            << "    Optional MuJoCo torque clamp before writing ctrl. Use 1 for nominal joint limits.\n"
            << "  --auto-initial-base-height\n"
            << "    Shifts the initial floating-base z so the lowest foot contact surface is near the floor.\n"
            << "  --initial-foot-clearance <m>\n"
            << "    Target lowest foot-surface clearance used with --auto-initial-base-height.\n"
            << "  --disable-feedback-loops\n"
            << "  --enable-feedback-loops\n"
            << "  --auto-save-logs\n"
            << "  --stop-time <sec>\n"
            << "  --use-mujoco-step (headless, no real-time sleep)\n";
      return 0;
    } else {
      std::cerr << "Unknown or incomplete option: " << a << std::endl;
      return -1;
    }
  }

  if ((enable_external_left_force_test || enable_external_right_force_test ||
       enable_external_left_torque_test || enable_external_right_torque_test) &&
      (!useSim || useRobot)) {
    std::cerr << "External-force test is MuJoCo-only; use --sim without --robot." << std::endl;
    return -1;
  }

  const bool gait_separate_hand_dx_requested =
      gait_left_hand_dx_set || gait_right_hand_dx_set;
  if (gait_both_hands_dx_set &&
      gait_separate_hand_dx_requested) {
    std::cerr
        << "--gait-test-both-hands-dx cannot be combined with "
        << "the separate left/right hand displacement options."
        << std::endl;
    return -1;
  }
  if (gait_separate_hand_dx_requested &&
      !(gait_left_hand_dx_set && gait_right_hand_dx_set)) {
    std::cerr
        << "--gait-test-left-hand-dx and "
        << "--gait-test-right-hand-dx must be specified together."
        << std::endl;
    return -1;
  }
  if (gait_both_hands_dx_set) {
    gait_left_hand_dx_m = gait_both_hands_dx_m;
    gait_right_hand_dx_m = gait_both_hands_dx_m;
  }

  const bool enable_hand_displacement_gait_test =
      gait_both_hands_dx_set ||
      (gait_left_hand_dx_set && gait_right_hand_dx_set);
  const int gait_input_source_count =
      (enable_prescribed_gait_velocity_test ? 1 : 0) +
      (enable_hand_displacement_gait_test ? 1 : 0) +
      (enable_crg_guided_gait_test ? 1 : 0);
  const bool enable_any_gait_test =
      enable_prescribed_gait_velocity_test ||
      enable_hand_displacement_gait_test ||
      enable_crg_guided_gait_test;
  if (enable_thresholded_yaw_gait_test &&
      !enable_crg_guided_gait_test) {
    std::cerr
        << "--gait-thresholded-yaw requires --gait-from-crg."
        << std::endl;
    return -1;
  }
  if (thresholded_yaw_parameter_user_set &&
      !enable_thresholded_yaw_gait_test) {
    std::cerr
        << "The --gait-yaw-* parameters require "
        << "--gait-thresholded-yaw." << std::endl;
    return -1;
  }
  if (enable_thresholded_yaw_gait_test &&
      (!std::isfinite(gait_yaw_moment_enter_nm) ||
       !std::isfinite(gait_yaw_moment_exit_nm) ||
       gait_yaw_moment_exit_nm < 0.0 ||
       gait_yaw_moment_enter_nm <=
           gait_yaw_moment_exit_nm ||
       !std::isfinite(gait_yaw_error_deadband_rad) ||
       gait_yaw_error_deadband_rad < 0.0 ||
       !std::isfinite(gait_yaw_kp_per_sec) ||
       gait_yaw_kp_per_sec <= 0.0 ||
       !std::isfinite(gait_yaw_rate_limit_radps) ||
       gait_yaw_rate_limit_radps <= 0.0 ||
       !std::isfinite(gait_yaw_step_limit_rad) ||
       gait_yaw_step_limit_rad <= 0.0 ||
       gait_yaw_step_limit_rad > 0.008 ||
       !std::isfinite(gait_yaw_step_slew_rad) ||
       gait_yaw_step_slew_rad <= 0.0 ||
       gait_yaw_step_slew_rad >
           gait_yaw_step_limit_rad ||
       !std::isfinite(gait_yaw_total_limit_rad) ||
       gait_yaw_total_limit_rad <
           gait_yaw_step_limit_rad ||
       gait_yaw_total_limit_rad > 0.035)) {
    std::cerr
        << "Thresholded yaw gait requires enter > exit >= 0, "
        << "positive finite gain/rate, step <= 0.008 rad, "
        << "0 < slew <= step, and step <= total <= 0.035 rad."
        << std::endl;
    return -1;
  }
  constexpr double crg_gait_max_forward_force_n = 8.0;
  constexpr double crg_gait_zero_wrench_tolerance = 1.0e-12;
  constexpr double crg_gait_activation_dwell_sec = 0.25;
  constexpr double gait_profile_tick_sec = 0.002;
  const bool use_segmented_fx_profile =
      !external_fx_segments.empty();
  const bool use_collaborative_transport_force_profile =
      enable_collaborative_transport_force_profile;
  const bool legacy_fx_requested =
      external_left_fx_set || external_right_fx_set;
  if (collaborative_transport_force_parameter_user_set &&
      !use_collaborative_transport_force_profile) {
    std::cerr
        << "The --collaborative-force-* parameters require "
        << "--collaborative-transport-force-profile."
        << std::endl;
    return -1;
  }
  if (use_collaborative_transport_force_profile &&
      (use_segmented_fx_profile || legacy_fx_requested)) {
    std::cerr
        << "--collaborative-transport-force-profile is mutually exclusive "
        << "with --external-fx-segment and --external-left/right-fx."
        << std::endl;
    return -1;
  }
  if (use_segmented_fx_profile &&
      (legacy_fx_requested || external_force_duration_user_set)) {
    std::cerr
        << "--external-fx-segment is mutually exclusive with "
        << "--external-left/right-fx and --external-force-duration."
        << std::endl;
    return -1;
  }

  labrob::CollaborativeTransportForceProfile
      collaborative_transport_force_profile;
  try {
    collaborative_transport_force_profile.setParameters(
        collaborative_transport_force_parameters);
  } catch (const std::invalid_argument& error) {
    std::cerr
        << "Invalid collaborative transport force profile: "
        << error.what() << std::endl;
    return -1;
  }
  if (use_collaborative_transport_force_profile &&
      (collaborative_transport_force_profile
               .unconstrainedMinimumForceNewtons() <
           -crg_gait_zero_wrench_tolerance ||
       collaborative_transport_force_profile
               .unconstrainedMaximumForceNewtons() >
           crg_gait_max_forward_force_n +
               crg_gait_zero_wrench_tolerance)) {
    std::cerr
        << "The collaborative transport profile's conservative force "
        << "range must remain inside [0, "
        << crg_gait_max_forward_force_n << "] N; configured range is ["
        << collaborative_transport_force_profile
               .unconstrainedMinimumForceNewtons()
        << ", "
        << collaborative_transport_force_profile
               .unconstrainedMaximumForceNewtons()
        << "] N." << std::endl;
    return -1;
  }

  double external_fx_profile_last_change_offset_sec = 0.0;
  double external_fx_profile_max_force_n = std::max(
      external_left_fx_newton,
      external_right_fx_newton);
  double external_fx_profile_min_force_n = std::min(
      {0.0, external_left_fx_newton, external_right_fx_newton});
  bool external_fx_profile_has_positive_force =
      external_fx_profile_max_force_n >
      crg_gait_zero_wrench_tolerance;
  bool external_fx_profile_has_dwell_sized_segment = false;
  if (use_segmented_fx_profile) {
    // Signed disturbances are supported for standing experiments. Keep all
    // experimental gait modes within their existing forward-force envelope.
    const double min_segment_force_n =
        enable_any_gait_test ? 0.0 : -crg_gait_max_forward_force_n;
    double cumulative_duration_sec = 0.0;
    for (std::size_t index = 0;
         index < external_fx_segments.size();
         ++index) {
      const auto& segment = external_fx_segments[index];
      if (segment.duration_sec <= 0.0 ||
          segment.left_fx_newton < min_segment_force_n ||
          segment.right_fx_newton < min_segment_force_n ||
          segment.left_fx_newton >
              crg_gait_max_forward_force_n ||
          segment.right_fx_newton >
              crg_gait_max_forward_force_n) {
        std::cerr
            << "Every --external-fx-segment requires duration > 0 and "
            << "left/right fx in [" << min_segment_force_n << ", "
            << crg_gait_max_forward_force_n << "] N."
            << std::endl;
        return -1;
      }
      if (index + 1 == external_fx_segments.size()) {
        external_fx_profile_last_change_offset_sec =
            cumulative_duration_sec;
      }
      cumulative_duration_sec += segment.duration_sec;
      if (!std::isfinite(cumulative_duration_sec)) {
        std::cerr
            << "The cumulative --external-fx-segment duration overflowed."
            << std::endl;
        return -1;
      }
      external_fx_profile_max_force_n = std::max(
          external_fx_profile_max_force_n,
          std::max(
              segment.left_fx_newton,
              segment.right_fx_newton));
      external_fx_profile_min_force_n = std::min(
          {external_fx_profile_min_force_n,
           segment.left_fx_newton, segment.right_fx_newton});
      external_fx_profile_has_positive_force =
          external_fx_profile_has_positive_force ||
          segment.left_fx_newton >
              crg_gait_zero_wrench_tolerance ||
          segment.right_fx_newton >
              crg_gait_zero_wrench_tolerance;
      external_fx_profile_has_dwell_sized_segment =
          external_fx_profile_has_dwell_sized_segment ||
          (segment.duration_sec >= crg_gait_activation_dwell_sec &&
           (segment.left_fx_newton >
                crg_gait_zero_wrench_tolerance ||
            segment.right_fx_newton >
                crg_gait_zero_wrench_tolerance));
    }
    external_force_duration_sec = cumulative_duration_sec;
  } else if (use_collaborative_transport_force_profile) {
    external_fx_profile_last_change_offset_sec =
        external_force_duration_sec;
    external_fx_profile_max_force_n =
        collaborative_transport_force_profile
            .unconstrainedMaximumForceNewtons();
    external_fx_profile_has_positive_force =
        external_fx_profile_max_force_n >
        crg_gait_zero_wrench_tolerance;
    external_fx_profile_has_dwell_sized_segment =
        external_force_duration_sec >=
        crg_gait_activation_dwell_sec;
  } else {
    external_fx_profile_has_dwell_sized_segment =
        external_force_duration_sec >=
        crg_gait_activation_dwell_sec;
  }

  if (gait_input_source_count > 1) {
    std::cerr
        << "--gait-test-vx, prescribed hand displacement inputs, and "
        << "--gait-from-crg are mutually exclusive gait sources."
        << std::endl;
    return -1;
  }

  if (enable_any_gait_test && useRobot) {
    std::cerr
        << "The experimental gait tests are MuJoCo-only; "
        << "do not run it on the real robot." << std::endl;
    return -1;
  }
  if (enable_prescribed_gait_velocity_test &&
      (prescribed_gait_vx_mps <= 1.0e-4 ||
       prescribed_gait_vx_mps > 0.01)) {
    std::cerr
        << "--gait-test-vx must satisfy 0.0001 < vx <= 0.01 m/s "
        << "during phase 1."
        << std::endl;
    return -1;
  }
  if (enable_hand_displacement_gait_test &&
      (std::abs(gait_left_hand_dx_m) > 0.03 ||
       std::abs(gait_right_hand_dx_m) > 0.03)) {
    std::cerr
        << "Prescribed hand displacements must be within "
        << "[-0.03, 0.03] m." << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      !((external_left_fx_set && external_right_fx_set) ||
        use_segmented_fx_profile ||
        use_collaborative_transport_force_profile)) {
    std::cerr
        << "--gait-from-crg currently requires explicit "
        << "--external-left/right-fx inputs, at least one "
        << "--external-fx-segment, or "
        << "--collaborative-transport-force-profile."
        << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      (!external_fx_profile_has_positive_force ||
       (!use_segmented_fx_profile &&
        !use_collaborative_transport_force_profile &&
        (external_left_fx_newton < 0.0 ||
         external_right_fx_newton < 0.0 ||
         external_left_fx_newton >
             crg_gait_max_forward_force_n ||
         external_right_fx_newton >
             crg_gait_max_forward_force_n)))) {
    std::cerr
        << "--gait-from-crg phase 3 requires at least one positive forward "
        << "wrist force, with each generated fx in [0, "
        << crg_gait_max_forward_force_n << "] N." << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      (std::abs(external_left_fy_newton) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_left_fz_newton) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_right_fy_newton) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_right_fz_newton) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_left_tx_newton_meter) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_left_ty_newton_meter) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_left_tz_newton_meter) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_right_tx_newton_meter) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_right_ty_newton_meter) >
           crg_gait_zero_wrench_tolerance ||
       std::abs(external_right_tz_newton_meter) >
           crg_gait_zero_wrench_tolerance)) {
    std::cerr
        << "--gait-from-crg phase 3 is forward-force-only; lateral/vertical "
        << "forces and direct wrist torques must be zero." << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      enable_torso_compliance_zero_input_test) {
    std::cerr
        << "--gait-from-crg cannot be combined with the CRG zero-input test."
        << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      !enable_torso_compliance_wbc_test) {
    std::cerr
        << "--gait-from-crg requires --torso-compliance-wbc-test in phase 3. "
        << "The uncompensated constant-force baseline is not stable through "
        << "the complete single-support sequence." << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      !wbc_use_interaction_wrench) {
    std::cerr
        << "--gait-from-crg requires the existing WBC known-wrench "
        << "feedforward; do not combine it with "
        << "--no-wbc-interaction-wrench." << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test &&
      enable_torso_compliance_numeric_test &&
      !enable_torso_compliance_wbc_test) {
    std::cerr
        << "--gait-from-crg cannot use the log-only quasi-static torso "
        << "compliance mode; use the live admittance path instead."
        << std::endl;
    return -1;
  }
  if (enable_any_gait_test && enable_joint_pd_hold_test) {
    std::cerr
        << "Gait tests cannot be combined with --joint-pd-hold-test, "
        << "which bypasses the walking controller." << std::endl;
    return -1;
  }

  const double external_wrench_values[] = {
      external_left_fx_newton,
      external_left_fy_newton,
      external_left_fz_newton,
      external_left_tx_newton_meter,
      external_left_ty_newton_meter,
      external_left_tz_newton_meter,
      external_right_fx_newton,
      external_right_fy_newton,
      external_right_fz_newton,
      external_right_tx_newton_meter,
      external_right_ty_newton_meter,
      external_right_tz_newton_meter,
  };
  for (const double value : external_wrench_values) {
    if (!std::isfinite(value)) {
      std::cerr << "All external wrench components must be finite."
                << std::endl;
      return -1;
    }
  }
  if (!std::isfinite(external_force_start_sec) ||
      !std::isfinite(external_force_duration_sec) ||
      !std::isfinite(external_force_ramp_sec) ||
      external_force_start_sec < 0.0 ||
      external_force_duration_sec <= 0.0 ||
      external_force_ramp_sec < 0.0) {
    std::cerr
        << "External force timing requires finite start >= 0, duration > 0, "
        << "and ramp >= 0." << std::endl;
    return -1;
  }
  if (enable_crg_guided_gait_test) {
    const auto is_tick_aligned = [](double value_sec) {
      constexpr double tick_sec = 0.002;
      return std::abs(
          value_sec / tick_sec -
          std::round(value_sec / tick_sec)) <= 1.0e-9;
    };
    bool profile_is_tick_aligned =
        is_tick_aligned(external_force_start_sec) &&
        is_tick_aligned(external_force_duration_sec) &&
        is_tick_aligned(external_force_ramp_sec) &&
        (stop_time_sec <= 0.0 ||
         is_tick_aligned(stop_time_sec));
    for (const auto& segment : external_fx_segments) {
      profile_is_tick_aligned =
          profile_is_tick_aligned &&
          is_tick_aligned(segment.duration_sec);
    }
    if (use_collaborative_transport_force_profile) {
      profile_is_tick_aligned =
          profile_is_tick_aligned &&
          is_tick_aligned(
              collaborative_transport_force_parameters
                  .initial_hold_sec) &&
          is_tick_aligned(
              collaborative_transport_force_parameters
                  .rise_sec) &&
          is_tick_aligned(
              collaborative_transport_force_parameters
                  .high_hold_sec) &&
          is_tick_aligned(
              collaborative_transport_force_parameters
                  .high_to_low_sec) &&
          is_tick_aligned(
              collaborative_transport_force_parameters
                  .low_hold_sec) &&
          is_tick_aligned(
              collaborative_transport_force_parameters
                  .recovery_sec);
    }
    if (!profile_is_tick_aligned) {
      std::cerr
          << "--gait-from-crg force timing must align with the "
          << gait_profile_tick_sec << " s MuJoCo/control tick."
          << std::endl;
      return -1;
    }

    const auto tick_count_fits_int64 = [](double value_sec) {
      constexpr long double tick_sec = 0.002L;
      const long double ticks =
          static_cast<long double>(value_sec) / tick_sec;
      return ticks >= 0.0L &&
             ticks <= static_cast<long double>(
                          std::numeric_limits<int64_t>::max());
    };
    bool timing_fits_int64 =
        tick_count_fits_int64(external_force_start_sec) &&
        tick_count_fits_int64(external_force_duration_sec) &&
        tick_count_fits_int64(external_force_ramp_sec) &&
        (stop_time_sec <= 0.0 ||
         tick_count_fits_int64(stop_time_sec));
    for (const auto& segment : external_fx_segments) {
      timing_fits_int64 =
          timing_fits_int64 &&
          tick_count_fits_int64(segment.duration_sec);
    }
    if (use_collaborative_transport_force_profile) {
      timing_fits_int64 =
          timing_fits_int64 &&
          tick_count_fits_int64(
              collaborative_transport_force_profile
                  .minimumProfileDurationSec());
    }
    const long double start_ticks =
        static_cast<long double>(external_force_start_sec) /
        static_cast<long double>(gait_profile_tick_sec);
    const long double duration_ticks =
        static_cast<long double>(external_force_duration_sec) /
        static_cast<long double>(gait_profile_tick_sec);
    timing_fits_int64 =
        timing_fits_int64 &&
        start_ticks + duration_ticks <=
            static_cast<long double>(
                std::numeric_limits<int64_t>::max());
    if (!timing_fits_int64) {
      std::cerr
          << "--gait-from-crg timing exceeds the supported int64 tick range."
          << std::endl;
      return -1;
    }

    const auto snap_to_gait_tick = [](double value_sec) {
      constexpr double tick_sec = 0.002;
      return tick_sec * static_cast<double>(
          std::llround(value_sec / tick_sec));
    };
    const bool bounded_stop_requested = stop_time_sec > 0.0;
    external_force_start_sec =
        snap_to_gait_tick(external_force_start_sec);
    external_force_duration_sec =
        snap_to_gait_tick(external_force_duration_sec);
    external_force_ramp_sec =
        snap_to_gait_tick(external_force_ramp_sec);
    if (stop_time_sec > 0.0) {
      stop_time_sec = snap_to_gait_tick(stop_time_sec);
    }
    for (auto& segment : external_fx_segments) {
      segment.duration_sec =
          snap_to_gait_tick(segment.duration_sec);
    }
    const bool has_zero_canonical_segment =
        std::any_of(
            external_fx_segments.begin(),
            external_fx_segments.end(),
            [](const ExternalFxSegment& segment) {
              return segment.duration_sec <= 0.0;
            });
    if (external_force_duration_sec <= 0.0 ||
        has_zero_canonical_segment ||
        (bounded_stop_requested && stop_time_sec <= 0.0)) {
      std::cerr
          << "--gait-from-crg positive durations must contain at least "
          << "one complete 0.002 s control tick." << std::endl;
      return -1;
    }

    // Recompute derived profile values from the canonical tick-aligned
    // durations. Runtime selection and metadata therefore share one timeline.
    if (use_segmented_fx_profile) {
      double cumulative_duration_sec = 0.0;
      external_fx_profile_last_change_offset_sec = 0.0;
      external_fx_profile_has_dwell_sized_segment = false;
      for (std::size_t index = 0;
           index < external_fx_segments.size();
           ++index) {
        if (index + 1 == external_fx_segments.size()) {
          external_fx_profile_last_change_offset_sec =
              cumulative_duration_sec;
        }
        cumulative_duration_sec +=
            external_fx_segments[index].duration_sec;
        external_fx_profile_has_dwell_sized_segment =
            external_fx_profile_has_dwell_sized_segment ||
            (external_fx_segments[index].duration_sec >=
                 crg_gait_activation_dwell_sec &&
             (external_fx_segments[index].left_fx_newton >
                  crg_gait_zero_wrench_tolerance ||
              external_fx_segments[index].right_fx_newton >
                  crg_gait_zero_wrench_tolerance));
      }
      external_force_duration_sec = cumulative_duration_sec;
    } else if (use_collaborative_transport_force_profile) {
      external_fx_profile_last_change_offset_sec =
          external_force_duration_sec;
      external_fx_profile_has_dwell_sized_segment =
          external_force_duration_sec >=
          crg_gait_activation_dwell_sec;
    } else {
      external_fx_profile_has_dwell_sized_segment =
          external_force_duration_sec >=
          crg_gait_activation_dwell_sec;
    }
  }
  const int64_t external_force_start_tick = std::llround(
      external_force_start_sec / gait_profile_tick_sec);
  const int64_t external_force_duration_tick = std::llround(
      external_force_duration_sec / gait_profile_tick_sec);
  const int64_t external_force_end_tick =
      external_force_start_tick + external_force_duration_tick;
  const int64_t stop_time_tick =
      stop_time_sec > 0.0
          ? std::llround(stop_time_sec / gait_profile_tick_sec)
          : -1;
  std::vector<int64_t> external_fx_segment_end_offset_ticks;
  int64_t cumulative_segment_ticks = 0;
  for (const auto& segment : external_fx_segments) {
    cumulative_segment_ticks += std::llround(
        segment.duration_sec / gait_profile_tick_sec);
    external_fx_segment_end_offset_ticks.push_back(
        cumulative_segment_ticks);
  }
  if (enable_crg_guided_gait_test &&
      2.0 * external_force_ramp_sec >= external_force_duration_sec) {
    std::cout
        << "[WARN] The selected external-force profile has no constant "
        << "plateau; it is a triangular/impulsive CRG gait input."
        << std::endl;
  }
  if (enable_crg_guided_gait_test &&
      !external_fx_profile_has_dwell_sized_segment) {
    std::cout
        << "[WARN] No force segment is at least 250 ms. This is a "
        << "rejection-only impulse profile; no plan submission is expected."
        << std::endl;
  }
  if (use_collaborative_transport_force_profile &&
      external_force_duration_sec <
          collaborative_transport_force_profile
                  .minimumProfileDurationSec() +
              external_force_ramp_sec) {
    std::cout
        << "[WARN] Collaborative transport force duration is shorter than "
        << "the complete lead/correction/recovery phases plus final unload; "
        << "use at least "
        << collaborative_transport_force_profile
                   .minimumProfileDurationSec() +
               external_force_ramp_sec
        << " s for a representative experiment."
        << std::endl;
  }
  if (use_segmented_fx_profile) {
    for (std::size_t index = 1;
         index < external_fx_segments.size();
         ++index) {
      const auto& previous = external_fx_segments[index - 1];
      const auto& current = external_fx_segments[index];
      if (std::abs(
              current.left_fx_newton -
              previous.left_fx_newton) > 1.0 ||
          std::abs(
              current.right_fx_newton -
              previous.right_fx_newton) > 1.0) {
        std::cout
            << "[WARN] External fx segment boundary " << index
            << " changes at least one hand by more than 1 N."
            << std::endl;
      }
    }
  }
  // Includes CRG rise/dwell, the preserved Standing phase, the complete
  // finite gait tail, and post-gait observation margin.
  constexpr double crg_gait_min_observation_after_force_start_sec = 7.5;
  constexpr double crg_gait_stop_recovery_after_profile_end_sec = 4.5;
  const double required_gait_stop_time_sec = std::max(
      {external_force_start_sec +
           crg_gait_min_observation_after_force_start_sec,
       external_force_start_sec +
           external_fx_profile_last_change_offset_sec +
           crg_gait_min_observation_after_force_start_sec,
       external_force_start_sec +
           external_force_duration_sec +
           crg_gait_stop_recovery_after_profile_end_sec});
  if (enable_crg_guided_gait_test &&
      stop_time_sec > 0.0 &&
      stop_time_sec < required_gait_stop_time_sec) {
    std::cerr
        << "--gait-from-crg bounded runs require --stop-time >= "
        << required_gait_stop_time_sec
        << " s so the last force change, rolling straight gait, final "
        << "unload, and recovery can be observed." << std::endl;
    return -1;
  }

  if(!useRobot && !useSim) {
    std::cerr << "Please specify either --sim or --robot <network_interface>" << std::endl;
    return -1;
  }

  if (useSim && !useRobot && !feedback_loop_option_user_set) {
    disable_feedback_loops = true;
  }

  if (enable_torso_compliance_wbc_test) {
    if (useRobot || !useSim) {
      std::cerr << "Measured-wrist CRG WBC test is simulation-only; hardware "
                << "state/wrench acquisition and safety require separate validation." << std::endl;
      return -1;
    }
    if (waist_roll_compliance_kp_user_set) {
      torso_spring_roll_kp = waist_roll_compliance_kp;
      std::cout << "Compatibility: --waist-roll-compliance-kp is treated as --torso-spring-roll-kp in torso compliance WBC test." << std::endl;
    }
    if (waist_roll_compliance_kd_user_set) {
      torso_spring_roll_kd = waist_roll_compliance_kd;
      std::cout << "Compatibility: --waist-roll-compliance-kd is treated as --torso-spring-roll-kd in torso compliance WBC test." << std::endl;
    }
    if (waist_pitch_compliance_kp_user_set) {
      torso_spring_pitch_kp = waist_pitch_compliance_kp;
      std::cout << "Compatibility: --waist-pitch-compliance-kp is treated as --torso-spring-pitch-kp in torso compliance WBC test." << std::endl;
    }
    if (waist_pitch_compliance_kd_user_set) {
      torso_spring_pitch_kd = waist_pitch_compliance_kd;
      std::cout << "Compatibility: --waist-pitch-compliance-kd is treated as --torso-spring-pitch-kd in torso compliance WBC test." << std::endl;
    }
    if (waist_yaw_compliance_kp_user_set) {
      torso_spring_yaw_kp = waist_yaw_compliance_kp;
      std::cout << "Compatibility: --waist-yaw-compliance-kp is treated as --torso-spring-yaw-kp in torso compliance WBC test." << std::endl;
    }
    if (waist_yaw_compliance_kd_user_set) {
      torso_spring_yaw_kd = waist_yaw_compliance_kd;
      std::cout << "Compatibility: --waist-yaw-compliance-kd is treated as --torso-spring-yaw-kd in torso compliance WBC test." << std::endl;
    }

    waist_yaw_compliance_kp = 0.0;
    waist_yaw_compliance_kd = 0.0;
    waist_roll_compliance_kp = 0.0;
    waist_roll_compliance_kd = 0.0;
    waist_pitch_compliance_kp = 0.0;
    waist_pitch_compliance_kd = 0.0;
  }
  if (enable_torso_compliance_wbc_test && !feedback_loop_option_user_set) {
    disable_feedback_loops = true;
  }

  if (torso_spring_kp < 0.0 || torso_spring_kd < 0.0 ||
      torso_spring_roll_kp < 0.0 || torso_spring_roll_kd < 0.0 ||
      torso_spring_pitch_kp < 0.0 || torso_spring_pitch_kd < 0.0 ||
      torso_spring_yaw_kp < 0.0 || torso_spring_yaw_kd < 0.0 ||
      torso_spring_weight < 0.0 ||
      waist_yaw_compliance_kp < 0.0 || waist_yaw_compliance_kd < 0.0 ||
      waist_roll_compliance_kp < 0.0 || waist_roll_compliance_kd < 0.0 ||
      waist_pitch_compliance_kp < 0.0 || waist_pitch_compliance_kd < 0.0) {
    std::cerr << "Torso/waist spring parameters must be non-negative." << std::endl;
    return -1;
  }

  if (enable_waist_yaw_sine_test && (!useSim || useRobot)) {
    std::cerr << "Waist yaw sine test is MuJoCo-only; use --sim without --robot." << std::endl;
    return -1;
  }
  if (waist_yaw_test_freq_hz < 0.0 || waist_yaw_test_duration_sec < 0.0 || waist_yaw_test_max_tau_nm < 0.0) {
    std::cerr << "Waist yaw sine test frequency, duration and max tau must be non-negative." << std::endl;
    return -1;
  }
  if (enable_torso_compliance_numeric_test && (!useSim || useRobot)) {
    std::cerr << "Torso compliance numeric test is MuJoCo-only; use --sim without --robot." << std::endl;
    return -1;
  }
  if (enable_joint_pd_hold_test && (!useSim || useRobot)) {
    std::cerr << "Joint PD hold test is simulation-only; use --sim without --robot." << std::endl;
    return -1;
  }
  if (enable_torso_compliance_numeric_test &&
      !enable_torso_compliance_zero_input_test &&
      !(enable_external_left_force_test || enable_external_right_force_test ||
        enable_external_left_torque_test || enable_external_right_torque_test)) {
    std::cerr << "Torso compliance numeric test requires at least one existing --external-left/right-* wrench input." << std::endl;
    return -1;
  }
  if (!std::isfinite(crg_rho) || crg_rho < 0.0 || crg_rho > 1.0) {
    std::cerr << "CRG rho must be finite and in [0, 1]." << std::endl;
    return -1;
  }
  if (!std::isfinite(crg_admittance_scale) ||
      crg_admittance_scale < crg_admittance_scale_min ||
      crg_admittance_scale > crg_admittance_scale_max) {
    std::cerr << "CRG admittance scale must be finite and in ["
              << crg_admittance_scale_min << ", "
              << crg_admittance_scale_max << "]." << std::endl;
    return -1;
  }
  if (!std::isfinite(crg_admittance_translation_limit_m) ||
      crg_admittance_translation_limit_m <
          crg_admittance_translation_limit_min_m ||
      crg_admittance_translation_limit_m >
          crg_admittance_translation_limit_max_m) {
    std::cerr << "CRG admittance translation limit must be finite and in ["
              << crg_admittance_translation_limit_min_m << ", "
              << crg_admittance_translation_limit_max_m << "] meters."
              << std::endl;
    return -1;
  }
  if (!std::isfinite(stop_time_sec) ||
      stop_time_sec == 0.0 || stop_time_sec < -1.0) {
    std::cerr << "Stop time must be positive, or negative to disable it." << std::endl;
    return -1;
  }
  if (use_mujoco_step && (useRobot || stop_time_sec <= 0.0)) {
    std::cerr << "--use-mujoco-step is a bounded MuJoCo-only mode; use --sim "
              << "without --robot and provide a positive --stop-time."
              << std::endl;
    return -1;
  }
  if (mujoco_torque_limit_scale == 0.0 || mujoco_torque_limit_scale < -1.0) {
    std::cerr << "MuJoCo torque limit scale must be positive, or negative to disable it." << std::endl;
    return -1;
  }
  if (initial_foot_clearance < 0.0) {
    std::cerr << "Initial foot clearance must be non-negative." << std::endl;
    return -1;
  }

  const bool crg_admittance_translation_limit_enabled =
      !(enable_torso_compliance_numeric_test &&
        !enable_torso_compliance_wbc_test);
  labrob::InteractionGuidedFootstepAdjuster::Parameters
      gait_mapping_parameters;
  if (enable_crg_guided_gait_test) {
    gait_mapping_parameters.continuous_straight_walking = true;
    // Long, straight MuJoCo pilot. Keep WBC and IS-MPC unchanged while making
    // each landed translation larger than the observed 2--3 mm foot tracking
    // error and allowing enough time to dissipate lateral motion.
    //
    // Physical interaction force and stride are deliberately decoupled. The
    // validated 5 N/hand pilot uses admittance_scale=0.25 (800 N/m effective
    // stiffness), so its steady common displacement is 6.25 mm. A 1.15 1/s
    // mapping gain raises the steady target from 6.83 mm to about 7.85 mm.
    // The existing force ramp, activation dwell, and per-landing slew stage
    // the increase instead of commanding the final stride immediately. Even
    // larger valid CRG displacements remain
    // hard-capped at a 9.45 mm target step.
    // The 3.5 mm per-landing slew ramps the first eight steps. Single support
    // retains the validated 600 ms duration; the long DS supplies recovery
    // between swings.
    gait_mapping_parameters.maximum_continuous_translation_steps = 8;
    gait_mapping_parameters.starting_duration_msec = 600;
    gait_mapping_parameters.single_support_duration_msec = 600;
    gait_mapping_parameters.double_support_duration_msec = 1500;
    gait_mapping_parameters.stopping_duration_msec = 2000;
    gait_mapping_parameters.maximum_forward_velocity_mps = 0.0045;
    gait_mapping_parameters.maximum_step_length_m = 0.015;
    gait_mapping_parameters.maximum_step_length_change_m = 0.0035;
    gait_mapping_parameters.common_motion_kp_per_sec = 1.15;
    gait_mapping_parameters.maximum_hand_displacement_m =
        crg_admittance_translation_limit_m;
    if (enable_thresholded_yaw_gait_test) {
      gait_mapping_parameters.yaw_gate.enabled = true;
      gait_mapping_parameters.yaw_gate
          .activation_moment_threshold_nm =
          gait_yaw_moment_enter_nm;
      gait_mapping_parameters.yaw_gate
          .deactivation_moment_threshold_nm =
          gait_yaw_moment_exit_nm;
      gait_mapping_parameters.yaw_gate
          .yaw_error_deadband_rad =
          gait_yaw_error_deadband_rad;
      gait_mapping_parameters.yaw_gate
          .yaw_error_kp_per_sec =
          gait_yaw_kp_per_sec;
      gait_mapping_parameters.yaw_gate
          .maximum_yaw_rate_rad_per_sec =
          gait_yaw_rate_limit_radps;
      gait_mapping_parameters.maximum_yaw_step_rad =
          gait_yaw_step_limit_rad;
      gait_mapping_parameters.maximum_yaw_step_change_rad =
          gait_yaw_step_slew_rad;
      gait_mapping_parameters.maximum_cumulative_yaw_rad =
          gait_yaw_total_limit_rad;
    }
  }
  std::ostringstream metadata_stream;
  metadata_stream << std::setprecision(17)
                  << "crg_rho=" << crg_rho << "\n"
                  << "crg_admittance_scale="
                  << crg_admittance_scale << "\n"
                  << "crg_arm_ma_translation_kg="
                  << crg_base_ma_translation / crg_admittance_scale << "\n"
                  << "crg_arm_da_translation_n_s_per_m="
                  << crg_base_da_translation / crg_admittance_scale << "\n"
                  << "crg_arm_ka_translation_n_per_m="
                  << crg_base_ka_translation / crg_admittance_scale << "\n"
                  << "crg_admittance_translation_limit_enabled="
                  << (crg_admittance_translation_limit_enabled ? 1 : 0) << "\n"
                  << "crg_admittance_translation_limit_m="
                  << crg_admittance_translation_limit_m << "\n"
                  << "crg_admittance_translation_limit_effective_m="
                  << (crg_admittance_translation_limit_enabled
                          ? crg_admittance_translation_limit_m
                          : 1e9)
                  << "\n"
                  << "crg_arm_force_at_translation_limit_n="
                  << (crg_admittance_translation_limit_enabled
                          ? (crg_base_ka_translation /
                             crg_admittance_scale) *
                                crg_admittance_translation_limit_m
                          : std::numeric_limits<double>::quiet_NaN())
                  << "\n"
                  << "torso_compliance_wbc_test="
                  << (enable_torso_compliance_wbc_test ? 1 : 0) << "\n"
                  << "wbc_use_interaction_wrench="
                  << (wbc_use_interaction_wrench ? 1 : 0) << "\n"
                  << "gait_from_crg="
                  << (enable_crg_guided_gait_test ? 1 : 0) << "\n"
                  << "gait_common_deadband_m="
                  << gait_mapping_parameters.common_motion_deadband_m << "\n"
                  << "gait_common_kp_per_sec="
                  << gait_mapping_parameters.common_motion_kp_per_sec << "\n"
                  << "gait_activation_dwell_msec="
                  << gait_mapping_parameters
                         .interaction_activation_dwell_msec
                  << "\n"
                  << "gait_continuous_straight_walking="
                  << (enable_crg_guided_gait_test ? 1 : 0) << "\n"
                  << "gait_continuous_replanning_steps="
                  << gait_mapping_parameters.continuous_replanning_steps
                  << "\n"
                  << "gait_maximum_continuous_translation_steps="
                  << gait_mapping_parameters
                         .maximum_continuous_translation_steps
                  << "\n"
                  << "gait_maximum_step_length_change_m="
                  << gait_mapping_parameters.maximum_step_length_change_m
                  << "\n"
                  << "gait_maximum_step_length_m="
                  << gait_mapping_parameters.maximum_step_length_m
                  << "\n"
                  << "gait_maximum_forward_velocity_mps="
                  << gait_mapping_parameters.maximum_forward_velocity_mps
                  << "\n"
                  << "gait_maximum_hand_displacement_m="
                  << gait_mapping_parameters.maximum_hand_displacement_m
                  << "\n"
                  << "gait_thresholded_yaw="
                  << (enable_thresholded_yaw_gait_test ? 1 : 0)
                  << "\n"
                  << "gait_yaw_moment_enter_nm="
                  << gait_mapping_parameters.yaw_gate
                         .activation_moment_threshold_nm
                  << "\n"
                  << "gait_yaw_moment_exit_nm="
                  << gait_mapping_parameters.yaw_gate
                         .deactivation_moment_threshold_nm
                  << "\n"
                  << "gait_yaw_error_deadband_rad="
                  << gait_mapping_parameters.yaw_gate
                         .yaw_error_deadband_rad
                  << "\n"
                  << "gait_yaw_kp_per_sec="
                  << gait_mapping_parameters.yaw_gate
                         .yaw_error_kp_per_sec
                  << "\n"
                  << "gait_yaw_rate_limit_radps="
                  << gait_mapping_parameters.yaw_gate
                         .maximum_yaw_rate_rad_per_sec
                  << "\n"
                  << "gait_yaw_step_limit_rad="
                  << gait_mapping_parameters.maximum_yaw_step_rad
                  << "\n"
                  << "gait_yaw_step_slew_rad="
                  << gait_mapping_parameters
                         .maximum_yaw_step_change_rad
                  << "\n"
                  << "gait_yaw_total_limit_rad="
                  << gait_mapping_parameters
                         .maximum_cumulative_yaw_rad
                  << "\n"
                  << "gait_starting_duration_msec="
                  << gait_mapping_parameters.starting_duration_msec
                  << "\n"
                  << "gait_single_support_duration_msec="
                  << gait_mapping_parameters.single_support_duration_msec
                  << "\n"
                  << "gait_double_support_duration_msec="
                  << gait_mapping_parameters.double_support_duration_msec
                  << "\n"
                  << "gait_stopping_duration_msec="
                  << gait_mapping_parameters.stopping_duration_msec
                  << "\n"
                  << "external_force_start_sec="
                  << external_force_start_sec << "\n"
                  << "external_force_duration_sec="
                  << external_force_duration_sec << "\n"
                  << "external_force_ramp_sec="
                  << external_force_ramp_sec << "\n"
                  << "external_fx_profile_mode="
                  << (use_segmented_fx_profile
                          ? "segmented"
                          : (use_collaborative_transport_force_profile
                                 ? "collaborative_transport_phased"
                                 : "legacy"))
                  << "\n"
                  << "external_fx_profile_segment_count="
                  << (use_segmented_fx_profile
                          ? external_fx_segments.size()
                          : (use_collaborative_transport_force_profile
                                 ? static_cast<std::size_t>(0)
                                 : static_cast<std::size_t>(
                                       enable_external_left_force_test ||
                                       enable_external_right_force_test)))
                  << "\n"
                  << "collaborative_force_mean_n="
                  << collaborative_transport_force_parameters
                         .mean_force_newton
                  << "\n"
                  << "collaborative_force_variation_n="
                  << collaborative_transport_force_parameters
                         .variation_amplitude_newton
                  << "\n"
                  << "collaborative_force_initial_hold_sec="
                  << collaborative_transport_force_parameters
                         .initial_hold_sec
                  << "\n"
                  << "collaborative_force_rise_sec="
                  << collaborative_transport_force_parameters
                         .rise_sec
                  << "\n"
                  << "collaborative_force_high_hold_sec="
                  << collaborative_transport_force_parameters
                         .high_hold_sec
                  << "\n"
                  << "collaborative_force_high_to_low_sec="
                  << collaborative_transport_force_parameters
                         .high_to_low_sec
                  << "\n"
                  << "collaborative_force_low_hold_sec="
                  << collaborative_transport_force_parameters
                         .low_hold_sec
                  << "\n"
                  << "collaborative_force_recovery_sec="
                  << collaborative_transport_force_parameters
                         .recovery_sec
                  << "\n"
                  << "collaborative_force_profile_phase_count=7"
                  << "\n"
                  << "external_fx_profile_conservative_min_n="
                  << (use_collaborative_transport_force_profile
                          ? collaborative_transport_force_profile
                                .unconstrainedMinimumForceNewtons()
                          : external_fx_profile_min_force_n)
                  << "\n"
                  << "external_fx_profile_conservative_max_n="
                  << external_fx_profile_max_force_n
                  << "\n";
  double metadata_segment_end_sec = external_force_start_sec;
  for (std::size_t index = 0;
       index < external_fx_segments.size();
       ++index) {
    const auto& segment = external_fx_segments[index];
    const double segment_start_sec = metadata_segment_end_sec;
    metadata_segment_end_sec += segment.duration_sec;
    metadata_stream
        << "external_fx_segment_" << index << "="
        << segment_start_sec << ","
        << metadata_segment_end_sec << ","
        << std::llround(segment_start_sec / 0.002) << ","
        << std::llround(metadata_segment_end_sec / 0.002) << ","
        << segment.left_fx_newton << ","
        << segment.right_fx_newton << "\n";
  }
  if (!use_segmented_fx_profile &&
      !use_collaborative_transport_force_profile &&
      (enable_external_left_force_test ||
       enable_external_right_force_test)) {
    metadata_stream
        << "external_fx_segment_0="
        << external_force_start_sec << ","
        << external_force_start_sec + external_force_duration_sec << ","
        << external_force_start_tick << ","
        << external_force_end_tick << ","
        << external_left_fx_newton << ","
        << external_right_fx_newton << "\n";
  }
  metadata_stream
      << "expected_stop_sec=" << stop_time_sec << "\n"
      << "command=";
  for (int i = 0; i < argc; ++i) {
    if (i > 0) {
      metadata_stream << " ";
    }
    metadata_stream << argv[i];
  }
  metadata_stream << "\n";
  compliance_test_metadata = metadata_stream.str();

  std::cout << "Torso spring (WBC): kp(r,p,y)=("
            << torso_spring_roll_kp << ", "
            << torso_spring_pitch_kp << ", "
            << torso_spring_yaw_kp << "), kd(r,p,y)=("
            << torso_spring_roll_kd << ", "
            << torso_spring_pitch_kd << ", "
            << torso_spring_yaw_kd << ")"
            << ", weight=" << torso_spring_weight << std::endl;
  std::cout << "Waist compliance gains: yaw(kp,kd)=("
            << waist_yaw_compliance_kp << ", " << waist_yaw_compliance_kd
            << "), roll(kp,kd)=(" << waist_roll_compliance_kp << ", " << waist_roll_compliance_kd
            << "), pitch(kp,kd)=(" << waist_pitch_compliance_kp << ", " << waist_pitch_compliance_kd
            << ")" << std::endl;
  if (enable_waist_yaw_sine_test) {
    std::cout << "Waist yaw sine test: amp=" << waist_yaw_test_amp_nm
              << " N*m, freq=" << waist_yaw_test_freq_hz
              << " Hz, start=" << waist_yaw_test_start_sec
              << " s, duration=" << waist_yaw_test_duration_sec
              << " s, max_tau=" << waist_yaw_test_max_tau_nm << " N*m" << std::endl;
  }
  if (enable_joint_pd_hold_test) {
    std::cout << "Joint PD hold test enabled: WBC update is bypassed and the initial joint pose is held." << std::endl;
  }
  if (mujoco_torque_limit_scale > 0.0) {
    std::cout << "MuJoCo torque clamp enabled with scale=" << mujoco_torque_limit_scale << std::endl;
  }
  if (auto_initial_base_height) {
    std::cout << "Auto initial base height enabled: target foot clearance="
              << initial_foot_clearance << " m" << std::endl;
  }
  if (enable_torso_compliance_numeric_test) {
    if (enable_torso_compliance_wbc_test) {
      std::cout << "CRG/WBC compliance test enabled with rho=" << crg_rho
                << ". Torso and residual-arm outputs are applied to WBC."
                << std::endl;
    } else {
      std::cout << "Torso compliance numeric test enabled. Output is logged only and is not applied to WBC." << std::endl;
    }
    if (enable_torso_compliance_zero_input_test) {
      std::cout << "  Source wrench: zero input injected only at the torso generator input." << std::endl;
    } else if (enable_torso_compliance_wbc_test) {
      std::cout << "  Source wrench: applied MuJoCo wrist wrench (ideal simulated measurement)." << std::endl;
    } else {
      std::cout << "  Source wrench: EstimateForce filtered wrist wrench after applying existing external-force test inputs." << std::endl;
    }
    std::cout << "  Ab source: Eq. (11) from current Pinocchio torso-to-wrist lever arms in world/LWA frame." << std::endl;
    if (enable_torso_compliance_wbc_test) {
      std::cout
          << "  WBC coupling: Eq. (20) uses torso position/velocity/acceleration; "
          << "Eq. (21) uses residual-arm position/velocity/acceleration in a "
          << "measured Cartesian closed loop."
          << std::endl;
      std::cout << "  WBC Eq. (3) known-wrench feedforward: "
                << (wbc_use_interaction_wrench ? "enabled" : "disabled")
                << "." << std::endl;
      std::cout << "  EstimateForce remains logged but is not fed back, avoiding an algebraic estimator/controller loop in simulation." << std::endl;
      if (disable_feedback_loops) {
        std::cout << "  Feedback isolation: TotalBody/CoM/EKF feedback loops are disabled for this run." << std::endl;
      }
    }
  }

 signal(SIGINT, signalHandler);

  // Load MJCF (for Mujoco):
  const int kErrorLength = 1024;          // load error string length
  char loadError[kErrorLength] = "";
  const std::string mjcf_filepath =
      resolveProjectPath("g1_mj_description/g1_29dof_with_hand_scene.xml").string();
  mjModel* mj_model_ptr = mj_loadXML(mjcf_filepath.c_str(), nullptr, loadError, kErrorLength);
  if (!mj_model_ptr) {
    std::cerr << "Error loading model: " << loadError << std::endl;
    return -1;
  }
  mjData* mj_data_ptr = mj_makeData(mj_model_ptr);

  const int waist_yaw_joint_id = mj_name2id(mj_model_ptr, mjOBJ_JOINT, "waist_yaw_joint");
  const int waist_yaw_qpos_adr = (waist_yaw_joint_id >= 0) ? mj_model_ptr->jnt_qposadr[waist_yaw_joint_id] : -1;
  const int waist_yaw_dof_adr = (waist_yaw_joint_id >= 0) ? mj_model_ptr->jnt_dofadr[waist_yaw_joint_id] : -1;
  int waist_yaw_actuator_idx = -1;
  for (int i = 0; i < mj_model_ptr->nu; ++i) {
    if (mj_model_ptr->actuator_trnid[i * 2] == waist_yaw_joint_id) {
      waist_yaw_actuator_idx = i;
      break;
    }
  }
  if (waist_yaw_joint_id >= 0) {
    std::cout << "Waist yaw diagnostic: joint_id=" << waist_yaw_joint_id
              << ", actuator_idx=" << waist_yaw_actuator_idx
              << ", qpos_adr=" << waist_yaw_qpos_adr
              << ", dof_adr=" << waist_yaw_dof_adr << std::endl;
  } else {
    std::cout << "Waist yaw diagnostic: joint not found in MuJoCo model." << std::endl;
  }
  double last_waist_diag_time = -1.0;
  double last_ctrl_diag_time = -1.0;
  double last_runtime_stance_diag_time = -1.0;

  if (useRobot && !disable_feedback_loops) {
    std::cout << "Press 'X' on the GAMEPAD to toggle CoM closed loop." << std::endl;
    std::cout << "Press 'Y' on the GAMEPAD to end the program." << std::endl;
    std::cout << "Press 'B' on the GAMEPAD to switch walking state." << std::endl;
    std::cout << "If GAMEPAD is not used, select now which loops to close:" << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "1. Center of Mass (CoM)" << std::endl;
    std::cout << "2. Total Body" << std::endl;
    std::cout << "3. Extended Kalman Filter (EKF)" << std::endl;
    std::cout << "You can select multiple options by entering their numbers separated by spaces (e.g., '1 3' for CoM and EKF)." << std::endl;
    std::cout << "Enter your choice: " << std::endl;
    std::string user_input;
    std::getline(std::cin, user_input);
    std::istringstream iss(user_input);
    std::string token;
    while (iss >> token) {
      if (token == "1") {
        isCoMLoopClosed = true;
      } else if (token == "2") {
        isTotalBodyLoopClosed = true;
      } else if (token == "3") {
        isEKFactive = true;
      } 
    }
  } else if (!disable_feedback_loops) {
    isTotalBodyLoopClosed = true;
    isCoMLoopClosed = true;
    isEKFactive = true;
  } else {
    isTotalBodyLoopClosed = false;
    isCoMLoopClosed = false;
    isEKFactive = false;
    std::cout << "Feedback loops disabled: WBC will use MuJoCo simulation state without EKF/feedback state switching." << std::endl;
  }
  

  // Init robot posture:
  mjtNum waist_y_init = 0.0;
  mjtNum r_hip_y_init = -0.005;
  mjtNum r_hip_r_init = -0.04;
  mjtNum r_hip_p_init = -0.44;
  mjtNum r_knee_init = 0.95;
  mjtNum r_ankle_p_init = -0.49;
  mjtNum r_ankle_r_init = 0.07;
  mjtNum l_hip_y_init = 0.0;
  mjtNum l_hip_r_init = -r_hip_r_init;
  mjtNum l_hip_p_init = r_hip_p_init;
  mjtNum l_knee_init = r_knee_init;
  mjtNum l_ankle_p_init = r_ankle_p_init;
  mjtNum l_ankle_r_init = -r_ankle_r_init;
  mjtNum r_shoulder_p_init = 0.07;
  mjtNum r_shoulder_r_init = -0.12;
  mjtNum r_shoulder_y_init = 0.0;
  mjtNum r_elbow_p_init = 3.14 / 2.0 - 0.44;
  mjtNum l_shoulder_p_init = r_shoulder_p_init;
  mjtNum l_shoulder_r_init = -r_shoulder_r_init;
  mjtNum l_shoulder_y_init = 0.0;
  mjtNum l_elbow_p_init = r_elbow_p_init;

  for (int i = 0; i < mj_model_ptr->nq; ++i) {
    mj_data_ptr->qpos[i] = 0.0;
  }
  // mj_data_ptr->qpos[0] = 10.0;
  // mj_data_ptr->qpos[1] = 10.0;

  mj_data_ptr->qpos[2] = 0.792151-0.125+0.0263 - 0.071 + 0.105 - 0.010526;
  mj_data_ptr->qpos[3] = 1.0;
  auto set_joint_qpos = [&](const char* joint_name, mjtNum value) {
    const int joint_id = mj_name2id(mj_model_ptr, mjOBJ_JOINT, joint_name);
    if (joint_id >= 0) {
      mj_data_ptr->qpos[mj_model_ptr->jnt_qposadr[joint_id]] = value;
    }
  };
  auto set_hand_joint_hold_qpos = [&](const char* joint_name, mjtNum value) {
    const int joint_id = mj_name2id(mj_model_ptr, mjOBJ_JOINT, joint_name);
    if (joint_id < 0) {
      return;
    }

    mj_data_ptr->qpos[mj_model_ptr->jnt_qposadr[joint_id]] = value;
    const int dof_id = mj_model_ptr->jnt_dofadr[joint_id];
    mj_model_ptr->dof_damping[dof_id] = std::max<mjtNum>(mj_model_ptr->dof_damping[dof_id], 0.08);
    mj_model_ptr->dof_frictionloss[dof_id] = std::max<mjtNum>(mj_model_ptr->dof_frictionloss[dof_id], 0.002);
    mj_model_ptr->dof_armature[dof_id] = std::max<mjtNum>(mj_model_ptr->dof_armature[dof_id], 1e-4);
  };

  set_joint_qpos("waist_yaw_joint", waist_y_init);
  set_joint_qpos("waist_roll_joint", 0.0);
  set_joint_qpos("waist_pitch_joint", 0.0);
  set_joint_qpos("right_hip_yaw_joint", r_hip_y_init);
  set_joint_qpos("right_hip_roll_joint", r_hip_r_init);
  set_joint_qpos("right_hip_pitch_joint", r_hip_p_init);
  set_joint_qpos("right_knee_joint", r_knee_init);
  set_joint_qpos("right_ankle_pitch_joint", r_ankle_p_init);
  set_joint_qpos("right_ankle_roll_joint", r_ankle_r_init);
  set_joint_qpos("left_hip_yaw_joint", l_hip_y_init);
  set_joint_qpos("left_hip_roll_joint", l_hip_r_init);
  set_joint_qpos("left_hip_pitch_joint", l_hip_p_init);
  set_joint_qpos("left_knee_joint", l_knee_init);
  set_joint_qpos("left_ankle_pitch_joint", l_ankle_p_init);
  set_joint_qpos("left_ankle_roll_joint", l_ankle_r_init);
  set_joint_qpos("right_shoulder_pitch_joint", r_shoulder_p_init);
  set_joint_qpos("right_shoulder_roll_joint", r_shoulder_r_init);
  set_joint_qpos("right_shoulder_yaw_joint", r_shoulder_y_init);
  // set_joint_qpos("right_elbow_joint", r_elbow_p_init);
  set_joint_qpos("left_shoulder_pitch_joint", l_shoulder_p_init);
  set_joint_qpos("left_shoulder_roll_joint", l_shoulder_r_init);
  set_joint_qpos("left_shoulder_yaw_joint", l_shoulder_y_init);
  // set_joint_qpos("left_elbow_joint", l_elbow_p_init);

  set_hand_joint_hold_qpos("left_hand_thumb_0_joint", 0.0);
  set_hand_joint_hold_qpos("left_hand_thumb_1_joint", 0.25);
  set_hand_joint_hold_qpos("left_hand_thumb_2_joint", 0.35);
  set_hand_joint_hold_qpos("left_hand_middle_0_joint", -0.25);
  set_hand_joint_hold_qpos("left_hand_middle_1_joint", -0.35);
  set_hand_joint_hold_qpos("left_hand_index_0_joint", -0.25);
  set_hand_joint_hold_qpos("left_hand_index_1_joint", -0.35);
  set_hand_joint_hold_qpos("right_hand_thumb_0_joint", 0.0);
  set_hand_joint_hold_qpos("right_hand_thumb_1_joint", -0.25);
  set_hand_joint_hold_qpos("right_hand_thumb_2_joint", -0.35);
  set_hand_joint_hold_qpos("right_hand_middle_0_joint", 0.25);
  set_hand_joint_hold_qpos("right_hand_middle_1_joint", 0.35);
  set_hand_joint_hold_qpos("right_hand_index_0_joint", 0.25);
  set_hand_joint_hold_qpos("right_hand_index_1_joint", 0.35);

  mj_forward(mj_model_ptr, mj_data_ptr);
  printInitialStanceDiagnostics(mj_model_ptr, mj_data_ptr, "initial");
  if (auto_initial_base_height) {
    double min_foot_surface_z = 0.0;
    double max_foot_surface_z = 0.0;
    if (getFootSurfaceHeightRange(
            mj_model_ptr,
            mj_data_ptr,
            min_foot_surface_z,
            max_foot_surface_z)) {
      const double base_z_shift = initial_foot_clearance - min_foot_surface_z;
      mj_data_ptr->qpos[2] += base_z_shift;
      mj_forward(mj_model_ptr, mj_data_ptr);
      std::cout << "[stance-diag] auto_initial_base_height shift_z="
                << base_z_shift << std::endl;
      printInitialStanceDiagnostics(mj_model_ptr, mj_data_ptr, "after-auto-height");
    } else {
      std::cout << "[stance-diag] auto_initial_base_height skipped: no supported foot-contact geoms found."
                << std::endl;
    }
  }

  std::map<std::string, double> armatures;
  std::map<std::string, double> initial_joint_targets;
  std::map<std::string, double> fixed_hand_joint_targets;
  int controlled_actuator_count = 0;
  int fixed_hand_actuator_count = 0;
  for (int i = 0; i < mj_model_ptr->nu; ++i) {
    int joint_id = mj_model_ptr->actuator_trnid[i * 2];
    const char* joint_name_cstr = mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id);
    if (joint_name_cstr == nullptr) {
      continue;
    }
    std::string joint_name = std::string(joint_name_cstr);
    int dof_id = mj_model_ptr->jnt_dofadr[joint_id];
    armatures[joint_name] = mj_model_ptr->dof_armature[dof_id];
    initial_joint_targets[joint_name] = mj_data_ptr->qpos[mj_model_ptr->jnt_qposadr[joint_id]];
    if (getControlledJointIndex(joint_name) >= 0) {
      ++controlled_actuator_count;
    } else if (isHandJoint(joint_name)) {
      fixed_hand_joint_targets[joint_name] = mj_data_ptr->qpos[mj_model_ptr->jnt_qposadr[joint_id]];
      ++fixed_hand_actuator_count;
    }
  }
  std::cout << "MuJoCo actuator summary: total=" << mj_model_ptr->nu
            << ", WBC controlled=" << controlled_actuator_count
            << ", fixed hand=" << fixed_hand_actuator_count << std::endl;

  // Walking Manager:
  labrob::RobotState robot_state = robot_state_from_mujoco(mj_model_ptr, mj_data_ptr);

  labrob::ComplianceReferenceGenerator compliance_reference_generator;
  labrob::ComplianceReferenceGenerator::Parameters compliance_params;
  compliance_params.compliance_mode =
      labrob::ComplianceReferenceGenerator::ComplianceMode::HAND_ONLY;
  compliance_params.use_admittance_dynamics = true;
  compliance_params.use_measured_wrist_state = enable_torso_compliance_wbc_test;
  compliance_params.rho_left = crg_rho;
  compliance_params.rho_right = crg_rho;

  compliance_params.S_left.setZero();
  compliance_params.S_right.setZero();
  compliance_params.S_allocation_left.setZero();
  compliance_params.S_allocation_right.setZero();
  compliance_params.S_allocation_left.topLeftCorner<3, 3>().setIdentity();
  compliance_params.S_allocation_right.topLeftCorner<3, 3>().setIdentity();
  if (enable_crg_guided_gait_test) {
    // The gait source is the filtered pre-allocation CRG translation. The
    // default diagnostic path otherwise leaves these hand selectors at zero.
    compliance_params.S_left.topLeftCorner<3, 3>().setIdentity();
    compliance_params.S_right.topLeftCorner<3, 3>().setIdentity();
  }
  if (enable_torso_compliance_wbc_test) {
    // In the controlled force experiment rho is meant to be the fraction of
    // motion along each excited compliance direction. Penalizing unexcited
    // xyz directions makes a torso yaw avoid the desired x contribution
    // because it also creates harmless cross-axis wrist motion. Select the
    // actually excited force axes so rho=0.5 produces a 50:50 projection;
    // the residual arm task cancels any kinematic cross-axis component.
    const auto select_excited_translation_axes =
        [](Eigen::Matrix<double, 6, 6>& selector,
           double fx, double fy, double fz) {
          selector.setZero();
          const Eigen::Vector3d force(fx, fy, fz);
          for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(force(axis)) > 1e-9) {
              selector(axis, axis) = 1.0;
            }
          }
          if (selector.topLeftCorner<3, 3>().isZero(1e-12)) {
            selector.topLeftCorner<3, 3>().setIdentity();
          }
        };
    select_excited_translation_axes(
        compliance_params.S_allocation_left,
        external_left_fx_newton,
        external_left_fy_newton,
        external_left_fz_newton);
    select_excited_translation_axes(
        compliance_params.S_allocation_right,
        external_right_fx_newton,
        external_right_fy_newton,
        external_right_fz_newton);
  }

  compliance_params.Ma_left.setZero();
  compliance_params.Da_left.setZero();
  compliance_params.Ka_left.setZero();
  compliance_params.Ma_right.setZero();
  compliance_params.Da_right.setZero();
  compliance_params.Ka_right.setZero();

  // Eq. (6) arm admittance. Dividing translational Ma, Da and Ka by the
  // same positive scale preserves the normalized dynamics while multiplying
  // the unconstrained compliant response by that scale. The independent bound
  // below limits the force-equivalent equilibrium and allocation prediction;
  // it is not a hard bound on the actual wrist position in measured mode.
  const double crg_ma_translation =
      crg_base_ma_translation / crg_admittance_scale;
  const double crg_da_translation =
      crg_base_da_translation / crg_admittance_scale;
  const double crg_ka_translation =
      crg_base_ka_translation / crg_admittance_scale;
  if (!std::isfinite(crg_ma_translation) || crg_ma_translation <= 0.0 ||
      !std::isfinite(crg_da_translation) || crg_da_translation <= 0.0 ||
      !std::isfinite(crg_ka_translation) || crg_ka_translation <= 0.0) {
    std::cerr << "Derived CRG translational admittance parameters are invalid."
              << std::endl;
    return -1;
  }
  compliance_params.Ma_left.diagonal()
      << crg_ma_translation, crg_ma_translation, crg_ma_translation,
         0.1, 0.1, 0.1;
  compliance_params.Ka_left.diagonal()
      << crg_ka_translation, crg_ka_translation, crg_ka_translation,
         10.0, 10.0, 10.0;
  compliance_params.Da_left.diagonal()
      << crg_da_translation, crg_da_translation, crg_da_translation,
         2.0, 2.0, 2.0;
  compliance_params.Ma_right.diagonal()
      << crg_ma_translation, crg_ma_translation, crg_ma_translation,
         0.1, 0.1, 0.1;
  compliance_params.Ka_right.diagonal()
      << crg_ka_translation, crg_ka_translation, crg_ka_translation,
         10.0, 10.0, 10.0;
  compliance_params.Da_right.diagonal()
      << crg_da_translation, crg_da_translation, crg_da_translation,
         2.0, 2.0, 2.0;

  compliance_params.Kb.diagonal() << 100.0, 100.0, 100.0, 0.001, 0.001, 0.001;
  compliance_params.W_smooth.bottomRightCorner<3, 3>() =
      0.02 * Eigen::Matrix3d::Identity();

  // safety limit: do not comment this out
  compliance_params.delta_xc_left_limit
      << crg_admittance_translation_limit_m,
         crg_admittance_translation_limit_m,
         crg_admittance_translation_limit_m,
         0.08, 0.08, 0.08;
  compliance_params.delta_xc_right_limit
      << crg_admittance_translation_limit_m,
         crg_admittance_translation_limit_m,
         crg_admittance_translation_limit_m,
         0.08, 0.08, 0.08;
  compliance_params.delta_xb_min.tail<3>() << -0.15, -0.15, -0.20;
  compliance_params.delta_xb_max.tail<3>() <<  0.15,  0.15,  0.20;

  compliance_params.filter_alpha = 0.98;

  if (enable_torso_compliance_numeric_test) {
    // Both rho endpoints need the hand residual and torso branches enabled.
    compliance_params.compliance_mode =
        labrob::ComplianceReferenceGenerator::ComplianceMode::HAND_AND_TORSO;
    compliance_params.S_left.topLeftCorner<3, 3>().setIdentity();
    compliance_params.S_right.topLeftCorner<3, 3>().setIdentity();
    if (!enable_torso_compliance_wbc_test) {
      // Preserve the legacy log-only quasi-static diagnostic. The actual WBC
      // experiment above uses Eq. (6) dynamics and finite safety limits.
      compliance_params.use_admittance_dynamics = false;
      compliance_params.delta_xc_left_limit = ComplianceVector6d::Constant(1e9);
      compliance_params.delta_xc_right_limit = ComplianceVector6d::Constant(1e9);
    }
  }

  const double crg_force_at_translation_limit_n =
      crg_admittance_translation_limit_enabled
          ? crg_ka_translation * crg_admittance_translation_limit_m
          : std::numeric_limits<double>::quiet_NaN();
  const double max_external_force_component_n = std::max(
      {std::abs(external_fx_profile_max_force_n),
       std::abs(external_fx_profile_min_force_n),
       std::abs(external_left_fx_newton),
       std::abs(external_left_fy_newton),
       std::abs(external_left_fz_newton),
       std::abs(external_right_fx_newton),
       std::abs(external_right_fy_newton),
       std::abs(external_right_fz_newton)});
  if (enable_torso_compliance_wbc_test &&
      !enable_torso_compliance_zero_input_test &&
      max_external_force_component_n + 1e-12 >=
          crg_force_at_translation_limit_n) {
    std::cout
        << "[WARN] Configured external force has a steady-state demand at "
        << "or above the CRG translational limit: max component="
        << max_external_force_component_n
        << " N, steady-state per-axis threshold="
        << crg_force_at_translation_limit_n
        << " N. If held long enough, larger force components will not "
        << "increase the limited delta_xc component." << std::endl;
  }

  std::ostringstream crg_force_limit_stream;
  if (std::isfinite(crg_force_at_translation_limit_n)) {
    crg_force_limit_stream << crg_force_at_translation_limit_n << " N/axis";
  } else {
    crg_force_limit_stream << "disabled";
  }

  std::cout << "CRG params: rho=" << crg_rho
            << ", admittance_scale=" << crg_admittance_scale
            << ", mode="
            << (enable_torso_compliance_wbc_test
                    ? "HAND_AND_TORSO"
                    : (enable_crg_guided_gait_test
                           ? "HAND_ONLY_GAIT_SOURCE"
                           : "diagnostic"))
            << ", Kb_rpy=("
            << compliance_params.Kb.diagonal().tail<3>().transpose()
            << "), Ma_translation=("
            << compliance_params.Ma_left.diagonal().head<3>().transpose()
            << "), Da_translation=("
            << compliance_params.Da_left.diagonal().head<3>().transpose()
            << "), Ka_translation=("
            << compliance_params.Ka_left.diagonal().head<3>().transpose()
            << "), admittance_translation_limit=("
            << compliance_params.delta_xc_left_limit.head<3>().transpose()
            << "), force_at_translation_limit="
            << crg_force_limit_stream.str()
            << ", xb_bounds_min=("
            << compliance_params.delta_xb_min.tail<3>().transpose()
            << "), xb_bounds_max=("
            << compliance_params.delta_xb_max.tail<3>().transpose()
            << ")" << std::endl;

  compliance_reference_generator.setParameters(compliance_params);
  compliance_reference_generator.reset();   // clear workspace shift and velocity history
  double previous_compliance_time = -1.0;
  ComplianceVector6d compliance_wrench_reference_left =
      ComplianceVector6d::Zero();
  ComplianceVector6d compliance_wrench_reference_right =
      ComplianceVector6d::Zero();
  bool compliance_wrench_reference_initialized = false;
  bool compliance_wrench_reference_frozen = false;
  bool measured_wrist_reference_initialized = false;
  Eigen::Vector3d left_nominal_wrist_lever = Eigen::Vector3d::Zero();
  Eigen::Vector3d right_nominal_wrist_lever = Eigen::Vector3d::Zero();
  double measured_wrist_peak_error = 0.0;
  double measured_wrist_peak_acceleration = 0.0;
  int measured_wrist_consecutive_wbc_failures = 0;
  if (compliance_params.use_measured_wrist_state) {
    std::cout << "CRG: measured WORLD wrist translation feedback; "
              << "nominal wrists calibrated once at activation and follow the gait plan; "
              << "WBC tracks full-wrist acceleration (no residual-arm PD)." << std::endl;
    compliance_test_metadata += "crg_state_source=measured_wrist_translation\n"
        "hand_wbc_task=full_wrist_world_acceleration\n"
        "hand_position_log_frame=absolute_world\n"
        "crg_nominal_reference=activation_wrists_follow_planned_com_and_torso\n";
  }
  
  walking_manager.init(robot_state, armatures);
  if (enable_any_gait_test) {
    auto gait_parameters = gait_mapping_parameters;
    gait_parameters.enabled = true;
    walking_manager.setInteractionGuidedGaitParameters(gait_parameters);
  }
  if (enable_prescribed_gait_velocity_test) {
    walking_manager.setPrescribedPlanarGaitCommand(
        Eigen::Vector3d(prescribed_gait_vx_mps, 0.0, 0.0));
    std::cout
        << "Phase-1 prescribed gait enabled: vx="
        << prescribed_gait_vx_mps
        << " m/s, translation_steps=1"
        << ", lateral/yaw disabled, one-shot plan."
        << std::endl;
  } else if (enable_crg_guided_gait_test) {
    std::cout
        << "Long CRG gait source enabled: "
        << "filtered pre-allocation hand translation, "
        << "deadband=" << gait_mapping_parameters.common_motion_deadband_m
        << " m, Kp=" << gait_mapping_parameters.common_motion_kp_per_sec
        << " 1/s, dwell="
        << gait_mapping_parameters.interaction_activation_dwell_msec
        << " ms, rolling 3-step bounded horizon, "
        << "maximum executed steps="
        << gait_mapping_parameters.maximum_continuous_translation_steps
        << ", "
        << "maximum step="
        << gait_mapping_parameters.maximum_step_length_m
        << " m, maximum vx="
        << gait_mapping_parameters.maximum_forward_velocity_mps
        << " m/s, "
        << "step change <= "
        << gait_mapping_parameters.maximum_step_length_change_m
        << " m per landing, SS/DS="
        << gait_mapping_parameters.single_support_duration_msec << "/"
        << gait_mapping_parameters.double_support_duration_msec
        << " ms, stopping="
        << gait_mapping_parameters.stopping_duration_msec << " ms. "
        << "Thresholded yaw="
        << (enable_thresholded_yaw_gait_test ? "enabled" : "disabled");
    if (enable_thresholded_yaw_gait_test) {
      std::cout
          << " (moment enter/exit="
          << gait_mapping_parameters.yaw_gate
                 .activation_moment_threshold_nm
          << "/"
          << gait_mapping_parameters.yaw_gate
                 .deactivation_moment_threshold_nm
          << " N*m, yaw-error deadband="
          << gait_mapping_parameters.yaw_gate
                 .yaw_error_deadband_rad
          << " rad, total yaw <= "
          << gait_mapping_parameters.maximum_cumulative_yaw_rad
          << " rad)";
    }
    std::cout
        << ". "
        << "CRG[k] is consumed by WalkingManager[k+1]; existing WBC "
        << "compliance/known-wrench interfaces are active without changing "
        << "the WBC solver."
        << std::endl;
  } else if (enable_hand_displacement_gait_test) {
    labrob::InteractionGuidedFootstepAdjuster::HandInteractionInput
        gait_interaction_input;
    gait_interaction_input.enabled = true;
    gait_interaction_input.valid = true;
    gait_interaction_input.left_displacement_world_m =
        Eigen::Vector3d(gait_left_hand_dx_m, 0.0, 0.0);
    gait_interaction_input.right_displacement_world_m =
        Eigen::Vector3d(gait_right_hand_dx_m, 0.0, 0.0);
    walking_manager.setHandGaitInteractionInput(
        gait_interaction_input);
    std::cout
        << "Phase-2 prescribed hand interaction enabled: "
        << "left_dx=" << gait_left_hand_dx_m
        << " m, right_dx=" << gait_right_hand_dx_m
        << " m, frame=LOCAL_WORLD_ALIGNED, dwell=0.25 s, translation-only "
        << "one-shot plan; differential/yaw output is diagnostic."
        << std::endl;
  }
  const int wbc_num_joints = walking_manager.getRobotModel().nv - 6;
  if (wbc_num_joints != G1_NUM_MOTOR) {
    std::cerr << "WBC model joint count mismatch: expected " << G1_NUM_MOTOR
              << ", got " << wbc_num_joints
              << ". Check the reduced URDF joint lock list." << std::endl;
    return -1;
  }
  estimate_force.initialize(walking_manager.getRobotModel());
  const int left_wrist_body_id = mj_name2id(mj_model_ptr, mjOBJ_BODY, "left_wrist_yaw_link");
  const int right_wrist_body_id = mj_name2id(mj_model_ptr, mjOBJ_BODY, "right_wrist_yaw_link");
  if (enable_crg_guided_gait_test &&
      (left_wrist_body_id < 0 || right_wrist_body_id < 0)) {
    std::cerr
        << "--gait-from-crg requires both MuJoCo wrist bodies for the "
        << "bimanual geometry." << std::endl;
    return -1;
  }
  if (!use_segmented_fx_profile &&
      !use_collaborative_transport_force_profile &&
      (enable_external_left_force_test ||
       enable_external_left_torque_test)) {
    std::cout << "External MuJoCo wrench test enabled on left wrist: F = ["
              << external_left_fx_newton << ", "
              << external_left_fy_newton << ", "
              << external_left_fz_newton << "] N, Tau = ["
              << external_left_tx_newton_meter << ", "
              << external_left_ty_newton_meter << ", "
              << external_left_tz_newton_meter << "] N*m" << std::endl;
    if (left_wrist_body_id < 0) {
      std::cout << "Warning: left_wrist_yaw_link body not found, external wrench will be ignored." << std::endl;
    }
  }
  if (!use_segmented_fx_profile &&
      !use_collaborative_transport_force_profile &&
      (enable_external_right_force_test ||
       enable_external_right_torque_test)) {
    std::cout << "External MuJoCo wrench test enabled on right wrist: F = ["
              << external_right_fx_newton << ", "
              << external_right_fy_newton << ", "
              << external_right_fz_newton << "] N, Tau = ["
              << external_right_tx_newton_meter << ", "
              << external_right_ty_newton_meter << ", "
              << external_right_tz_newton_meter << "] N*m" << std::endl;
    if (right_wrist_body_id < 0) {
      std::cout << "Warning: right_wrist_yaw_link body not found, external wrench will be ignored." << std::endl;
    }
  }
  if (use_segmented_fx_profile) {
    std::cout
        << "Piecewise-constant bimanual world-x force profile enabled ("
        << external_fx_segments.size() << " segments):" << std::endl;
    double segment_start_sec = external_force_start_sec;
    for (std::size_t index = 0;
         index < external_fx_segments.size();
         ++index) {
      const auto& segment = external_fx_segments[index];
      const double segment_end_sec =
          segment_start_sec + segment.duration_sec;
      std::cout
          << "  segment " << index << ": [" << segment_start_sec
          << ", " << segment_end_sec << ") s, left/right fx=["
          << segment.left_fx_newton << ", "
          << segment.right_fx_newton << "] N" << std::endl;
      segment_start_sec = segment_end_sec;
    }
  }
  if (use_collaborative_transport_force_profile) {
    std::cout
        << "C2-continuous collaborative-transport force profile enabled: "
        << "left=right, nominal="
        << collaborative_transport_force_parameters.mean_force_newton
        << " N, high/low=["
        << collaborative_transport_force_parameters.mean_force_newton +
               collaborative_transport_force_parameters
                   .variation_amplitude_newton
        << ", "
        << collaborative_transport_force_parameters.mean_force_newton -
               collaborative_transport_force_parameters
                   .variation_amplitude_newton
        << "] N, internal phases finish at "
        << collaborative_transport_force_profile
               .minimumProfileDurationSec()
        << " s; configured range=["
        << collaborative_transport_force_profile
               .unconstrainedMinimumForceNewtons()
        << ", "
        << collaborative_transport_force_profile
               .unconstrainedMaximumForceNewtons()
        << "] N." << std::endl;
  }
  if (enable_external_left_force_test || enable_external_right_force_test ||
      enable_external_left_torque_test || enable_external_right_torque_test) {
    std::cout << "External force window: start=" << external_force_start_sec
              << " s, duration=" << external_force_duration_sec << " s" << std::endl;
    std::cout << "External force ramp: " << external_force_ramp_sec << " s" << std::endl;
  }

  labrob::MujocoUI* mujoco_ui = nullptr;
  if (!use_mujoco_step) {
    mujoco_ui = labrob::MujocoUI::getInstance(mj_model_ptr, mj_data_ptr);
    mujoco_ui->setRobotOpacity(robot_opacity);
  }

  static int framerate = 60.0;

  ChannelPublisherPtr<LowCmd_> lowcmd_publisher;
  ChannelSubscriberPtr<LowState_> lowstate_subscriber;
  ChannelSubscriberPtr<IMUState_> imutorso_subscriber;
  std::shared_ptr<MotionSwitcherClient> msc;
  bool sdk_lowstate_stream_enabled = false;

  if(useRobot) {
    std::cout << "Using robot with network interface: " << netInterface << std::endl;
    ChannelFactory::Instance()->Init(0, netInterface);
    std::cout << "ChannelFactory initialized with interface: " << netInterface << std::endl;

    msc.reset(new MotionSwitcherClient());
    msc->SetTimeout(5.0f);
    msc->Init();

    while(queryMotionStatus(msc)){
      std::cout << "try to deactivate the motion control - related service" << std::endl;
      int32_t ret = msc->ReleaseMode();
      if (ret == 0) {
        std::cout << "Motion control service deactivated successfully." << std::endl;
      } else {
        std::cerr << "Failed to deactivate motion control service, retrying..." << std::endl;
        sleep(5);
      }
    }

    lowcmd_publisher.reset(new ChannelPublisher<LowCmd_>(HG_CMD_TOPIC));
    lowcmd_publisher->InitChannel();
    lowstate_subscriber.reset(new ChannelSubscriber<LowState_>(HG_STATE_TOPIC));
    lowstate_subscriber->InitChannel(std::bind(&LowStateHandler, std::placeholders::_1), 1);
    imutorso_subscriber.reset(new ChannelSubscriber<IMUState_>(HG_IMU_TORSO));
    imutorso_subscriber->InitChannel(std::bind(&imuTorsoHandler, std::placeholders::_1), 1);
    sdk_lowstate_stream_enabled = true;
  } else {
    if (!sdkInterface.empty()) {
      std::cout << "[INFO] Running in simulation mode with SDK interface: " << sdkInterface << std::endl;
      ChannelFactory::Instance()->Init(0, sdkInterface);
      lowstate_subscriber.reset(new ChannelSubscriber<LowState_>(HG_STATE_TOPIC));
      lowstate_subscriber->InitChannel(std::bind(&LowStateHandler, std::placeholders::_1), 1);
      imutorso_subscriber.reset(new ChannelSubscriber<IMUState_>(HG_IMU_TORSO));
      imutorso_subscriber->InitChannel(std::bind(&imuTorsoHandler, std::placeholders::_1), 1);
      sdk_lowstate_stream_enabled = true;
    } else {
      std::cout << "[INFO] Running in simulation-only mode without SDK interface: "
                << "pass --sdk-interface <iface> to capture LowState tau_est logs." << std::endl;
    }
  }

  auto next_tick = std::chrono::steady_clock::now();

  // robot_state = walking_manager.getNewRobotState(robot_state);
  // StandStillInfinete(robot_state, mj_model_ptr, mj_data_ptr);

  bool stop_requested = false;
  bool experiment_failed = false;

  // Simulation loop:
  while ((mujoco_ui == nullptr || !mujoco_ui->windowShouldClose()) &&
         !stop_requested) {

    mjtNum simstart = mj_data_ptr->time;
    while( mj_data_ptr->time - simstart < 1.0/framerate && !stop_requested ) {

      auto start_sleep = std::chrono::steady_clock::now();

      Eigen::VectorXd actual_output = Eigen::VectorXd::Zero(3 + G1_NUM_MOTOR + 3 + G1_NUM_MOTOR + 6 + 6);
      MotorState measured_motor_state;
      bool has_measured_motor_state = false;

      // If SDK lowstate is available, use it for measured joint states/torques.
      if (sdk_lowstate_stream_enabled) {

        if (useRobot && gamepad_.Y.pressed) {
          std::cout << "[GAMEPAD] Y pressed -> Deactivating motors..." << std::endl;
          signalHandler(SIGINT);
        }

        if (useRobot && gamepad_.X.on_press && isEKFactive) {
          isCoMLoopClosed = !isCoMLoopClosed;
          // isTotalBodyLoopClosed = !isTotalBodyLoopClosed;
          startTimeCoMCL = 1000 * mj_data_ptr->time;
          // startTimeTotalBodyCL = 1000 * mj_data_ptr->time;
          if(isCoMLoopClosed)
            std::cout << "[GAMEPAD] X pressed -> Closed loop activated." << std::endl;
          else
            std::cout << "[GAMEPAD] X pressed -> Closed loop deactivated." << std::endl;
        }

        if (useRobot && gamepad_.B.on_press) {
          switchWalkingState = true;
          std::cout << "[GAMEPAD] B pressed -> Walking state switched." << std::endl;
        }

        if (useRobot && gamepad_.A.on_press) {
          if(oneTimepress){
            std::cout << "[GAMEPAD] A pressed -> Starting IMU calibration routine..." << std::endl;
            isIMUcalibrating = true;
            oneTimepress = false;
            startTimeIMUcalibrating = 1000 * mj_data_ptr->time;
          }
          else{
            if(isCoMLoopClosed == true && isEKFactive == true){
              isTotalBodyLoopClosed = !isTotalBodyLoopClosed;
              if(isTotalBodyLoopClosed)
                std::cout << "[GAMEPAD] A pressed -> Total Body closed loop activated." << std::endl;
              else
                std::cout << "[GAMEPAD] A pressed -> Total Body closed loop deactivated." << std::endl;
            }
          }
        }

        std::lock_guard<std::mutex> lock(stateMutex);

        // save in actual_output: 1) imu orientation in quaternions, 2) joint positions, 3) imu angular velocity 4) joint velocities 5) imu accelerometer
        actual_output.head<3>() = labrob::rotVecFromQuaternion(Eigen::Quaterniond(
          imu_state_data.quaternion[0],
          imu_state_data.quaternion[1],
          imu_state_data.quaternion[2],
          imu_state_data.quaternion[3]
        ));
        for (int i = 0; i < G1_NUM_MOTOR; ++i) {
          actual_output[3 + i] = motor_state_data.q[i];
          actual_output[3 + G1_NUM_MOTOR + 3 + i] = motor_state_data.dq[i];
        }
        measured_motor_state = motor_state_data;
        has_measured_motor_state = has_lowstate_data;
        actual_output[3 + G1_NUM_MOTOR] = imu_state_data.omega[0];
        actual_output[3 + G1_NUM_MOTOR + 1] = imu_state_data.omega[1];
        actual_output[3 + G1_NUM_MOTOR + 2] = imu_state_data.omega[2];
        // actual_output[3 + 3 + 2 * G1_NUM_MOTOR] = imu_state_data.accelerometer[0];
        // actual_output[3 + 3 + 2 * G1_NUM_MOTOR + 1] = imu_state_data.accelerometer[1];
        // actual_output[3 + 3 + 2 * G1_NUM_MOTOR + 2] = imu_state_data.accelerometer[2];

        imu_accelerometer = Eigen::Vector3d(
          imu_state_data.accelerometer[0],
          imu_state_data.accelerometer[1],
          imu_state_data.accelerometer[2]
        );

      } else {
        actual_output.head<3>() = labrob::rotVecFromQuaternion(robot_state.orientation);
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          std::string joint_name = std::string(mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id));
          const int qpos_adr = mj_model_ptr->jnt_qposadr[joint_id];
          const int dof_adr = mj_model_ptr->jnt_dofadr[joint_id];
          const int idx = getControlledJointIndex(joint_name);
          if (idx < 0) {
            continue;
          }

          actual_output[3 + idx] = mj_data_ptr->qpos[qpos_adr];
          actual_output[3 + G1_NUM_MOTOR + 3 + idx] = mj_data_ptr->qvel[dof_adr];
          measured_motor_state.q[idx] = static_cast<float>(mj_data_ptr->qpos[qpos_adr]);
          measured_motor_state.dq[idx] = static_cast<float>(mj_data_ptr->qvel[dof_adr]);
          measured_motor_state.ddq[idx] = static_cast<float>(mj_data_ptr->qacc[dof_adr]);
          measured_motor_state.tau_est[idx] = static_cast<float>(
              mj_data_ptr->qfrc_actuator[dof_adr]
          );
        }

        has_measured_motor_state = true;
        motor_state_data = measured_motor_state;
        actual_output[3 + G1_NUM_MOTOR] = robot_state.angular_velocity.x();
        actual_output[3 + G1_NUM_MOTOR + 1] = robot_state.angular_velocity.y();
        actual_output[3 + G1_NUM_MOTOR + 2] = robot_state.angular_velocity.z();
        imu_accelerometer = Eigen::Vector3d::Zero();
      }

      // std::cout << imu_state_data.rpy[0] << " " << imu_state_data.rpy[1] << " " << imu_state_data.rpy[2] << std::endl;
      // Update walking manager:
      labrob::JointCommand joint_command;
      // #pragma omp parallel sections num_threads(2)
      // {
      //   #pragma omp section
      //   {
      //     walking_manager.update(robot_state, joint_command, actual_output);
      //   }
      //   #pragma omp section
      //   {
      //   }
      // } // end of parallel sections

      if (enable_joint_pd_hold_test) {
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          const int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          const char* joint_name_cstr = mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id);
          if (joint_name_cstr == nullptr) {
            continue;
          }
          const std::string joint_name(joint_name_cstr);
          if (getControlledJointIndex(joint_name) < 0) {
            continue;
          }
          const int qpos_adr = mj_model_ptr->jnt_qposadr[joint_id];
          const int dof_adr = mj_model_ptr->jnt_dofadr[joint_id];
          const double q_target = initial_joint_targets[joint_name];

          double kp_hold = 80.0;
          double kd_hold = 5.0;
          if (joint_name.find("_knee_joint") != std::string::npos) {
            kp_hold = 120.0;
            kd_hold = 7.0;
          } else if (joint_name.find("_ankle_") != std::string::npos) {
            kp_hold = 60.0;
            kd_hold = 4.0;
          } else if (joint_name.find("waist_") != std::string::npos) {
            kp_hold = 40.0;
            kd_hold = 3.0;
          } else if (joint_name.find("_shoulder_") != std::string::npos ||
                     joint_name.find("_elbow_joint") != std::string::npos ||
                     joint_name.find("_wrist_") != std::string::npos) {
            kp_hold = 20.0;
            kd_hold = 1.5;
          }

          const double tau_hold =
              kp_hold * (q_target - mj_data_ptr->qpos[qpos_adr]) -
              kd_hold * mj_data_ptr->qvel[dof_adr];
          joint_command[joint_name] = clampJointTorque(joint_name, tau_hold, 1.0);
        }
      } else {
        walking_manager.update(robot_state, joint_command, actual_output);
      }

      if (has_measured_motor_state) {
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          std::string joint_name = std::string(mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id));
          auto it = joint_name_to_index.find(joint_name);
          if (it == joint_name_to_index.end()) {
            continue;
          }
          const int idx = it->second;
          if (idx < 0 || idx >= G1_NUM_MOTOR) {
            continue;
          }
          // robot_state.joint_state[joint_name].eff = measured_motor_state.tau_est[idx];
        }
      }

        mju_zero(mj_data_ptr->qfrc_applied, mj_model_ptr->nv);
        mju_zero(mj_data_ptr->xfrc_applied, 6 * mj_model_ptr->nbody);

        const double force_window_start = external_force_start_sec;
        const double force_window_end = external_force_start_sec + external_force_duration_sec;
        constexpr double force_window_time_tolerance_sec = 1.0e-12;
        const int64_t current_force_tick = std::llround(
            mj_data_ptr->time / gait_profile_tick_sec);
        const bool external_force_active =
          enable_crg_guided_gait_test
              ? (current_force_tick >= external_force_start_tick &&
                 current_force_tick < external_force_end_tick)
              : ((mj_data_ptr->time >=
                  force_window_start - force_window_time_tolerance_sec) &&
                 (mj_data_ptr->time <
                  force_window_end - force_window_time_tolerance_sec));

        int external_force_segment_index = -1;
        double external_force_target_left_fx = 0.0;
        double external_force_target_right_fx = 0.0;
        double external_force_target_left_fy = 0.0;
        double external_force_target_left_fz = 0.0;
        double external_force_target_right_fy = 0.0;
        double external_force_target_right_fz = 0.0;
        double external_force_target_left_tx = 0.0;
        double external_force_target_left_ty = 0.0;
        double external_force_target_left_tz = 0.0;
        double external_force_target_right_tx = 0.0;
        double external_force_target_right_ty = 0.0;
        double external_force_target_right_tz = 0.0;
        if (external_force_active) {
          external_force_target_left_fx = external_left_fx_newton;
          external_force_target_right_fx = external_right_fx_newton;
          external_force_target_left_fy = external_left_fy_newton;
          external_force_target_left_fz = external_left_fz_newton;
          external_force_target_right_fy = external_right_fy_newton;
          external_force_target_right_fz = external_right_fz_newton;
          external_force_target_left_tx =
              external_left_tx_newton_meter;
          external_force_target_left_ty =
              external_left_ty_newton_meter;
          external_force_target_left_tz =
              external_left_tz_newton_meter;
          external_force_target_right_tx =
              external_right_tx_newton_meter;
          external_force_target_right_ty =
              external_right_ty_newton_meter;
          external_force_target_right_tz =
              external_right_tz_newton_meter;

          if (use_collaborative_transport_force_profile) {
            const double profile_elapsed_sec =
                enable_crg_guided_gait_test
                    ? static_cast<double>(
                          current_force_tick -
                          external_force_start_tick) *
                          gait_profile_tick_sec
                    : mj_data_ptr->time - force_window_start;
            const auto collaborative_sample =
                collaborative_transport_force_profile.evaluate(
                    profile_elapsed_sec);
            external_force_segment_index =
                collaborative_sample.phase_index;
            external_force_target_left_fx =
                collaborative_sample.left_fx_newton;
            external_force_target_right_fx =
                collaborative_sample.right_fx_newton;
          } else if (use_segmented_fx_profile) {
            if (enable_crg_guided_gait_test) {
              const int64_t profile_elapsed_tick =
                  current_force_tick - external_force_start_tick;
              for (std::size_t index = 0;
                   index < external_fx_segments.size();
                   ++index) {
                if (profile_elapsed_tick <
                        external_fx_segment_end_offset_ticks[index] ||
                    index + 1 == external_fx_segments.size()) {
                  external_force_segment_index =
                      static_cast<int>(index);
                  external_force_target_left_fx =
                      external_fx_segments[index].left_fx_newton;
                  external_force_target_right_fx =
                      external_fx_segments[index].right_fx_newton;
                  break;
                }
              }
            } else {
              const double profile_elapsed_sec =
                  mj_data_ptr->time - force_window_start;
              double segment_end_offset_sec = 0.0;
              for (std::size_t index = 0;
                   index < external_fx_segments.size();
                   ++index) {
                segment_end_offset_sec +=
                    external_fx_segments[index].duration_sec;
                if (profile_elapsed_sec <
                        segment_end_offset_sec -
                            force_window_time_tolerance_sec ||
                    index + 1 == external_fx_segments.size()) {
                  external_force_segment_index =
                      static_cast<int>(index);
                  external_force_target_left_fx =
                      external_fx_segments[index].left_fx_newton;
                  external_force_target_right_fx =
                      external_fx_segments[index].right_fx_newton;
                  break;
                }
              }
            }
          } else {
            external_force_segment_index = 0;
          }
        }

        double external_force_scale = 0.0;
        if (external_force_active) {
          if (external_force_ramp_sec > 0.0) {
            const double elapsed =
                enable_crg_guided_gait_test
                    ? static_cast<double>(
                          current_force_tick -
                          external_force_start_tick) *
                          gait_profile_tick_sec
                    : mj_data_ptr->time - force_window_start;
            const double remaining =
                enable_crg_guided_gait_test
                    ? static_cast<double>(
                          external_force_end_tick -
                          current_force_tick) *
                          gait_profile_tick_sec
                    : force_window_end - mj_data_ptr->time;
            const double ramp_up = std::min(1.0, elapsed / external_force_ramp_sec);
            const double ramp_down = std::min(1.0, remaining / external_force_ramp_sec);
            external_force_scale = std::clamp(std::min(ramp_up, ramp_down), 0.0, 1.0);
          } else {
            external_force_scale = 1.0;
          }
        }

        const double applied_left_fx =
            external_force_target_left_fx * external_force_scale;
        const double applied_left_fy =
            external_force_target_left_fy * external_force_scale;
        const double applied_left_fz =
            external_force_target_left_fz * external_force_scale;
        const double applied_right_fx =
            external_force_target_right_fx * external_force_scale;
        const double applied_right_fy =
            external_force_target_right_fy * external_force_scale;
        const double applied_right_fz =
            external_force_target_right_fz * external_force_scale;
        const double applied_left_tx =
            external_force_target_left_tx * external_force_scale;
        const double applied_left_ty =
            external_force_target_left_ty * external_force_scale;
        const double applied_left_tz =
            external_force_target_left_tz * external_force_scale;
        const double applied_right_tx =
            external_force_target_right_tx * external_force_scale;
        const double applied_right_ty =
            external_force_target_right_ty * external_force_scale;
        const double applied_right_tz =
            external_force_target_right_tz * external_force_scale;

        const bool left_wrench_enabled = (enable_external_left_force_test || enable_external_left_torque_test);
        const bool right_wrench_enabled = (enable_external_right_force_test || enable_external_right_torque_test);

        if (external_force_active &&
          ((left_wrench_enabled && left_wrist_body_id >= 0) ||
           (right_wrench_enabled && right_wrist_body_id >= 0))) {
        if (left_wrench_enabled && left_wrist_body_id >= 0) {
          const mjtNum force_world_left[3] = {
            static_cast<mjtNum>(applied_left_fx),
            static_cast<mjtNum>(applied_left_fy),
            static_cast<mjtNum>(applied_left_fz)
          };
          const mjtNum torque_world_left[3] = {
            static_cast<mjtNum>(applied_left_tx),
            static_cast<mjtNum>(applied_left_ty),
            static_cast<mjtNum>(applied_left_tz)
          };
          mj_data_ptr->xfrc_applied[6 * left_wrist_body_id + 0] = force_world_left[0];
          mj_data_ptr->xfrc_applied[6 * left_wrist_body_id + 1] = force_world_left[1];
          mj_data_ptr->xfrc_applied[6 * left_wrist_body_id + 2] = force_world_left[2];
          mj_data_ptr->xfrc_applied[6 * left_wrist_body_id + 3] = torque_world_left[0];
          mj_data_ptr->xfrc_applied[6 * left_wrist_body_id + 4] = torque_world_left[1];
          mj_data_ptr->xfrc_applied[6 * left_wrist_body_id + 5] = torque_world_left[2];
        }

        if (right_wrench_enabled && right_wrist_body_id >= 0) {
          const mjtNum force_world_right[3] = {
            static_cast<mjtNum>(applied_right_fx),
            static_cast<mjtNum>(applied_right_fy),
            static_cast<mjtNum>(applied_right_fz)
          };
          const mjtNum torque_world_right[3] = {
            static_cast<mjtNum>(applied_right_tx),
            static_cast<mjtNum>(applied_right_ty),
            static_cast<mjtNum>(applied_right_tz)
          };
          mj_data_ptr->xfrc_applied[6 * right_wrist_body_id + 0] = force_world_right[0];
          mj_data_ptr->xfrc_applied[6 * right_wrist_body_id + 1] = force_world_right[1];
          mj_data_ptr->xfrc_applied[6 * right_wrist_body_id + 2] = force_world_right[2];
          mj_data_ptr->xfrc_applied[6 * right_wrist_body_id + 3] = torque_world_right[0];
          mj_data_ptr->xfrc_applied[6 * right_wrist_body_id + 4] = torque_world_right[1];
          mj_data_ptr->xfrc_applied[6 * right_wrist_body_id + 5] = torque_world_right[2];
        }
      }

      mjtNum left_force_point_world[3] = {0.0, 0.0, 0.0};
      mjtNum left_force_world[3] = {0.0, 0.0, 0.0};
      mjtNum left_torque_world[3] = {0.0, 0.0, 0.0};
      bool left_force_enabled = false;
      if ((enable_external_left_force_test || enable_external_left_torque_test) && left_wrist_body_id >= 0 && external_force_active) {
        left_force_point_world[0] = mj_data_ptr->xipos[3 * left_wrist_body_id + 0];
        left_force_point_world[1] = mj_data_ptr->xipos[3 * left_wrist_body_id + 1];
        left_force_point_world[2] = mj_data_ptr->xipos[3 * left_wrist_body_id + 2];
        left_force_world[0] = static_cast<mjtNum>(applied_left_fx);
        left_force_world[1] = static_cast<mjtNum>(applied_left_fy);
        left_force_world[2] = static_cast<mjtNum>(applied_left_fz);
        left_torque_world[0] = static_cast<mjtNum>(applied_left_tx);
        left_torque_world[1] = static_cast<mjtNum>(applied_left_ty);
        left_torque_world[2] = static_cast<mjtNum>(applied_left_tz);
        left_force_enabled = true;
      }

      mjtNum right_force_point_world[3] = {0.0, 0.0, 0.0};
      mjtNum right_force_world[3] = {0.0, 0.0, 0.0};
      mjtNum right_torque_world[3] = {0.0, 0.0, 0.0};
      bool right_force_enabled = false;
      if ((enable_external_right_force_test || enable_external_right_torque_test) && right_wrist_body_id >= 0 && external_force_active) {
        right_force_point_world[0] = mj_data_ptr->xipos[3 * right_wrist_body_id + 0];
        right_force_point_world[1] = mj_data_ptr->xipos[3 * right_wrist_body_id + 1];
        right_force_point_world[2] = mj_data_ptr->xipos[3 * right_wrist_body_id + 2];
        right_force_world[0] = static_cast<mjtNum>(applied_right_fx);
        right_force_world[1] = static_cast<mjtNum>(applied_right_fy);
        right_force_world[2] = static_cast<mjtNum>(applied_right_fz);
        right_torque_world[0] = static_cast<mjtNum>(applied_right_tx);
        right_torque_world[1] = static_cast<mjtNum>(applied_right_ty);
        right_torque_world[2] = static_cast<mjtNum>(applied_right_tz);
        right_force_enabled = true;
      }

      if (mujoco_ui != nullptr) {
        mujoco_ui->setExternalWristWrenches(
            left_force_point_world,
            left_force_world,
            left_torque_world,
            left_force_enabled,
            right_force_point_world,
            right_force_world,
            right_torque_world,
            right_force_enabled
        );
      }



      Eigen::Vector3d left_force_gt = Eigen::Vector3d::Zero();
      Eigen::Vector3d right_force_gt = Eigen::Vector3d::Zero();
      Eigen::Vector3d left_torque_gt = Eigen::Vector3d::Zero();
      Eigen::Vector3d right_torque_gt = Eigen::Vector3d::Zero();
      if (external_force_active) {
        if (enable_external_left_force_test && left_wrist_body_id >= 0) {
          left_force_gt.x() = applied_left_fx;
          left_force_gt.y() = applied_left_fy;
          left_force_gt.z() = applied_left_fz;
        }
        if (enable_external_right_force_test && right_wrist_body_id >= 0) {
          right_force_gt.x() = applied_right_fx;
          right_force_gt.y() = applied_right_fy;
          right_force_gt.z() = applied_right_fz;
        }
        if (enable_external_left_torque_test && left_wrist_body_id >= 0) {
          left_torque_gt.x() = applied_left_tx;
          left_torque_gt.y() = applied_left_ty;
          left_torque_gt.z() = applied_left_tz;
        }
        if (enable_external_right_torque_test && right_wrist_body_id >= 0) {
          right_torque_gt.x() = applied_right_tx;
          right_torque_gt.y() = applied_right_ty;
          right_torque_gt.z() = applied_right_tz;
        }
        // MuJoCo applies xfrc_applied at the body COM (xipos). Convert its
        // torque to the wrist body-frame origin used by the Pinocchio force
        // estimator before logging the ground-truth wrench.
        if (left_wrist_body_id >= 0) {
          const Eigen::Vector3d p_com(
              mj_data_ptr->xipos[3 * left_wrist_body_id + 0],
              mj_data_ptr->xipos[3 * left_wrist_body_id + 1],
              mj_data_ptr->xipos[3 * left_wrist_body_id + 2]);
          const Eigen::Vector3d p_origin(
              mj_data_ptr->xpos[3 * left_wrist_body_id + 0],
              mj_data_ptr->xpos[3 * left_wrist_body_id + 1],
              mj_data_ptr->xpos[3 * left_wrist_body_id + 2]);
          left_torque_gt += (p_com - p_origin).cross(left_force_gt);
        }
        if (right_wrist_body_id >= 0) {
          const Eigen::Vector3d p_com(
              mj_data_ptr->xipos[3 * right_wrist_body_id + 0],
              mj_data_ptr->xipos[3 * right_wrist_body_id + 1],
              mj_data_ptr->xipos[3 * right_wrist_body_id + 2]);
          const Eigen::Vector3d p_origin(
              mj_data_ptr->xpos[3 * right_wrist_body_id + 0],
              mj_data_ptr->xpos[3 * right_wrist_body_id + 1],
              mj_data_ptr->xpos[3 * right_wrist_body_id + 2]);
          right_torque_gt += (p_com - p_origin).cross(right_force_gt);
        }
      }
      wrist_force_time_log.push_back(mj_data_ptr->time);
      external_force_segment_index_log.push_back(
          external_force_segment_index);
      external_force_target_left_fx_log.push_back(
          external_force_target_left_fx);
      external_force_target_right_fx_log.push_back(
          external_force_target_right_fx);
      external_force_envelope_scale_log.push_back(
          external_force_scale);
      left_wrist_force_gt_log.push_back(left_force_gt);
      right_wrist_force_gt_log.push_back(right_force_gt);
      left_wrist_torque_gt_log.push_back(left_torque_gt);
      right_wrist_torque_gt_log.push_back(right_torque_gt);
        left_wrist_force_point_log.emplace_back(
          left_force_point_world[0],
          left_force_point_world[1],
          left_force_point_world[2]
        );
        right_wrist_force_point_log.emplace_back(
          right_force_point_world[0],
          right_force_point_world[1],
          right_force_point_world[2]
        );
        left_wrist_force_enabled_log.push_back(left_force_enabled ? 1 : 0);
        right_wrist_force_enabled_log.push_back(right_force_enabled ? 1 : 0);

      if (enable_waist_yaw_sine_test) {
        const double test_end = waist_yaw_test_start_sec + waist_yaw_test_duration_sec;
        if (mj_data_ptr->time >= waist_yaw_test_start_sec && mj_data_ptr->time <= test_end) {
          const double t = mj_data_ptr->time - waist_yaw_test_start_sec;
          const double two_pi = 6.28318530717958647692;
          const double tau_test = waist_yaw_test_amp_nm * std::sin(two_pi * waist_yaw_test_freq_hz * t);
          const double tau_cmd = std::clamp(
              tau_test,
              -waist_yaw_test_max_tau_nm,
              waist_yaw_test_max_tau_nm
          );
          joint_command["waist_yaw_joint"] = tau_cmd;
        }
      }


      if (true){
        auto start_integration = std::chrono::steady_clock::now();
        mj_step1(mj_model_ptr, mj_data_ptr);
  
        double max_abs_controlled_ctrl = 0.0;
        double max_abs_raw_controlled_ctrl = 0.0;
        double max_abs_hand_hold_ctrl = 0.0;
        int nonzero_controlled_ctrl_count = 0;
        int nonzero_hand_hold_ctrl_count = 0;
        int saturated_controlled_ctrl_count = 0;
        double waist_yaw_ctrl_diag = 0.0;
        double waist_roll_ctrl_diag = 0.0;
        double waist_pitch_ctrl_diag = 0.0;
        std::string max_raw_controlled_joint = "NA";
        const double hand_hold_kp = 8.0;
        const double hand_hold_kd = 0.35;
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          const char* joint_name_cstr = mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id);
          if (joint_name_cstr == nullptr) {
            mj_data_ptr->ctrl[i] = 0.0;
            continue;
          }
          std::string joint_name = std::string(joint_name_cstr);
          const int controlled_idx = getControlledJointIndex(joint_name);
          double tau_cmd = 0.0;
          double tau_cmd_raw = 0.0;
          if (controlled_idx >= 0) {
            tau_cmd_raw = joint_command[joint_name];
            tau_cmd = clampJointTorque(joint_name, tau_cmd_raw, mujoco_torque_limit_scale);
          } else {
            auto fixed_hand_it = fixed_hand_joint_targets.find(joint_name);
            if (fixed_hand_it != fixed_hand_joint_targets.end()) {
              const int qpos_adr = mj_model_ptr->jnt_qposadr[joint_id];
              const int dof_adr = mj_model_ptr->jnt_dofadr[joint_id];
              tau_cmd = hand_hold_kp * (fixed_hand_it->second - mj_data_ptr->qpos[qpos_adr])
                        - hand_hold_kd * mj_data_ptr->qvel[dof_adr];
              tau_cmd = clampJointTorque(joint_name, tau_cmd, 1.0);
              const double abs_tau = std::abs(tau_cmd);
              max_abs_hand_hold_ctrl = std::max(max_abs_hand_hold_ctrl, abs_tau);
              if (abs_tau > 1e-6) {
                ++nonzero_hand_hold_ctrl_count;
              }
            }
          }
          mj_data_ptr->ctrl[i] = tau_cmd;

          if (controlled_idx >= 0) {
            const double abs_raw_tau = std::abs(tau_cmd_raw);
            const double abs_tau = std::abs(tau_cmd);
            if (abs_raw_tau > max_abs_raw_controlled_ctrl) {
              max_abs_raw_controlled_ctrl = abs_raw_tau;
              max_raw_controlled_joint = joint_name;
            }
            if (std::abs(tau_cmd_raw - tau_cmd) > 1e-9) {
              ++saturated_controlled_ctrl_count;
            }
            max_abs_controlled_ctrl = std::max(max_abs_controlled_ctrl, abs_tau);
            if (abs_tau > 1e-6) {
              ++nonzero_controlled_ctrl_count;
            }
            if (joint_name == "waist_yaw_joint") {
              waist_yaw_ctrl_diag = tau_cmd;
            } else if (joint_name == "waist_roll_joint") {
              waist_roll_ctrl_diag = tau_cmd;
            } else if (joint_name == "waist_pitch_joint") {
              waist_pitch_ctrl_diag = tau_cmd;
            }
          }
        }
        if (last_ctrl_diag_time < 0.0 || (mj_data_ptr->time - last_ctrl_diag_time) >= 1.0) {
          last_ctrl_diag_time = mj_data_ptr->time;
          std::cout << "[ctrl-diag] t=" << mj_data_ptr->time
                    << " nonzero_controlled=" << nonzero_controlled_ctrl_count
                    << "/" << G1_NUM_MOTOR
                    << " max_abs_ctrl=" << max_abs_controlled_ctrl
                    << " max_abs_raw_ctrl=" << max_abs_raw_controlled_ctrl
                    << " max_raw_joint=" << max_raw_controlled_joint
                    << " saturated=" << saturated_controlled_ctrl_count
                    << " waist_ctrl=[" << waist_yaw_ctrl_diag
                    << ", " << waist_roll_ctrl_diag
                    << ", " << waist_pitch_ctrl_diag << "]"
                    << " hand_hold_nonzero=" << nonzero_hand_hold_ctrl_count
                    << "/" << fixed_hand_joint_targets.size()
                    << " hand_hold_max_abs=" << max_abs_hand_hold_ctrl
                    << std::endl;
        }
  
        mj_step2(mj_model_ptr, mj_data_ptr);

        // MuJoCo does not necessarily advance time after reporting a bad
        // acceleration. Stop the headless experiment explicitly so that an
        // unstable run cannot spin forever and --auto-save-logs still works.
        bool invalid_simulation_state = !std::isfinite(mj_data_ptr->time);
        for (int i = 0; i < mj_model_ptr->nq && !invalid_simulation_state; ++i) {
          invalid_simulation_state = !std::isfinite(mj_data_ptr->qpos[i]);
        }
        for (int i = 0; i < mj_model_ptr->nv && !invalid_simulation_state; ++i) {
          invalid_simulation_state =
              !std::isfinite(mj_data_ptr->qvel[i]) ||
              !std::isfinite(mj_data_ptr->qacc[i]) ||
              std::abs(mj_data_ptr->qvel[i]) > 1.0e6 ||
              std::abs(mj_data_ptr->qacc[i]) > 1.0e8;
        }
        if (invalid_simulation_state) {
          std::cerr << "Stopping simulation because MuJoCo produced a "
                    << "non-finite or unbounded state at t="
                    << mj_data_ptr->time << " s." << std::endl;
          stop_requested = true;
          experiment_failed = true;
          break;
        }

        auto end_integration = std::chrono::steady_clock::now();
        auto integration_duration = end_integration - start_integration;
        if(integration_duration > std::chrono::milliseconds(1))
          std::cout << "Warning: integration took too long: " << std::chrono::duration_cast<std::chrono::microseconds>(integration_duration).count() << " us" << std::endl;
        robot_state = robot_state_from_mujoco(mj_model_ptr, mj_data_ptr);
        if (last_runtime_stance_diag_time < 0.0 ||
            (mj_data_ptr->time - last_runtime_stance_diag_time) >= 1.0) {
          last_runtime_stance_diag_time = mj_data_ptr->time;
          printRuntimeStanceDiagnostics(mj_model_ptr, mj_data_ptr);
        }

      }else{
        auto start_integration = std::chrono::steady_clock::now();

        robot_state = walking_manager.getNewRobotState(robot_state);
      //   // update mujoco state with robot_state
        mj_data_ptr->qpos[0] = robot_state.position.x();
        mj_data_ptr->qpos[1] = robot_state.position.y();
        mj_data_ptr->qpos[2] = robot_state.position.z();
        mj_data_ptr->qpos[3] = robot_state.orientation.w();
        mj_data_ptr->qpos[4] = robot_state.orientation.x();
        mj_data_ptr->qpos[5] = robot_state.orientation.y();
        mj_data_ptr->qpos[6] = robot_state.orientation.z();
        //rotate the linear velocity from world to body frame
        Eigen::Vector3d lin_vel_body = robot_state.orientation.toRotationMatrix() * robot_state.linear_velocity;
        mj_data_ptr->qvel[0] = lin_vel_body.x();
        mj_data_ptr->qvel[1] = lin_vel_body.y();
        mj_data_ptr->qvel[2] = lin_vel_body.z();
        mj_data_ptr->qvel[3] = robot_state.angular_velocity.x();
        mj_data_ptr->qvel[4] = robot_state.angular_velocity.y();
        mj_data_ptr->qvel[5] = robot_state.angular_velocity.z();
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          std::string joint_name = std::string(mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id));
          mj_data_ptr->qpos[mj_model_ptr->jnt_qposadr[joint_id]] = robot_state.joint_state[joint_name].pos;
          mj_data_ptr->qvel[mj_model_ptr->jnt_dofadr[joint_id]] = robot_state.joint_state[joint_name].vel;
        }
      }

      if (waist_yaw_joint_id >= 0 && waist_yaw_actuator_idx >= 0 &&
          (last_waist_diag_time < 0.0 || (mj_data_ptr->time - last_waist_diag_time) >= 1.0)) {
        last_waist_diag_time = mj_data_ptr->time;
        double waist_tau_wbc = 0.0;
        bool waist_tau_wbc_available = false;
        try {
          const auto& joint_command_const = static_cast<const labrob::JointCommand&>(joint_command);
          waist_tau_wbc = joint_command_const["waist_yaw_joint"];
          waist_tau_wbc_available = true;
        } catch (const std::exception&) {
          waist_tau_wbc_available = false;
        }

        const double waist_q = (waist_yaw_qpos_adr >= 0) ? mj_data_ptr->qpos[waist_yaw_qpos_adr] : 0.0;
        const double waist_dq = (waist_yaw_dof_adr >= 0) ? mj_data_ptr->qvel[waist_yaw_dof_adr] : 0.0;
        const double waist_tau_actuator = (waist_yaw_dof_adr >= 0) ? mj_data_ptr->qfrc_actuator[waist_yaw_dof_adr] : 0.0;
        const double waist_ctrl = mj_data_ptr->ctrl[waist_yaw_actuator_idx];

        std::cout << "[waist-diag] t=" << mj_data_ptr->time
                  << " q=" << waist_q
                  << " dq=" << waist_dq
                  << " ctrl=" << waist_ctrl
                  << " tau_act=" << waist_tau_actuator;
        if (waist_tau_wbc_available) {
          std::cout << " tau_wbc=" << waist_tau_wbc;
        } else {
          std::cout << " tau_wbc=NA";
        }
        std::cout << std::endl;
      }
      //Run Dynamics Mujoco:
      //mj_step(mj_model_ptr, mj_data_ptr);

      //robot_state = robot_state_from_mujoco(mj_model_ptr, mj_data_ptr);

      if (!sdk_lowstate_stream_enabled) {
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          std::string joint_name = std::string(mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id));
          auto it = joint_name_to_index.find(joint_name);
          if (it == joint_name_to_index.end()) {
            continue;
          }
          const int idx = it->second;
          if (idx < 0 || idx >= G1_NUM_MOTOR) {
            continue;
          }

          const int qpos_adr = mj_model_ptr->jnt_qposadr[joint_id];
          const int dof_adr = mj_model_ptr->jnt_dofadr[joint_id];
          measured_motor_state.q[idx] = static_cast<float>(mj_data_ptr->qpos[qpos_adr]);
          measured_motor_state.dq[idx] = static_cast<float>(mj_data_ptr->qvel[dof_adr]);
          measured_motor_state.ddq[idx] = static_cast<float>(mj_data_ptr->qacc[dof_adr]);
          measured_motor_state.tau_est[idx] = static_cast<float>(
              mj_data_ptr->qfrc_actuator[dof_adr] //关节力矩，随控制输入变化
              //mj_data_ptr->qfrc_applied[dof_adr] //外力力矩投影变化
              //mj_data_ptr->qfrc_constraint[dof_adr] //约束力矩，通常在有接触时非零
              //mj_data_ptr->qfrc_passive[dof_adr] //被动力矩，通常与速度相关，如摩擦力矩
          );
        }
        has_measured_motor_state = true;
        motor_state_data = measured_motor_state;
      }

		      wrist_force_measurement_time_log.push_back(mj_data_ptr->time);
		      estimate_force.update(robot_state);
	      left_wrist_wrench_log.push_back(estimate_force.getLeftWristWrench());
	      right_wrist_wrench_log.push_back(estimate_force.getRightWristWrench());
	      left_wrist_wrench_filtered_log.push_back(estimate_force.getLeftWristWrenchFiltered());
	      right_wrist_wrench_filtered_log.push_back(estimate_force.getRightWristWrenchFiltered());

	      {
	        labrob::ComplianceReferenceGenerator::Input compliance_input;
	        const double current_time = mj_data_ptr->time;
	        if (previous_compliance_time < 0.0) {
	          const auto controller_frequency = walking_manager.get_controller_frequency();
	          compliance_input.dt = (controller_frequency > 0)
	              ? 1.0 / static_cast<double>(controller_frequency)
	              : 0.002;
	        } else {
	          compliance_input.dt = std::max(1e-6, current_time - previous_compliance_time);
	        }
	        previous_compliance_time = current_time;

	        ComplianceVector6d torso_numeric_wrench_left = ComplianceVector6d::Zero();
	        ComplianceVector6d torso_numeric_wrench_right = ComplianceVector6d::Zero();
	        ComplianceVector6d torso_numeric_manual_delta_left = ComplianceVector6d::Zero();
	        ComplianceVector6d torso_numeric_manual_delta_right = ComplianceVector6d::Zero();
	        ComplianceMatrix6x3d torso_numeric_Ab_left =
	            ComplianceMatrix6x3d::Zero();
	        ComplianceMatrix6x3d torso_numeric_Ab_right =
	            ComplianceMatrix6x3d::Zero();
	        bool torso_numeric_Ab_valid = false;

	        if (enable_torso_compliance_numeric_test) {
	          if (!enable_torso_compliance_zero_input_test) {
	            if (enable_torso_compliance_wbc_test) {
	              // In this controlled MuJoCo experiment xfrc_applied is the
	              // ideal interaction-wrench measurement. Keeping the inverse-
	              // dynamics estimate outside this feedback loop isolates the
	              // CRG/WBC behavior requested by the experiment.
	              torso_numeric_wrench_left.head<3>() = left_force_gt;
	              torso_numeric_wrench_left.tail<3>() = left_torque_gt;
	              torso_numeric_wrench_right.head<3>() = right_force_gt;
	              torso_numeric_wrench_right.tail<3>() = right_torque_gt;
	            } else {
	              const Eigen::VectorXd& left_wrench_filtered =
	                  estimate_force.getLeftWristWrenchFiltered();
	              const Eigen::VectorXd& right_wrench_filtered =
	                  estimate_force.getRightWristWrenchFiltered();
	              if (left_wrench_filtered.size() >= 6) {
	                torso_numeric_wrench_left = left_wrench_filtered.head<6>();
	              }
	              if (right_wrench_filtered.size() >= 6) {
	                torso_numeric_wrench_right = right_wrench_filtered.head<6>();
	              }
	            }

	            torso_numeric_manual_delta_left = computeQuasiStaticComplianceDelta(
	                torso_numeric_wrench_left,
	                compliance_params.Ka_left,
	                compliance_params.S_left);
	            torso_numeric_manual_delta_right = computeQuasiStaticComplianceDelta(
	                torso_numeric_wrench_right,
	                compliance_params.Ka_right,
	                compliance_params.S_right);
	          }

	          // The log-only numeric diagnostic retains the quasi-static manual
	          // input. The WBC test closes dynamics on measured wrist errors.
	          compliance_input.use_manual_delta_xc =
	              !enable_torso_compliance_wbc_test;
	          compliance_input.manual_delta_xc_left = torso_numeric_manual_delta_left;
	          compliance_input.manual_delta_xc_right = torso_numeric_manual_delta_right;
	          torso_numeric_Ab_valid = computeTorsoToWristMaps(
	              walking_manager.getRobotModel(),
	              robot_state,
	              torso_numeric_Ab_left,
	              torso_numeric_Ab_right,
	              &compliance_input.left_wrist.actual,
	              &compliance_input.right_wrist.actual);
	          compliance_input.use_explicit_Ab = torso_numeric_Ab_valid;
	          compliance_input.Ab_left = torso_numeric_Ab_left;
	          compliance_input.Ab_right = torso_numeric_Ab_right;
	          if (!torso_numeric_Ab_valid) {
	            std::cerr << "Stopping torso-compliance experiment: failed to "
	                      << "compute the Eq. (11) torso-to-wrist maps."
	                      << std::endl;
	            walking_manager.clearTorsoComplianceReference();
	            walking_manager.clearHandComplianceReferences();
	            walking_manager.clearInteractionWrenches();
	            experiment_failed = true;
	            stop_requested = true;
	          }
	          compliance_input.wrench_left = torso_numeric_wrench_left;
	          compliance_input.wrench_right = torso_numeric_wrench_right;
	        } else {
	          compliance_input.wrench_left = estimate_force.getLeftWristWrenchFiltered();
	          compliance_input.wrench_right = estimate_force.getRightWristWrenchFiltered();
	        }

	        bool wbc_compliance_active = true;
	        if (enable_torso_compliance_wbc_test) {
	          wbc_compliance_active =
	              torso_numeric_Ab_valid &&
	              current_time >= external_force_start_sec;
	          if (!wbc_compliance_active) {
	            // Track the no-contact estimator offset before the prescribed
	            // force window, then freeze it as w_ref from Eq. (4).
	            constexpr double reference_update_gain = 0.01;
	            if (!compliance_wrench_reference_initialized) {
	              compliance_wrench_reference_left = torso_numeric_wrench_left;
	              compliance_wrench_reference_right = torso_numeric_wrench_right;
	              compliance_wrench_reference_initialized = true;
	            } else {
	              compliance_wrench_reference_left =
	                  (1.0 - reference_update_gain) *
	                      compliance_wrench_reference_left +
	                  reference_update_gain * torso_numeric_wrench_left;
	              compliance_wrench_reference_right =
	                  (1.0 - reference_update_gain) *
	                      compliance_wrench_reference_right +
	                  reference_update_gain * torso_numeric_wrench_right;
	            }
	          } else if (!compliance_wrench_reference_frozen) {
	            compliance_wrench_reference_frozen = true;
	            compliance_reference_generator.reset();
	            std::cout << "CRG wrench reference frozen at t=" << current_time
	                      << " s: left=["
	                      << compliance_wrench_reference_left.transpose()
	                      << "], right=["
	                      << compliance_wrench_reference_right.transpose()
	                      << "]" << std::endl;
	          }
	          compliance_input.wrench_left_ref =
	              compliance_wrench_reference_left;
	          compliance_input.wrench_right_ref =
	              compliance_wrench_reference_right;
	        } else {
	          compliance_input.wrench_left_ref.setZero();
	          compliance_input.wrench_right_ref.setZero();
	        }

	        if (compliance_params.use_measured_wrist_state && wbc_compliance_active) {
	          // The simulation state is sampled after physics; the plan was
	          // computed before that step. Advance it by one controller sample.
	          const auto nominal_body = walking_manager.getNominalBodyMotion().advanced(
	              compliance_input.dt);
	          if (nominal_body.valid && torso_numeric_Ab_valid) {
	            if (!measured_wrist_reference_initialized) {
	              left_nominal_wrist_lever = nominal_body.rotation.transpose() *
	                  (compliance_input.left_wrist.actual.position - nominal_body.origin.position);
	              right_nominal_wrist_lever = nominal_body.rotation.transpose() *
	                  (compliance_input.right_wrist.actual.position - nominal_body.origin.position);
	              measured_wrist_reference_initialized = true;
	            }
	            compliance_input.left_wrist.nominal = nominal_body.wrist(left_nominal_wrist_lever);
	            compliance_input.right_wrist.nominal = nominal_body.wrist(right_nominal_wrist_lever);
	            compliance_input.measured_wrist_state_valid = true;
	          }
	        }
	        const auto compliance_output = compliance_reference_generator.update(compliance_input);
	        if (compliance_params.use_measured_wrist_state && wbc_compliance_active) {
	          measured_wrist_consecutive_wbc_failures = walking_manager.getWBCSolverStatus() == 0
	              ? 0 : measured_wrist_consecutive_wbc_failures + 1;
	          const double actual_error = std::max(
	              (compliance_input.left_wrist.actual.position - compliance_input.left_wrist.nominal.position).norm(),
	              (compliance_input.right_wrist.actual.position - compliance_input.right_wrist.nominal.position).norm());
	          // Experiment guard, not a hardware safety certificate. A fallen
	          // finite-state simulation must not be reported as a passing run.
	          if (!compliance_output.valid || actual_error > 0.15 ||
	              measured_wrist_consecutive_wbc_failures >= 20) {
	            std::cerr << "Stopping measured-wrist compliance: "
	                      << compliance_reference_generator.getDebugInfo().qpStatus()
	                      << ", wrist_error_m=" << actual_error
	                      << ", consecutive_wbc_failures=" << measured_wrist_consecutive_wbc_failures << std::endl;
	            walking_manager.clearTorsoComplianceReference();
	            walking_manager.clearHandComplianceReferences();
	            walking_manager.clearInteractionWrenches();
	            experiment_failed = true;
	            stop_requested = true;
	          } else {
	            Eigen::Matrix<double, 37, 1> row;
	            row << current_time,
	                compliance_input.left_wrist.actual.position, compliance_input.left_wrist.actual.velocity,
	                compliance_input.left_wrist.nominal.position, compliance_input.left_wrist.nominal.velocity,
	                compliance_input.left_wrist.nominal.acceleration, compliance_output.left_wrist_acceleration_world,
	                compliance_input.right_wrist.actual.position, compliance_input.right_wrist.actual.velocity,
	                compliance_input.right_wrist.nominal.position, compliance_input.right_wrist.nominal.velocity,
	                compliance_input.right_wrist.nominal.acceleration, compliance_output.right_wrist_acceleration_world;
	            measured_wrist_admittance_log.push_back(row);
	            measured_wrist_peak_error = std::max({measured_wrist_peak_error,
	                (compliance_input.left_wrist.actual.position - compliance_input.left_wrist.nominal.position).norm(),
	                (compliance_input.right_wrist.actual.position - compliance_input.right_wrist.nominal.position).norm()});
	            measured_wrist_peak_acceleration = std::max({measured_wrist_peak_acceleration,
	                compliance_output.delta_ddxc_left.head<3>().cwiseAbs().maxCoeff(),
	                compliance_output.delta_ddxc_right.head<3>().cwiseAbs().maxCoeff()});
	          }
	        }

	        compliance_time_log.push_back(current_time);
	        compliance_delta_x_left_log.push_back(compliance_output.delta_xc_left);
	        compliance_delta_x_right_log.push_back(compliance_output.delta_xc_right);
	        compliance_delta_dx_left_log.push_back(compliance_output.delta_dxc_left);
	        compliance_delta_dx_right_log.push_back(compliance_output.delta_dxc_right);
	        compliance_delta_ddx_left_log.push_back(compliance_output.delta_ddxc_left);
	        compliance_delta_ddx_right_log.push_back(compliance_output.delta_ddxc_right);

	        if (enable_crg_guided_gait_test) {
	          const bool gait_source_ready =
	              !stop_requested &&
	              external_force_active &&
	              (!enable_torso_compliance_wbc_test ||
	               (wbc_compliance_active &&
	                compliance_wrench_reference_frozen));
	          const bool gait_input_valid =
	              gait_source_ready && compliance_output.valid;

	          crg_gait_input_time_log.push_back(current_time);
	          crg_gait_input_valid_log.push_back(
	              gait_input_valid ? 1 : 0);
	          crg_gait_delta_xc_left_filtered_log.push_back(
	              compliance_output.delta_xc_left_filtered);
	          crg_gait_delta_xc_right_filtered_log.push_back(
	              compliance_output.delta_xc_right_filtered);

	          if (gait_input_valid) {
	            labrob::InteractionGuidedFootstepAdjuster::
	                HandInteractionInput gait_interaction_input;
	            gait_interaction_input.enabled = true;
	            gait_interaction_input.valid = true;
	            gait_interaction_input.left_displacement_world_m =
	                compliance_output.delta_xc_left_filtered.head<3>();
	            gait_interaction_input.right_displacement_world_m =
	                compliance_output.delta_xc_right_filtered.head<3>();
	            gait_interaction_input.use_explicit_hand_positions = true;
	            gait_interaction_input.left_hand_position_world_m =
	                Eigen::Vector3d(
	                    mj_data_ptr->xpos[3 * left_wrist_body_id + 0],
	                    mj_data_ptr->xpos[3 * left_wrist_body_id + 1],
	                    mj_data_ptr->xpos[3 * left_wrist_body_id + 2]);
	            gait_interaction_input.right_hand_position_world_m =
	                Eigen::Vector3d(
	                    mj_data_ptr->xpos[3 * right_wrist_body_id + 0],
	                    mj_data_ptr->xpos[3 * right_wrist_body_id + 1],
	                    mj_data_ptr->xpos[3 * right_wrist_body_id + 2]);
	            if (enable_thresholded_yaw_gait_test) {
	              const Eigen::Vector3d left_force_point(
	                  left_force_point_world[0],
	                  left_force_point_world[1],
	                  left_force_point_world[2]);
	              const Eigen::Vector3d right_force_point(
	                  right_force_point_world[0],
	                  right_force_point_world[1],
	                  right_force_point_world[2]);
	              const Eigen::Vector3d hand_midpoint =
	                  0.5 * (
	                      left_force_point +
	                      right_force_point);
	              const Eigen::Vector3d pair_moment =
	                  (left_force_point - hand_midpoint)
	                      .cross(left_force_gt) +
	                  (right_force_point - hand_midpoint)
	                      .cross(right_force_gt);
	              gait_interaction_input.use_pair_yaw_moment =
	                  true;
	              gait_interaction_input.pair_yaw_moment_nm =
	                  pair_moment.z();
	            }
	            walking_manager.setHandGaitInteractionInput(
	                gait_interaction_input);
		          } else if (!gait_source_ready) {
		            // Never retain a stale valid CRG sample across a failed update.
		            walking_manager.clearHandGaitInteractionInput();
		          } else {
		            // Keep a bad CRG sample distinct from a confirmed force
		            // release. Motion is cancelled, but a transient failure must
		            // not rearm a held interaction after its step safety limit.
		            labrob::InteractionGuidedFootstepAdjuster::
		                HandInteractionInput invalid_gait_interaction_input;
		            invalid_gait_interaction_input.enabled = true;
		            invalid_gait_interaction_input.valid = false;
		            walking_manager.setHandGaitInteractionInput(
		                invalid_gait_interaction_input);
		          }
	        }

	        if (enable_torso_compliance_numeric_test) {
	          compliance_torso_time_log.push_back(current_time);
	          compliance_torso_wrench_left_log.push_back(torso_numeric_wrench_left);
	          compliance_torso_wrench_right_log.push_back(torso_numeric_wrench_right);
	          compliance_torso_manual_delta_xc_left_log.push_back(torso_numeric_manual_delta_left);
	          compliance_torso_manual_delta_xc_right_log.push_back(torso_numeric_manual_delta_right);
	          compliance_torso_delta_xc_left_log.push_back(compliance_output.delta_xc_left);
	          compliance_torso_delta_xc_right_log.push_back(compliance_output.delta_xc_right);
	          compliance_torso_delta_xc_left_filtered_log.push_back(compliance_output.delta_xc_left_filtered);
	          compliance_torso_delta_xc_right_filtered_log.push_back(compliance_output.delta_xc_right_filtered);
	          compliance_torso_delta_xb_log.push_back(compliance_output.delta_xb);
	          compliance_torso_delta_xb_filtered_log.push_back(compliance_output.delta_xb_filtered);
	          compliance_torso_delta_xb_final_log.push_back(compliance_output.delta_xb_final);
	          compliance_torso_delta_dxb_log.push_back(compliance_output.delta_dxb);
	          compliance_torso_delta_x_left_arm_log.push_back(compliance_output.delta_x_left_arm);
	          compliance_torso_delta_x_right_arm_log.push_back(compliance_output.delta_x_right_arm);
	          compliance_torso_delta_dx_left_arm_log.push_back(compliance_output.delta_dx_left_arm);
	          compliance_torso_delta_dx_right_arm_log.push_back(compliance_output.delta_dx_right_arm);
	          compliance_torso_qp_solved_log.push_back(compliance_output.qp_solved ? 1 : 0);
	          compliance_torso_Ab_left_log.push_back(torso_numeric_Ab_left);
	          compliance_torso_Ab_right_log.push_back(torso_numeric_Ab_right);
	          compliance_torso_Ab_valid_log.push_back(torso_numeric_Ab_valid ? 1 : 0);

	          if (enable_torso_compliance_wbc_test) {
	            if (!wbc_compliance_active || stop_requested) {
	              walking_manager.clearTorsoComplianceReference();
	              walking_manager.clearHandComplianceReferences();
	              walking_manager.clearInteractionWrenches();
	            } else if (wbc_use_interaction_wrench) {
	              // Eq. (3) needs the external wrench acting on the robot. In
	              // simulation this quantity is known exactly. Feeding the
	              // inverse-dynamics EstimateForce output back into the same
	              // WBC creates a non-physical algebraic loop (and amplifies
	              // model/acceleration error), so retain that estimate for logs
	              // and use the applied MuJoCo wrench in both CRG and WBC here.
	              ComplianceVector6d left_wbc_interaction_wrench =
	                  ComplianceVector6d::Zero();
	              ComplianceVector6d right_wbc_interaction_wrench =
	                  ComplianceVector6d::Zero();
	              left_wbc_interaction_wrench.head<3>() = left_force_gt;
	              left_wbc_interaction_wrench.tail<3>() = left_torque_gt;
	              right_wbc_interaction_wrench.head<3>() = right_force_gt;
	              right_wbc_interaction_wrench.tail<3>() = right_torque_gt;
	              walking_manager.setInteractionWrenches(
	                  left_wbc_interaction_wrench,
	                  right_wbc_interaction_wrench);
	            } else {
	              walking_manager.clearInteractionWrenches();
	            }
	            if (!stop_requested && wbc_compliance_active && compliance_output.valid) {
	              walking_manager.setTorsoComplianceReference(
	                  compliance_output.delta_xb_final.tail<3>(),
	                  compliance_output.delta_dxb.tail<3>(),
	                  compliance_output.delta_ddxb.tail<3>());
	              walking_manager.setMeasuredWristAdmittanceReferences(
	                  compliance_output.x_left_ref_world.head<3>(),
	                  compliance_output.x_right_ref_world.head<3>(),
	                  compliance_output.left_wrist_acceleration_world,
	                  compliance_output.right_wrist_acceleration_world);
	            }
	          }
	        }
	      }
      
      if (has_measured_motor_state) {
        std::vector<mjtNum> qfrc_from_xfrc(mj_model_ptr->nv, 0.0);
        auto accumulate_body_xfrc = [&](int body_id) {
          if (body_id < 0) {
            return;
          }
          const mjtNum force_world[3] = {
            mj_data_ptr->xfrc_applied[6 * body_id + 0],
            mj_data_ptr->xfrc_applied[6 * body_id + 1],
            mj_data_ptr->xfrc_applied[6 * body_id + 2]
          };
          const mjtNum torque_world[3] = {
            mj_data_ptr->xfrc_applied[6 * body_id + 3],
            mj_data_ptr->xfrc_applied[6 * body_id + 4],
            mj_data_ptr->xfrc_applied[6 * body_id + 5]
          };
          const mjtNum point_world[3] = {
            mj_data_ptr->xipos[3 * body_id + 0],
            mj_data_ptr->xipos[3 * body_id + 1],
            mj_data_ptr->xipos[3 * body_id + 2]
          };
          mj_applyFT(
            mj_model_ptr,
            mj_data_ptr,
            force_world,
            torque_world,
            point_world,
            body_id,
            qfrc_from_xfrc.data()
          );
        };
        accumulate_body_xfrc(left_wrist_body_id);
        accumulate_body_xfrc(right_wrist_body_id);

        all_joint_motor_time_log.push_back(mj_data_ptr->time);
        auto append_joint_from_motor = [&](const char* joint_name, std::vector<std::array<float, 5>>& log) {
          auto it = joint_name_to_index.find(joint_name);
          if (it == joint_name_to_index.end()) {
            return;
          }
          const int idx = it->second;
          if (idx < 0 || idx >= G1_NUM_MOTOR) {
            return;
          }

          const int joint_id = mj_name2id(mj_model_ptr, mjOBJ_JOINT, joint_name);
          if (joint_id < 0) {
            return;
          }
          const int dof_adr = mj_model_ptr->jnt_dofadr[joint_id];

          log.push_back({
            measured_motor_state.q[idx],
            measured_motor_state.dq[idx],
            measured_motor_state.ddq[idx],
            measured_motor_state.tau_est[idx],
            static_cast<float>(qfrc_from_xfrc[dof_adr])
          });
        };

        for (const auto& [joint_name, idx] : joint_name_to_index) {
          auto& log = all_joint_motor_log[joint_name];
          append_joint_from_motor(joint_name.c_str(), log);
        }
      }

      if (useRobot) {

        MotorCommand motor_command;
      
        // Impostazioni di base
        motor_command.tau_ff.fill(0.0f);
        motor_command.q_target.fill(0.0f);
        motor_command.dq_target.fill(0.0f);
        motor_command.kp.fill(0.0f);
        motor_command.kd.fill(0.0f);

        // impose kp and kd to increase linearly with time
        if (mj_data_ptr->time < 5.0f) {
          for (int i = 0; i < mj_model_ptr->nu; ++i) {
            const int joint_id = mj_model_ptr->actuator_trnid[i * 2];
            const char* joint_name_cstr = mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id);
            if (joint_name_cstr == nullptr) {
              continue;
            }
            const int robot_idx = getControlledJointIndex(joint_name_cstr);
            if (robot_idx < 0) {
              continue;
            }
            motor_command.kp[robot_idx] = Kp[robot_idx] * (mj_data_ptr->time / 5.0f);
            motor_command.kd[robot_idx] = Kd[robot_idx];
          }
        }
        else{
          motor_command.kp = Kp;
          motor_command.kd = Kd;
        }

        // assegna i valori di controllo per i giunti
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          const int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          const char* joint_name_cstr = mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id);
          if (joint_name_cstr == nullptr) {
            continue;
          }
          std::string joint_name = std::string(joint_name_cstr);
          const int robot_idx = getControlledJointIndex(joint_name);
          if (robot_idx < 0) {
            continue;
          }

          // if the values are too big in module, turn off the robot
          if (std::abs(robot_state.joint_state[joint_name].pos) > 2 || std::abs(robot_state.joint_state[joint_name].vel) > 15 || std::abs(joint_command[joint_name]) > 100.0)  {
            std::cout << "Warning: motor command values too high for joint " << joint_name << ": "
                      << "q_target = " << robot_state.joint_state[joint_name].pos << ", "
                      << "dq_target = " << robot_state.joint_state[joint_name].vel << ", "
                      << "tau_ff = " << joint_command[joint_name] << std::endl;
            std::cout << "Disabling robot for safety." << std::endl;

            signalHandler(SIGINT);
          }else {
            motor_command.q_target[robot_idx] = robot_state.joint_state[joint_name].pos;
            motor_command.dq_target[robot_idx] = robot_state.joint_state[joint_name].vel;
            motor_command.tau_ff[robot_idx] = joint_command[joint_name];
          }
        }
      
        // Costruisci comando DDS
        LowCmd_ dds_low_command;
        dds_low_command.mode_pr() = static_cast<uint8_t>(Mode::PR);
        dds_low_command.mode_machine() = mode_machine_;
      
        for (int i = 0; i < mj_model_ptr->nu; ++i) {
          const int joint_id = mj_model_ptr->actuator_trnid[i * 2];
          const char* joint_name_cstr = mj_id2name(mj_model_ptr, mjOBJ_JOINT, joint_id);
          if (joint_name_cstr == nullptr) {
            continue;
          }
          const int robot_idx = getControlledJointIndex(joint_name_cstr);
          if (robot_idx < 0) {
            continue;
          }
          auto &cmd = dds_low_command.motor_cmd().at(robot_idx);
          cmd.mode() = 1;
          cmd.q()    = motor_command.q_target[robot_idx];
          cmd.dq()   = motor_command.dq_target[robot_idx];
          cmd.tau()  = motor_command.tau_ff[robot_idx];
          cmd.kp()   = motor_command.kp[robot_idx];
          cmd.kd()   = motor_command.kd[robot_idx];
        }
      
        dds_low_command.crc() = Crc32Core((uint32_t*)&dds_low_command, (sizeof(dds_low_command) >> 2) - 1);
        lowcmd_publisher->Write(dds_low_command);
      }

      next_tick += std::chrono::milliseconds(2);

      // Calcola quanto dormire
      auto end_sleep = std::chrono::steady_clock::now();
	      if (!use_mujoco_step &&
	          end_sleep - start_sleep < std::chrono::milliseconds(2)) {
	          std::this_thread::sleep_until(next_tick);
	      }
	      else {
	          // std::cout << "Warning: walking manager update took too long: " << std::chrono::duration_cast<std::chrono::microseconds>(end_sleep - start_sleep).count() << " us" << std::endl;
	          next_tick = end_sleep;
	      }

		      const bool bounded_stop_reached =
		          stop_time_sec > 0.0 &&
		          (enable_crg_guided_gait_test
		               ? std::llround(
		                     mj_data_ptr->time /
		                     gait_profile_tick_sec) >=
		                     stop_time_tick
		               : mj_data_ptr->time >= stop_time_sec);
		      if (bounded_stop_reached) {
		        stop_requested = true;
		      }
	    }

	    if (stop_requested) {
	      break;
	    }

	    if (mujoco_ui != nullptr) {
	      auto start_render =  std::chrono::steady_clock::now();
	      mujoco_ui->render();
	      auto end_render =  std::chrono::steady_clock::now();
	      auto render_duration = end_render - start_render;
	      if(render_duration > std::chrono::milliseconds(5))
	        std::cout << "Warning: rendering took too long: " << std::chrono::duration_cast<std::chrono::microseconds>(render_duration).count() << " us" << std::endl;
	    }

	  }

	  if (compliance_params.use_measured_wrist_state) {
	    std::cout << "Measured-wrist CRG summary: samples=" << measured_wrist_admittance_log.size()
	              << ", peak_error_m=" << measured_wrist_peak_error
	              << ", peak_relative_acceleration_mps2=" << measured_wrist_peak_acceleration
	              << ", failed=" << experiment_failed << std::endl;
	  }
	  if (auto_save_logs) {
	    std::cout << "Auto-saving logs..." << std::endl;
	    walking_manager.saveLogs();
	    saveEstimateForceLogs();
	    std::cout << "Logs saved." << std::endl;
	  }

	  // Free memory (Mujoco):
	  mj_deleteData(mj_data_ptr);
  mj_deleteModel(mj_model_ptr);

  return experiment_failed ? -1 : 0;
}
