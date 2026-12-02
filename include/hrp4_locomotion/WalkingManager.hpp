#ifndef LABROB_WALKING_MANAGER_HPP_
#define LABROB_WALKING_MANAGER_HPP_

#include <cmath>
#include <string>
#include <vector>

// Pinocchio
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

#include <hrp4_locomotion/DiscreteLIPDynamics.hpp>
#include <hrp4_locomotion/ISMPC.hpp>
#include <hrp4_locomotion/InteractionGuidedFootstepAdjuster.hpp>
#include <hrp4_locomotion/JointCommand.hpp>
#include <hrp4_locomotion/JointState.hpp>
#include <hrp4_locomotion/RobotState.hpp>
#include <hrp4_locomotion/WalkingData.hpp>
#include <hrp4_locomotion/WalkingObservation.hpp>
#include <hrp4_locomotion/utils.hpp>
#include <hrp4_locomotion/WholeBodyController.hpp>
#include <hrp4_locomotion/ResidualEstimator.hpp>
#include <hrp4_locomotion/WristAdmittanceState.hpp>

#include <labrob_qpsolvers/qpsolvers.hpp>


namespace labrob {

class WalkingManager {
 public:
  WalkingManager();

  bool init(const labrob::RobotState& initial_robot_state, std::map<std::string, double>& armatures);
  bool init(const labrob::RobotState& initial_robot_state, std::map<std::string, double>& armatures,
            bool prioritize_transport_balance, bool record_diagnostics);

  LIPState updateKF(LIPState filtered, LIPState current, const Eigen::Vector3d &input);

  LIPState updateKF2(LIPState filtered, LIPState current, const Eigen::Vector3d &input);

  RobotState updateEKF(Eigen::VectorXd actual_output);

  RobotState getNewRobotState(RobotState robot_state);

  void saveLogs();

  void update(
      const labrob::RobotState& sim_robot_state,
      labrob::JointCommand& joint_command,
      Eigen::VectorXd actual_output
  );

  void update(const labrob::RobotState& sim_robot_state, labrob::JointCommand& joint_command,
              Eigen::VectorXd actual_output, bool record_diagnostics);

  int64_t get_controller_frequency() const;
  const pinocchio::Model& getRobotModel() const;
  WalkingObservation observation() const;
  const WalkingData& walkingData() const { return walking_data_; }
  void setTorsoComplianceReference(
      const Eigen::Vector3d& rpy_offset,
      const Eigen::Vector3d& angular_velocity,
      const Eigen::Vector3d& angular_acceleration);
  void clearTorsoComplianceReference();
  void setHandComplianceReferences(
      const Eigen::Matrix<double, 6, 1>& left_arm_offset,
      const Eigen::Matrix<double, 6, 1>& right_arm_offset,
      const Eigen::Matrix<double, 6, 1>& left_arm_velocity,
      const Eigen::Matrix<double, 6, 1>& right_arm_velocity,
      const Eigen::Matrix<double, 6, 1>& left_arm_acceleration,
      const Eigen::Matrix<double, 6, 1>& right_arm_acceleration);
  void clearHandComplianceReferences();
  void setMeasuredWristAdmittanceReferences(
      const Eigen::Vector3d& left_position_world,
      const Eigen::Vector3d& right_position_world,
      const Eigen::Vector3d& left_acceleration_world,
      const Eigen::Vector3d& right_acceleration_world);
  const NominalBodyMotion& getNominalBodyMotion() const {
    return nominal_body_motion_;
  }
  int getWBCSolverStatus() const {
    return whole_body_controller_ptr_ ? whole_body_controller_ptr_->getSolverStatus() : -1;
  }
  void setInteractionWrenches(
      const Eigen::Matrix<double, 6, 1>& left_wrench,
      const Eigen::Matrix<double, 6, 1>& right_wrench);
  void clearInteractionWrenches();
  void setInteractionGuidedGaitParameters(
      const InteractionGuidedFootstepAdjuster::Parameters& parameters);
  void setPrescribedPlanarGaitCommand(const Eigen::Vector3d& command);
  void clearPrescribedPlanarGaitCommand();
  void setHandGaitInteractionInput(
      const InteractionGuidedFootstepAdjuster::HandInteractionInput& input);
  void clearHandGaitInteractionInput();

 protected:
  pinocchio::Model robot_model;
  pinocchio::Data sim_robot_data;
  pinocchio::Data fb_robot_data;
  pinocchio::Data predicted_robot_data;
  pinocchio::Data estimated_robot_data;

  Eigen::MatrixXd P_;
  Eigen::MatrixXd Q;
  Eigen::MatrixXd R;
  Eigen::VectorXd x_estimate;
  Eigen::VectorXd y_pred;
  Eigen::VectorXd y_actual;
  Eigen::VectorXd y_estimate;
  Eigen::VectorXd actual_output;
  int n_ekf_output;

  Eigen::VectorXd integrated_state_pos;
  Eigen::VectorXd integrated_state_vel;

  double angle_acc_gravity_sum_;
  int angle_acc_gravity_count_;

  Eigen::Quaterniond rotation_correction;
  Eigen::Vector3d imu_accelerometer_sum_ = Eigen::Vector3d::Zero();
  double imu_accelerometer_count_ = 0;

  int njnt;

  pinocchio::FrameIndex lsole_idx_;
  pinocchio::FrameIndex rsole_idx_;
  pinocchio::FrameIndex torso_idx_;
  pinocchio::FrameIndex imu_idx_;
  int waist_yaw_joint_idx_ = -1;
  int waist_roll_joint_idx_ = -1;
  int waist_pitch_joint_idx_ = -1;

  bool walking_data_initialized_ = false;

  Eigen::VectorXd q_jnt_des_;

  labrob::GaitConfiguration initial_gait_configuration;

  double controller_timestep_msec_;

  labrob::WalkingData walking_data_;
  std::unique_ptr<labrob::ISMPC> ismpc_ptr_;
  std::unique_ptr<labrob::ResidualEstimator> residual_estimator_ptr_;
  labrob::InteractionGuidedFootstepAdjuster
      interaction_guided_footstep_adjuster_;
  int64_t last_interaction_gait_diagnostic_time_msec_ = -1;

  Eigen::VectorXd M_armature_;

  LIPState LipState;
  LIPState kf_LipState;

  RobotState fb_robot_state;

  Eigen::VectorXd estimated_force = Eigen::VectorXd::Zero(6);
  
  Eigen::Matrix3d cov_x, cov_y, cov_z;
  double cov_meas_pos, cov_meas_vel, cov_meas_zmp;
  double cov_mod_pos, cov_mod_vel, cov_mod_zmp;

  std::shared_ptr<WholeBodyController> whole_body_controller_ptr_;

  Eigen::MatrixXd J_imu_est, J_imu_dot_est, J_left_foot_est, J_right_foot_est;

private:

  Eigen::MatrixXd pseudoinverse(const Eigen::MatrixXd& J, double damp=1e-6) const;

  void swingFootTrajectory(
      pinocchio::SE3& swing_foot_pose,
      pinocchio::Motion& swing_foot_velocity,
      pinocchio::Motion& swing_foot_acceleration
  ) const;

  void swingFootTrajectoryBezier(
      pinocchio::SE3& swing_foot_pose,
      pinocchio::Motion& swing_foot_velocity
  ) const;

  int64_t controller_frequency_;
  int64_t t_msec_ = 0;

  std::unique_ptr<labrob::DiscreteLIPDynamics> discrete_lip_dynamics_ptr_;
  std::unique_ptr<labrob::DiscreteLIPDynamics> discrete_lip_dynamics_ptr_mpc_;

  Eigen::Vector3d prev_angular_momentum_ = Eigen::Vector3d::Zero();
  bool use_torso_compliance_reference_ = false;
  Eigen::Vector3d torso_compliance_rpy_offset_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d torso_compliance_angular_velocity_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d torso_compliance_angular_acceleration_ = Eigen::Vector3d::Zero();
  bool use_hand_compliance_reference_ = false;
  bool use_measured_wrist_admittance_ = false;
  NominalBodyMotion nominal_body_motion_;
  Eigen::Matrix<double, 6, 1> left_arm_compliance_offset_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> right_arm_compliance_offset_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> left_arm_compliance_velocity_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> right_arm_compliance_velocity_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> left_arm_compliance_acceleration_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> right_arm_compliance_acceleration_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> left_interaction_wrench_ =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> right_interaction_wrench_ =
      Eigen::Matrix<double, 6, 1>::Zero();

  struct InteractionGaitLogSample {
    int64_t time_msec = 0;
    int walking_state = 0;
    InteractionGuidedFootstepAdjuster::UpdateResult result;
    SE3 actual_left_foot;
    SE3 actual_right_foot;
    SE3 planned_left_foot;
    SE3 planned_right_foot;
    Eigen::Vector3d sim_base_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d sim_com_position = Eigen::Vector3d::Zero();
  };

  Eigen::MatrixXd Kalman_Gain; 

  // Logs
  std::vector<InteractionGaitLogSample> interaction_gait_log_;
  std::vector<Eigen::Vector3d> sim_com_position_log_;
  std::vector<Eigen::Vector3d> sim_com_velocity_log_;
  std::vector<Eigen::Vector3d> sim_zmp_position_log_;

  std::vector<Eigen::Vector3d> fb_com_position_log_;
  std::vector<Eigen::Vector3d> fb_com_velocity_log_;
  std::vector<Eigen::Vector3d> fb_zmp_position_log_;

  std::vector<Eigen::Vector3d> kf_com_position_log_;
  std::vector<Eigen::Vector3d> kf_com_velocity_log_;
  std::vector<Eigen::Vector3d> kf_zmp_position_log_;

  std::vector<Eigen::Vector3d> des_com_position_log_;
  std::vector<Eigen::Vector3d> des_com_velocity_log_;
  std::vector<Eigen::Vector3d> des_zmp_position_log_;

  std::vector<Eigen::Vector3d> ef_zmp_position_log_;


  std::vector<Eigen::Vector3d> p_lsole_sim_log_;
  std::vector<Eigen::Vector3d> p_rsole_sim_log_;
  std::vector<Eigen::Vector3d> v_lsole_sim_log_;
  std::vector<Eigen::Vector3d> v_rsole_sim_log_;
  std::vector<Eigen::Vector3d> p_lsole_fb_log_;
  std::vector<Eigen::Vector3d> p_rsole_fb_log_;
  std::vector<Eigen::Vector3d> v_lsole_fb_log_;
  std::vector<Eigen::Vector3d> v_rsole_fb_log_;
  std::vector<Eigen::Vector3d> p_lsole_des_log_;
  std::vector<Eigen::Vector3d> p_rsole_des_log_;
  std::vector<Eigen::Vector3d> v_lsole_des_log_;
  std::vector<Eigen::Vector3d> v_rsole_des_log_;

  std::vector<Eigen::Vector3d> estimated_force_lsole_log_;
  std::vector<Eigen::Vector3d> estimated_force_rsole_log_;
  
  std::vector<Eigen::Vector3d> angular_momentum_log_;
  std::vector<double> torso_tracking_time_log_;
  std::vector<Eigen::Vector3d> torso_compliance_rpy_offset_log_;
  std::vector<Eigen::Vector3d> torso_nominal_desired_rpy_log_;
  std::vector<Eigen::Vector3d> torso_desired_rpy_log_;
  std::vector<Eigen::Vector3d> torso_current_rpy_log_;
  std::vector<Eigen::Vector3d> torso_tracking_error_log_;
  std::vector<Eigen::Matrix<double, 6, 1>> left_hand_compliance_acc_ref_log_;
  std::vector<Eigen::Matrix<double, 6, 1>> right_hand_compliance_acc_ref_log_;
  std::vector<Eigen::Matrix<double, 6, 1>> left_hand_compliance_acc_achieved_log_;
  std::vector<Eigen::Matrix<double, 6, 1>> right_hand_compliance_acc_achieved_log_;
  std::vector<Eigen::Vector3d> left_hand_compliance_position_ref_log_;
  std::vector<Eigen::Vector3d> right_hand_compliance_position_ref_log_;
  std::vector<Eigen::Vector3d> left_hand_compliance_position_achieved_log_;
  std::vector<Eigen::Vector3d> right_hand_compliance_position_achieved_log_;
  std::vector<int> wbc_solver_status_log_;
  std::vector<double> wbc_equality_residual_log_;
  std::vector<double> wbc_inequality_violation_log_;
  // std::vector<Eigen::VectorXd> fl_log_;
  // std::vector<Eigen::VectorXd> fr_log_;
  std::vector<Eigen::VectorXd> mpc_predictions_log_;
  // ekf state vectors
  std::vector<Eigen::VectorXd> measured_imu_orientation_log_;
  std::vector<Eigen::VectorXd> measured_imu_angular_velocity_log_;
  std::vector<Eigen::VectorXd> measured_imu_accelerometer_log_;
  std::vector<Eigen::VectorXd> measured_joint_position_log_;
  std::vector<Eigen::VectorXd> measured_joint_velocity_log_;

  std::vector<Eigen::VectorXd> ekf_base_position_log_;
  std::vector<Eigen::VectorXd> ekf_base_velocity_log_;
  std::vector<Eigen::VectorXd> ekf_base_orientation_log_;
  std::vector<Eigen::VectorXd> ekf_base_angular_velocity_log_;
  std::vector<Eigen::VectorXd> ekf_joint_position_log_;
  std::vector<Eigen::VectorXd> ekf_joint_velocity_log_;
  // sim state vectors
  std::vector<Eigen::VectorXd> sim_base_position_log_;
  std::vector<Eigen::VectorXd> sim_base_velocity_log_;
  std::vector<Eigen::VectorXd> sim_base_orientation_log_;
  std::vector<Eigen::VectorXd> sim_base_angular_velocity_log_;
  std::vector<Eigen::VectorXd> sim_joint_position_log_;
  std::vector<Eigen::VectorXd> sim_joint_velocity_log_;
  // fb state vectors
  // std::vector<Eigen::VectorXd> estimated_imu_accelerometer_log_;
  // std::vector<Eigen::VectorXd> estimated_imu_angular_velocity_log_;
  // std::vector<Eigen::VectorXd> estimated_imu_orientation_log_;

  std::vector<Eigen::VectorXd> input_torque_log_;

  std::vector<Eigen::MatrixXd> kalman_gain_log_;

  //execution time logs
  std::vector<long long> execution_time_wbc_log_;
  std::vector<long long> execution_time_mpc_log_;
  std::vector<long long> execution_time_ekf_log_;
  std::vector<long long> execution_time_kf_log_;
  std::vector<long long> execution_time_update_log_;

}; // end class WalkingManager

} // end namespace labrob

#endif // LABROB_WALKING_MANAGER_HPP_
