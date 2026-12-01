#ifndef LABROB_WALKING_MANAGER_HPP_
#define LABROB_WALKING_MANAGER_HPP_

#include <cmath>
#include <string>
#include <vector>

// Pinocchio
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

#include <DiscreteLIPDynamics.hpp>
#include <ISMPC.hpp>
#include <Stabilizer.hpp>
#include <ZMPDistributor.hpp>
#include <JointCommand.hpp>
#include <RobotState.hpp>
#include <WalkingData.hpp>
#include <Logger.hpp>
#include <utils.hpp>
#include <WholeBodyController.hpp>
#include <WristForceEstimator.hpp>
#include <FootstepPlannerCoop.hpp>
#include <HandAdmittanceController.hpp>
#include <RemoteCommand.hpp>

#include <QpSolver.hpp>
#include <globals.h>


namespace labrob {

class WalkingManager {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  WalkingManager();

  bool init(const labrob::RobotState& initial_robot_state, std::map<std::string, double> &armatures);


  void setReactiveStanding(bool r) { reactive_standing_ = r;};
  // Stored so that it survives a re-init() (the LIP model is rebuilt there),
  // and forwarded to the current model if it already exists.
  void setLipType(labrob::LIP_TYPE t) {
    lip_type_ = t;
    if (discrete_lip_dynamics_ptr_) discrete_lip_dynamics_ptr_->set_type(t);
  };
  void setPlannerMode(labrob::PLANNER_MODE m) { planner_mode_ = m; };
  labrob::PLANNER_MODE getPlannerMode() const { return planner_mode_; };
  // Comando di velocità (frame F) usato in PLANNER_MODE::REMOTE_CONTROL.
  // Può essere aggiornato a ogni tick: il planner lo campiona allo switch del piede.
  void setRemoteCommand(double vx, double vy, double omega) {
    remote_cmd_.vx = vx;
    remote_cmd_.vy = vy;
    remote_cmd_.omega = omega;
  };
  // Come sopra, a partire dai tasti premuti (saturato ai limiti del planner).
  // Call after init() (the planner is created there)
  void setRemoteKeyboard(const labrob::KeyboardInput& k) {
    remote_cmd_ = labrob::keyboardToCommand(k, coop_planner_ptr_->getRemoteLimits());
  };
  const labrob::FootstepPlannerCoop::RemoteControlInput& getRemoteCommand() const { return remote_cmd_; };
  // Forwards to the coop planner: call after init() (the planner is created there)
  void setVerbosePlan(bool v) { coop_planner_ptr_->setVerbosePlan(v); };

  void setHandForces(
    const Eigen::Vector3d& f_l_W,
    const Eigen::Vector3d& f_r_W
  ) {
    hac_f_l_W = f_l_W;
    hac_f_r_W = f_r_W;
  }

  void saveLogs();

  void update(
      labrob::RobotState& robot_state,
      labrob::JointCommand& joint_command
  );

  int64_t get_controller_frequency() const;

  // Exposes WBC joint+base acceleration for external filters (e.g. JointKF)
  const Eigen::VectorXd& get_wbc_q_ddot() const {
    return whole_body_controller_ptr_->get_q_ddot();
  }

  // Returns {left_in_contact, right_in_contact} based on current walking state
  std::array<bool,2> get_contact() const;

  const pinocchio::Model& get_robot_model() const { return robot_model; }

  // Orientation of the HAC frame F w.r.t. world, cached from the last update()
  const Eigen::Matrix3d& get_R_F_hac() const { return R_F_hac_; }

  // CoM Boost
  double K = 300;
  double Kd = 100;
  Eigen::Vector3d des_acc_com_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_c_ddot_ref = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_c_dot_ref = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_c_ref = Eigen::Vector3d::Zero();

 protected:
  pinocchio::Model robot_model;
  pinocchio::Data robot_data;
  double mass;

  int njnt;

  pinocchio::FrameIndex lsole_idx_;
  pinocchio::FrameIndex rsole_idx_;
  pinocchio::FrameIndex torso_idx_;
  pinocchio::FrameIndex lwrist_idx_;
  pinocchio::FrameIndex rwrist_idx_;
  pinocchio::FrameIndex pelvis_idx_;
  pinocchio::FrameIndex imu_idx_;

  int64_t mpc_prediction_horizon_msec = 1000;
  int64_t mpc_timestep_msec = 50;
  // Aligned to WholeBodyController::Params::foot_length/foot_width
  // (src/WholeBodyController.cpp), itself aligned to the physical sole
  // footprint. Zero margin against the WBC foot rectangle by design here --
  // tighten deliberately if a conservative ZMP margin is needed.
  double foot_constraint_square_length = 0.14; //0.17;
  double foot_constraint_square_width = 0.04; //0.05;

  Eigen::VectorXd q_jnt_des_;

  labrob::GaitConfiguration initial_gait_configuration;

  double controller_timestep_msec_;

  labrob::WalkingData walking_data_;
  std::unique_ptr<labrob::ISMPC> ismpc_ptr_;

  Eigen::VectorXd M_armature_;

  LIPState LipState;
  LIPState kf_LipState;
  LIPState des_LipState;

  

  Eigen::Vector3d p_CoM_init;

  Eigen::Vector3d fixed_com_pos;
  Eigen::Vector3d fixed_com_vel;
  Eigen::Vector3d fixed_zmp_pos;

  double eta2;

  Eigen::VectorXd estimated_force_sole = Eigen::VectorXd::Zero(6);
  Eigen::VectorXd estimated_force_wrist = Eigen::VectorXd::Zero(6);
  Eigen::VectorXd estimated_moment_sole = Eigen::VectorXd::Zero(6);


  std::shared_ptr<WholeBodyController> whole_body_controller_ptr_;
  std::unique_ptr<labrob::WristForceEstimator> wrist_force_estimator_ptr_;

private:

  // ── CoMKF (inlined) ─────────────────────────────────────────────────────
  LIPState com_kf_step(LIPState filtered, LIPState current,
                       const Eigen::Vector3d& input,
                       const double eta);

  Eigen::Matrix3d com_kf_cov_x_ = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d com_kf_cov_y_ = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d com_kf_cov_z_ = Eigen::Matrix3d::Identity();
  // noise parameters (same defaults as CoMKF class)
  static constexpr double kComKfMeasPos = 1.0e1;
  static constexpr double kComKfMeasVel = 1.0e2;
  static constexpr double kComKfMeasZmp = 1.0e03;
  static constexpr double kComKfModPos  = 1.0;
  static constexpr double kComKfModVel  = 1.0;
  static constexpr double kComKfModZmp  = 1.0;
  // ────────────────────────────────────────────────────────────────────────

  Eigen::MatrixXd pseudoinverse(const Eigen::MatrixXd& J, double damp=1e-6) const;

  void swingFootTrajectory(
      pinocchio::SE3& swing_foot_pose,
      pinocchio::Motion& swing_foot_velocity,
      pinocchio::Motion& swing_foot_acceleration
  ) const;

  Eigen::Vector3d p_F_hac_;
  Eigen::Matrix3d R_F_hac_;
  Eigen::Vector3d v_F_hac_;
  Eigen::Vector3d v_lsole_;
  Eigen::Vector3d v_rsole_;
  pinocchio::SE3 T_lsole_;
  pinocchio::SE3 T_rsole_;
  void updateHACLocalFrame();

  // HELPERS //
  // Costruisce l'input del footstep planner in base a planner_mode_
  labrob::FootstepPlannerCoop::PlannerInput makePlannerInput() const;
  // Condizione di avvio della camminata in base a planner_mode_
  bool walkingRequested() const;
  // [REMOTE_CONTROL] Stop request: null command for more than rc_idle_limit_
  // consecutive replans. Call once per replan (support switch).
  bool remoteStopRequested();
  void logOfpSnapshot(
    int64_t t_msec,
    const labrob::FootstepPlannerCoop::QP2DResult& result,
    const Eigen::Vector2d& p0,
    double yaw0
  );
  void frictionConeRatios(
    const Eigen::VectorXd& flr,
    double mu,
    int nc
  );

  int64_t controller_frequency_;
  int64_t t_msec_ = 0;
  int64_t t_obs_msec_ = 0;

  // Model used by both the LIP dynamics and the IS-MPC (selected once here)
  LIP_TYPE lip_type_ = LIP_TYPE::LIP;
  std::unique_ptr<labrob::DiscreteLIPDynamics> discrete_lip_dynamics_ptr_;
  // DCM stabilizer (holds a reference to *discrete_lip_dynamics_ptr_: declared after it)
  std::unique_ptr<labrob::Stabilizer> stabilizer_ptr_;
  // ZMP reference actually used for com.acc (MPC ZMP + stabilizer correction
  // when the stabilizer is applied, plain MPC ZMP otherwise). Logged every tick.
  Eigen::Vector3d stab_zmp_ref_ = Eigen::Vector3d::Zero();
  // Contact wrench distributor: stab_zmp_ref_ -> foot wrench references for the WBC
  std::unique_ptr<labrob::ZMPDistributor> zmp_distributor_ptr_;
  bool use_zmp_distributor_ = true; // false: no wrench tracking term in the WBC
  std::unique_ptr<labrob::HandAdmittanceController> hac_ptr_;


    // Private members online planner
  std::unique_ptr<labrob::FootstepPlannerCoop> coop_planner_ptr_;
  labrob::PLANNER_MODE planner_mode_ = labrob::PLANNER_MODE::COOPERATIVE;
  labrob::FootstepPlannerCoop::RemoteControlInput remote_cmd_;
  int rc_idle_counter_ = 0;   // consecutive replans with a null remote command
  int rc_idle_limit_   = 2;   // stop when rc_idle_counter_ > rc_idle_limit_
  bool reactive_standing_ = true;
  bool coop_walking_triggered_ = false;
  bool coop_walking_active_ = false;
  labrob::Foot prev_support_foot_ = labrob::Foot::LEFT;
  int64_t coop_T_ds_ms_ = 800;   // ms DS (T_step=1400ms, ratio=0.4)
  int64_t coop_T_ss_ms_ = 4000;   // ms SS
  double  coop_step_height_ = 0.06;
  bool waiting_for_rolling_ = false;
  bool stopping_requested_ = false;

  // Per-solve online footstep planner (coop) snapshots, written to disk in saveLogs().
  std::vector<int64_t>         ofp_snapshot_t_log_;
  std::vector<Eigen::VectorXd> ofp_snapshot_solution_log_;   ///< qp_solution, stacked [x1,y1,...,xF,yF]
  std::vector<double>          ofp_snapshot_delta_theta_log_;
  std::vector<Eigen::Vector2d> ofp_snapshot_delta_p_log_;
  std::vector<int>             ofp_snapshot_support_foot_log_;  ///< 0 = LEFT, 1 = RIGHT (support_foot_start)
  std::vector<Eigen::Vector2d> ofp_snapshot_p0_log_;            ///< posizione piede di supporto usata come anchor
  std::vector<double>          ofp_snapshot_yaw0_log_;          ///< yaw del piede di supporto usato come anchor [rad]
  double ofp_da_x_ = 0.0;  ///< dimensione x della regione ammissibile cinematica del planner [m]
  double ofp_da_y_ = 0.0;  ///< dimensione y della regione ammissibile cinematica del planner [m]
  double ofp_ell_  = 0.0;  ///< semidistanza laterale nominale tra i piedi usata dal planner [m]

    // Private members HAC
  Eigen::Vector3d hac_f_l_W = Eigen::Vector3d::Zero();
  Eigen::Vector3d hac_f_r_W = Eigen::Vector3d::Zero();
  labrob::Foot hac_last_support_foot_ = labrob::Foot::LEFT; // to detect switch support in HAC

  bool hac_wrist_task_was_active_ = false;  ///< previous-tick state of wrist_task_active, to detect activation edge


  // Private memebers RW-BO
  Eigen::VectorXd torques_filt_;

  Eigen::VectorXd joint_vel_filt_;   // EMA velocità di giunto per l'observer
  bool joint_vel_filt_init_ = false;

  Eigen::Vector3d prev_angular_momentum_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d L_dot_;

  // Private members WBC
  std::vector<double> friction_cone_ratios_left_x_;
  std::vector<double> friction_cone_ratios_left_y_;
  std::vector<double> friction_cone_ratios_right_x_;
  std::vector<double> friction_cone_ratios_right_y_;

  // Logs
  Logger logger_;

  // Per-solve IS-MPC snapshots (nested structure, managed separately from Logger).
  std::vector<int64_t>                        mpc_snapshot_t_log_;
  std::vector<std::vector<Eigen::VectorXd>>   mpc_snapshot_x_log_;
  std::vector<std::vector<Eigen::VectorXd>>   mpc_snapshot_u_log_;

  

}; // end class WalkingManager

} // end namespace labrob

#endif // LABROB_WALKING_MANAGER_HPP_