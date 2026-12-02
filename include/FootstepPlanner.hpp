#ifndef LABROB_FOOTSTEP_PLANNER_HPP
#define LABROB_FOOTSTEP_PLANNER_HPP

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Core>

#include <FootstepPlanElement.hpp>
#include <HandAdmittanceController.hpp>
#include <SE3.hpp>
#include <WalkingState.hpp>

#include <QpSolver.hpp>

namespace labrob {

/**
 * FootstepPlanner
 *
 * Online footstep planner with several operating modes (PLANNER_MODE).
 *
 * At every replanning instant it computes the positions of the next F steps
 * by solving a QP. The cost function penalizes the deviation from the
 * nominal placement induced by a step reference (Delta_p, Delta_theta).
 * The step reference is the only mode-dependent input of the QP:
 *
 *   NONE           : Delta_p = 0, Delta_theta = 0 (nominal in-place stepping)
 *   COOPERATIVE    : cooperative transportation (follower role)
 *                      Delta_p     = PID on e_h (mean hand error, frame F, xy)
 *                      Delta_theta = orientation of the transportation axis in frame F
 *   REMOTE_CONTROL : omnidirectional velocity command (vx, vy, omega)
 *                    integrated over one step
 *
 * Kinematic constraints guarantee that every step is reachable.
 * Obstacle avoidance constraints (nonlinear) are not implemented in this
 * version (obstacle-free simulation only).
 *
 * Output: vector of FootstepPlanElement (DS+SS pairs) to be
 * push_back'ed into the WalkingData deque.
 */

enum class PLANNER_MODE {
    NONE,
    OFFLINE, // TODO
    COOPERATIVE,
    REMOTE_CONTROL
};

class FootstepPlanner {
 public:

  // ============================================================
  //  Parameters and result types
  // ============================================================

  /**
   * Planner parameters.
   * They correspond to the quantities in Section V of Humanoids24.
   */
  struct Params {
    // --- Common ---
    int    F = 10;                     ///< number of steps in the planning horizon
    double T_step_ms = 600.0;          ///< nominal step duration (DS+SS) [ms]
    double double_support_ratio = 0.5; ///< fraction of T_step spent in DS
    double step_height = 0.06;         ///< maximum swing foot height [m]
    double ell = 0.1;                  ///< nominal lateral half-distance between the feet [m]

    // Size of the kinematically admissible region [m]
    double da_x = 0.4;
    double da_y = 0.1;

    // --- [COOPERATIVE] ---
    // PID gains for Delta_p
    double kp_x = 1.0;   double kp_y = 1.2;
    double kd_x = 0.1;   double kd_y = 0.15;
    double ki_x = 0.1;   double ki_y = 0.05;

    // Integral saturation (anti-windup)
    double integral_cap_x = 0.5;  ///< [m]
    double integral_cap_y = 0.5;  ///< [m]

    // Dead-band on ||r_l^xy - r_r^xy|| below which Delta_theta is frozen [m]
    double transportation_axis_deadband = 0.01;

    // --- [REMOTE_CONTROL] ---
    // Fraction of the kinematic box used by the maximum velocity
    // (vx_max = margin * da_x / (2 T_step), same for y), in (0, 1]
    double rc_vel_margin = 0.8;
    // Maximum yaw rate [rad/s]
    double rc_omega_max  = 0.13;
  };

  // Struct containing 2D positions of the F footsteps found by the QP solver
  struct QP2DResult {
    int F;                             ///< number of steps
    Eigen::VectorXd qp_solution;       ///< raw solution [x1,y1, x2,y2, ..., xF,yF]
    double delta_theta;                ///< transportation axis angle in frame F [rad]
    Eigen::Vector2d delta_p;           ///< nominal displacement [m, frame F]
    labrob::Foot support_foot_start;   ///< support foot at step 0
    double lsole_z;                    ///< measured left foot z at call time
    double rsole_z;                    ///< measured right foot z at call time

    /**
    * Returns the 2D position of the swing foot at step j (0-indexed).
    */
    Eigen::Vector2d getFootPos2D(int j) const {
        return qp_solution.segment<2>(2*j);
    }

    /**
    * Returns the swing foot at step j.
    * The support foot alternates starting from support_foot_start.
    */
    labrob::Foot getSwingFoot(int j) const {
        labrob::Foot sf = support_foot_start;
        for (int i = 0; i < j; ++i)
            sf = (sf == labrob::Foot::LEFT) ? labrob::Foot::RIGHT : labrob::Foot::LEFT;
        return (sf == labrob::Foot::LEFT) ? labrob::Foot::RIGHT : labrob::Foot::LEFT;
    }
  };

  // ============================================================
  //  Planner inputs, one per mode.
  //  computeNextSteps receives a PlannerInput and, through std::visit,
  //  derives from it the StepReference (Delta_p, Delta_theta) used by the QP.
  //  Adding a type to PlannerInput without the matching computeReference
  //  overload is a compile-time error.
  // ============================================================

  /** Nominal step reference: the only mode-dependent input of the QP. */
  struct StepReference {
    Eigen::Vector2d delta_p = Eigen::Vector2d::Zero();  ///< nominal displacement [m, frame F]
    double          delta_theta = 0.0;                  ///< nominal rotation [rad]
  };

  /** NONE: no external input, nominal step (Delta_p = 0, Delta_theta = 0). */
  struct NoInput {};

  /** COOPERATIVE: hand errors and ground projections of the hands (frame F, xy), from HAC. */
  struct CoopInput {
    Eigen::Vector2d e_h, e_h_dot;
    Eigen::Vector2d r_l_F_xy, r_r_F_xy;
  };

  /** REMOTE_CONTROL: omnidirectional velocity command in frame F (x forward, y left). */
  struct RemoteControlInput {
    double vx = 0.0;                        ///< sagittal velocity [m/s]
    double vy = 0.0;                        ///< lateral velocity [m/s]
    double omega = 0.0;                     ///< yaw rate [rad/s], positive counter-clockwise
  };

  using PlannerInput = std::variant<NoInput, CoopInput, RemoteControlInput>;

  // ============================================================
  //  Common interface (all modes)
  // ============================================================

  explicit FootstepPlanner(const Params& params);

  /**
   * Initializes the planner with the initial foot poses and the current
   * support foot. To be called in WalkingManager::init().
   */
  void init(
      const labrob::SE3& T_lsole,
      const labrob::SE3& T_rsole,
      labrob::Foot support_foot
  );

  /**
   * Called by WalkingManager at every pop_front of WalkingData.
   *
   * Anchors the support foot to the measured pose, computes Delta_p and
   * Delta_theta, solves the QP and returns the 2D solution, from which
   * buildDequeElements produces 2*F new FootstepPlanElement (DS+SS pairs).
   *
   * The support foot is anchored to the measured pose at every call,
   * which guarantees robustness to step execution errors.
   *
   * @param T_lsole      Measured left foot pose (from FK / MuJoCo)
   * @param T_rsole      Measured right foot pose (from FK / MuJoCo)
   * @param support_foot Current support foot
   * @param R_F          Orientation of frame F with respect to the world frame
   * @param input        Mode-specific input (CoopInput, RemoteControlInput, NoInput)
   * @return             2D QP solution, to be passed to buildDequeElements
   */
  QP2DResult computeNextSteps(
      const labrob::SE3& T_lsole,
      const labrob::SE3& T_rsole,
      labrob::Foot support_foot,
      const Eigen::Matrix3d& R_F,
      const PlannerInput& input
  );

  /**
   * Converts a QP2DResult into FootstepPlanElement to be inserted in the deque.
   * Modifies the internal state (T_lsole_planned_, T_rsole_planned_, support_foot_).
   */
  std::vector<labrob::FootstepPlanElement> buildDequeElements(
      const QP2DResult& result
  );

  Eigen::Vector2d getLastDeltaP() const { return last_delta_p_; }
  double getLastDeltaTheta() const { return delta_theta_prev_; }

  // ============================================================
  //  [COOPERATIVE] interface
  // ============================================================

  /**
   * Updates the integral of e_h. To be called once per replanning
   * (one step): the integration interval is T_step.
   */
  Eigen::Vector2d updateErrorIntegral(
      const Eigen::Vector2d& e_h
  );

  /**
   * Resets the PID integral.
   * Called in init() and on the final stop (stoppingRequested branch in
   * WalkingManager), so that every walk starts with a zero integral.
   */
  void resetIntegral();

  // ============================================================
  //  [REMOTE_CONTROL] interface
  // ============================================================

  /** Maximum velocities compatible with the kinematic box (da_x, da_y) and T_step. */
  struct RemoteLimits {
    double vx_max, vy_max, omega_max;
  };
  RemoteLimits getRemoteLimits() const;

  /**
   * Stop handler: returns true once the command has been null for more
   * than rc_idle_limit_ consecutive replannings.
   */
  bool remoteStopRequested(const RemoteControlInput& remote_cmd);

  // ============================================================
  //  Verbose printing (all no-op when verbose_plan_ is false)
  // ============================================================

  void setVerbosePlan(bool v) { verbose_plan_ = v; }
  bool isVerbosePlan() const { return verbose_plan_; }

  /** Prints the steps of the QP solution. */
  void printPlan(const QP2DResult& result, const std::string& title) const;

  /** Prints the deque state with time, walking state and measured foot positions. */
  void printDeque(
      const std::deque<labrob::FootstepPlanElement>& footstep_plan,
      const std::string& title,
      int64_t t_msec,
      labrob::WalkingState walking_state,
      const Eigen::Vector3d& p_lsole,
      const Eigen::Vector3d& p_rsole
  ) const;

  /** Prints the support foot switch (rolling armed). */
  void printSupportSwitch(labrob::Foot support_foot, int64_t t_msec) const;

  /** Prints the swing foot landing (rolling started). */
  void printRollingStart() const;

  /** Prints e_h, Delta_p and Delta_theta of the last computeNextSteps call. */
  void printRollingInfo(
      int64_t t_msec,
      labrob::Foot support_foot,
      const Eigen::Vector2d& e_h
  ) const;

 private:

  Params params_;

  bool verbose_plan_ = false;          ///< enables plan and deque printing

  // ============================================================
  //  Internal state
  // ============================================================

  // --- Common ---
  labrob::Foot    support_foot_;       ///< current support foot
  labrob::SE3     T_lsole_planned_;    ///< last planned left foot pose
  labrob::SE3     T_rsole_planned_;    ///< last planned right foot pose
  double          delta_theta_prev_;   ///< last valid Delta_theta (for the dead-band)
  Eigen::Vector2d last_delta_p_ = Eigen::Vector2d::Zero();  ///< last computed delta_p (for debugging)

  // --- [COOPERATIVE] ---
  Eigen::Vector2d integral_eh_;        ///< cumulative integral of e_h [frame F]

  // --- [REMOTE_CONTROL] stop handler ---
  int rc_idle_counter_ = 0;            ///< consecutive replannings with a null command
  int rc_idle_limit_   = 2;            ///< stop when rc_idle_counter_ > rc_idle_limit_

  // --- QP ---
  // Variables:   x = [x_f^1, y_f^1, ..., x_f^F, y_f^F]  (dim 2F)
  // Constraints: 2F kinematic inequalities (2 rows per step)
  //              0  equalities

  int num_variables_;        ///< = 2*F
  int num_ineq_constraints_; ///< = 2*F

  Eigen::MatrixXd H_;          ///< cost Hessian (2F x 2F), constant
  Eigen::VectorXd f_;          ///< linear cost gradient (2F), updated at every call
  Eigen::MatrixXd A_kin_;      ///< kinematic constraint matrix (2F x 2F), updated at every call
  Eigen::VectorXd b_kin_min_;  ///< constraint lower bound (2F)
  Eigen::VectorXd b_kin_max_;  ///< constraint upper bound (2F)
  Eigen::MatrixXd A_eq_;       ///< empty matrix (0 x 2F), required by the solver interface
  Eigen::VectorXd b_eq_;       ///< empty vector (0), required by the solver interface

  std::shared_ptr<labrob::QpSolver> qp_solver_ptr_;

  // ============================================================
  //  Common private methods (QP construction and plan generation)
  // ============================================================

  /**
   * Builds H_ = D^T D (called only once, in the constructor).
   */
  void buildCostMatrix();

  /**
   * Updates f_, A_kin_, b_kin_min_, b_kin_max_ with the current values.
   * p0 is read from T_lsole_planned_ or T_rsole_planned_ depending on
   * support_foot_ (already anchored to the measurement by computeNextSteps).
   */
  void updateQPMatrices(
      const Eigen::Vector2d& delta_p,
      double delta_theta,
      const Eigen::Matrix3d& R_F
  );

  /**
   * Converts the QP solution (2F values) into a sequence of
   * FootstepPlanElement (alternating DS+SS). Updates the internal state
   * (T_lsole_planned_, T_rsole_planned_, support_foot_).
   */
  std::vector<labrob::FootstepPlanElement> buildPlan(
      const Eigen::VectorXd& qp_solution,
      double delta_theta,
      double lsole_z,
      double rsole_z
  );

  // ============================================================
  //  Step reference (Delta_p, Delta_theta), one overload per mode,
  //  selected by std::visit in computeNextSteps
  // ============================================================

  /** [NONE] */
  StepReference computeReference(const NoInput& in);

  /** [COOPERATIVE] */
  StepReference computeReference(const CoopInput& in);

  /** [REMOTE_CONTROL] */
  StepReference computeReference(const RemoteControlInput& in);

  // ============================================================
  //  [COOPERATIVE] private methods
  // ============================================================

  /**
   * Computes Delta_p from the PID on e_h (integral updated by updateErrorIntegral).
   */
  Eigen::Vector2d computeDeltaPCoop(
      const Eigen::Vector2d& e_h,
      const Eigen::Vector2d& e_h_dot,
      const Eigen::Vector2d& integral_eh
  );

  /**
   * Computes Delta_theta as the orientation of the transportation axis in frame F.
   * Handles the degenerate case (coincident projections) and the dead-band.
   */
  double computeDeltaThetaCoop(
      const Eigen::Vector2d& r_l_F_xy,
      const Eigen::Vector2d& r_r_F_xy
  );

}; // end class FootstepPlanner

} // end namespace labrob

#endif // LABROB_FOOTSTEP_PLANNER_HPP
