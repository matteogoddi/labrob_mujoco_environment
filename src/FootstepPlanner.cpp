#include <FootstepPlanner.hpp>
#include <utils.hpp>   // labrob::Rz, labrob::Rz_planar

#include <algorithm>  // std::clamp (C++17)
#include <cmath>
#include <iostream>
#include <vector>

namespace labrob {

// ############################################################
//
//  COMMON (all modes)
//
// ############################################################

// ============================================================
//  Constructor
// ============================================================

FootstepPlanner::FootstepPlanner(const Params& params)
    : params_(params),
      support_foot_(Foot::RIGHT),
      T_lsole_planned_(SE3()),
      T_rsole_planned_(SE3()),
      delta_theta_prev_(0.0),
      integral_eh_(Eigen::Vector2d::Zero())
{
    num_variables_        = 2 * params_.F;
    num_ineq_constraints_ = 2 * params_.F;

    H_         = Eigen::MatrixXd::Zero(num_variables_, num_variables_);
    f_         = Eigen::VectorXd::Zero(num_variables_);
    A_kin_     = Eigen::MatrixXd::Zero(num_ineq_constraints_, num_variables_);
    b_kin_min_ = Eigen::VectorXd::Zero(num_ineq_constraints_);
    b_kin_max_ = Eigen::VectorXd::Zero(num_ineq_constraints_);
    A_eq_      = Eigen::MatrixXd::Zero(0, num_variables_);
    b_eq_      = Eigen::VectorXd::Zero(0);

    buildCostMatrix();

    qp_solver_ptr_ = std::make_unique<labrob::QpSolver>(
        num_variables_,
        0,
        num_ineq_constraints_
    );

}

// ============================================================
//  init
// ============================================================

void FootstepPlanner::init(
    const labrob::SE3& T_lsole,
    const labrob::SE3& T_rsole,
    labrob::Foot support_foot)
{
    T_lsole_planned_ = T_lsole;
    T_rsole_planned_ = T_rsole;
    support_foot_    = support_foot;
    resetIntegral();
}

// ============================================================
//  computeNextSteps
// ============================================================

labrob::FootstepPlanner::QP2DResult
FootstepPlanner::computeNextSteps(
    const labrob::SE3& T_lsole,
    const labrob::SE3& T_rsole,
    labrob::Foot current_support_foot,
    const Eigen::Matrix3d& R_F,
    const PlannerInput& input)
{
    support_foot_ = current_support_foot;

    // Anchor both feet to the current measurement
    T_lsole_planned_ = T_lsole;
    T_rsole_planned_ = T_rsole;

    // Only mode-dependent point: dispatch on the type held by input
    const StepReference ref = std::visit(
        [this](const auto& in) { return computeReference(in); }, input);

    last_delta_p_     = ref.delta_p;
    delta_theta_prev_ = ref.delta_theta;

    updateQPMatrices(ref.delta_p, ref.delta_theta, R_F);
    qp_solver_ptr_->solve(H_, f_, A_eq_, b_eq_, A_kin_, b_kin_min_, b_kin_max_);

    // Target z is always the z of the floor
    const double floor_z = 0.007;
    /*(current_support_foot == Foot::LEFT)
    ? T_lsole.translation().z()
    : T_rsole.translation().z();*/


    QP2DResult result;
    result.F                 = params_.F;
    result.qp_solution       = qp_solver_ptr_->get_solution();
    result.delta_theta       = ref.delta_theta;
    result.delta_p           = ref.delta_p;
    result.support_foot_start = support_foot_;
    result.lsole_z           = floor_z;
    result.rsole_z           = floor_z;
    return result;
}

// ============================================================
//  buildDequeElements
// ============================================================

std::vector<labrob::FootstepPlanElement>
FootstepPlanner::buildDequeElements(const QP2DResult& result)
{
    return buildPlan(result.qp_solution, result.delta_theta,
                     result.lsole_z, result.rsole_z);
}

// ============================================================
//  buildCostMatrix  —  H = D^T D, constant
// ============================================================

void FootstepPlanner::buildCostMatrix()
{
    // Cost: 1/2 * x^T H x + f^T x,  with H = D^T D
    //
    // D is the first-difference matrix with 2x2 blocks.
    // Structure of H (2x2 blocks):
    //   diagonal j < F-1 :  2*I_2
    //   diagonal j = F-1 :    I_2
    //   off-diagonal     :   -I_2

    H_.setZero();

    for (int j = 0; j < params_.F; ++j) {
        const int idx = 2 * j;

        const Eigen::Matrix2d diag_block = (j < params_.F - 1)
            ? Eigen::Matrix2d(2.0 * Eigen::Matrix2d::Identity())
            : Eigen::Matrix2d(Eigen::Matrix2d::Identity());
        H_.block<2,2>(idx, idx) = diag_block;

        if (j > 0) {
            const int prev = 2 * (j - 1);
            H_.block<2,2>(prev, idx) = -Eigen::Matrix2d::Identity();
            H_.block<2,2>(idx, prev) = -Eigen::Matrix2d::Identity();
        }
    }
}

// ============================================================
//  updateQPMatrices
// ============================================================

void FootstepPlanner::updateQPMatrices(
    const Eigen::Vector2d& delta_p,
    double delta_theta,
    const Eigen::Matrix3d& R_F)
{
    // 2x2 rotations:
    //   R_1     = R_F_2x2          (first step, aligned with the current frame)
    //   R_j     = R_F_2x2 * R_dth  (steps j>=2, all equal)
    const Eigen::Matrix2d R_F_2x2  = R_F.topLeftCorner<2,2>();
    const Eigen::Matrix2d R_dth    = labrob::Rz_planar<double>(delta_theta);
    const Eigen::Matrix2d R_j_rest = R_F_2x2 * R_dth;

    // p0: measured pose of the support foot (already anchored in computeNextSteps)
    const Eigen::Vector2d p0 = (support_foot_ == Foot::LEFT)
        ? T_lsole_planned_.translation().head<2>()
        : T_rsole_planned_.translation().head<2>();

    // Precompute n_j = R_j * (delta_p + (0, s_j*ell))
    // s_j = +1 if the swing foot is the left one, -1 if it is the right one
    // Alternation (j 0-indexed):
    //   j even → swing foot opposite to the current support
    //   j odd  → swing foot equal to the current support
    std::vector<Eigen::Vector2d> n(params_.F);

    for (int j = 0; j < params_.F; ++j) {
        const bool swing_is_left = (j % 2 == 0)
            ? (support_foot_ == Foot::RIGHT)
            : (support_foot_ == Foot::LEFT);
        const double s = swing_is_left ? +1.0 : -1.0;

        const Eigen::Matrix2d& Rj = (j == 0) ? R_F_2x2 : R_j_rest;
        n[j] = Rj * (delta_p + Eigen::Vector2d(0.0, s * params_.ell));
    }

    // -----------------------------------------------------------
    //  Linear gradient  f = D^T * (v + n_vec)
    //
    //  w_j = (v + n_vec)_j:
    //    w_0 = -p0 - n[0]
    //    w_j = -n[j]    j > 0
    //
    //  f_j = w_j - w_{j+1}   for j < F-1
    //  f_j = w_j              for j = F-1
    // -----------------------------------------------------------

    f_.setZero();

    for (int j = 0; j < params_.F; ++j) {
        const Eigen::Vector2d w_j = (j == 0)
            ? Eigen::Vector2d(-p0 - n[0])
            : Eigen::Vector2d(-n[j]);

        if (j < params_.F - 1) {
            f_.segment<2>(2 * j) = w_j - (-n[j + 1]);
        } else {
            f_.segment<2>(2 * j) = w_j;
        }
    }

    // -----------------------------------------------------------
    //  Kinematic constraints:  d_min^j <= R_j^T (p_f^j - p_f^{j-1}) <= d_max^j
    //
    //  A_kin_ row j:  +R_j^T on block p_f^j
    //                 -R_j^T on block p_f^{j-1}  (j > 0)
    //
    //  For j=0: p_f^0 = p0 is constant → absorbed into the bounds:
    //    b_kin_{min,max}[0] = d_{min,max}^0 + R_1^T * p0
    //
    //  Nominal bounds:
    //    d_min^j = (-da_x/2,  -da_y/2 + s_j*ell)
    //    d_max^j = (+da_x/2,  +da_y/2 + s_j*ell)
    // -----------------------------------------------------------

    A_kin_.setZero();

    for (int j = 0; j < params_.F; ++j) {
        const int row = 2 * j;
        const int col = 2 * j;

        const Eigen::Matrix2d& Rj  = (j == 0) ? R_F_2x2 : R_j_rest;
        const Eigen::Matrix2d  RjT = Rj.transpose();

        A_kin_.block<2,2>(row, col) = RjT;

        if (j > 0) {
            A_kin_.block<2,2>(row, col - 2) = -RjT;
        }

        const bool swing_is_left = (j % 2 == 0)
            ? (support_foot_ == Foot::RIGHT)
            : (support_foot_ == Foot::LEFT);
        const double s = swing_is_left ? +1.0 : -1.0;

        const Eigen::Vector2d d_min_j(-params_.da_x / 2.0,
                                      -params_.da_y / 2.0 + s * params_.ell);
        const Eigen::Vector2d d_max_j(+params_.da_x / 2.0,
                                      +params_.da_y / 2.0 + s * params_.ell);

        if (j == 0) {
            const Eigen::Vector2d correction = RjT * p0;
            b_kin_min_.segment<2>(row) = d_min_j + correction;
            b_kin_max_.segment<2>(row) = d_max_j + correction;
        } else {
            b_kin_min_.segment<2>(row) = d_min_j;
            b_kin_max_.segment<2>(row) = d_max_j;
        }
    }
}

// ============================================================
//  buildPlan
// ============================================================

std::vector<labrob::FootstepPlanElement> FootstepPlanner::buildPlan(
    const Eigen::VectorXd& qp_solution,
    double delta_theta,
    double lsole_z,
    double rsole_z)
{
    std::vector<labrob::FootstepPlanElement> plan;
    plan.reserve(2 * params_.F);

    // Orientation shared by all steps:
    //   step 1     → current support yaw + delta_theta
    //   steps 2..F → same orientation as the first one  (paper, Section V)
    const SE3& current_support_pose = (support_foot_ == Foot::LEFT)
        ? T_lsole_planned_ : T_rsole_planned_;
    const double current_yaw = std::atan2(
        current_support_pose.rotation()(1, 0),
        current_support_pose.rotation()(0, 0));
    const Eigen::Matrix3d R_step = labrob::Rz<double>(current_yaw + delta_theta);

    // DS and SS durations [ms]
    const int64_t T_ds = static_cast<int64_t>(
        params_.T_step_ms * params_.double_support_ratio);
    const int64_t T_ss = static_cast<int64_t>(
        params_.T_step_ms * (1.0 - params_.double_support_ratio));

    for (int j = 0; j < params_.F; ++j) {

        // The swing foot is always the opposite of the current support.
        // support_foot_ is updated at the end of every iteration.
        const Foot swing_foot  = (support_foot_ == Foot::RIGHT)
            ? Foot::LEFT : Foot::RIGHT;
        const Foot support_foot = support_foot_;

        // Save the poses BEFORE the update
        const SE3 T_lsole_start = T_lsole_planned_;
        const SE3 T_rsole_start = T_rsole_planned_;

        // Target pose of the swing foot (position from the QP, z=0)
        const Eigen::Vector2d pos_2d = qp_solution.segment<2>(2 * j);
        const double target_z = (swing_foot == Foot::LEFT) ? lsole_z : rsole_z;
        const SE3 new_swing_pose(
            R_step,
            Eigen::Vector3d(pos_2d.x(), pos_2d.y(), target_z)
        );

        // DS: foot poses BEFORE the swing
        plan.push_back(FootstepPlanElement(
            DoubleSupportConfiguration(
                T_lsole_planned_,
                T_rsole_planned_,
                support_foot),
            0.0,
            T_ds,
            WalkingState::DoubleSupport
        ));

        // Update the planned pose of the swing foot
        if (swing_foot == Foot::LEFT) {
            T_lsole_planned_ = new_swing_pose;
        } else {
            T_rsole_planned_ = new_swing_pose;
        }

        // SS: foot poses AFTER the swing (swing foot at the target position)
        plan.push_back(FootstepPlanElement(
            DoubleSupportConfiguration(
                T_lsole_start,
                T_rsole_start,
                support_foot),
            params_.step_height,
            T_ss,
            WalkingState::SingleSupport
        ));

        // The swing foot becomes the new support
        support_foot_ = swing_foot;
    }

    return plan;
}

// ############################################################
//
//  NONE mode
//
// ############################################################

FootstepPlanner::StepReference
FootstepPlanner::computeReference(const NoInput&)
{
    // Nominal step: zero advancement, only lateral alternation ±ell
    return StepReference{};
}

// ############################################################
//
//  COOPERATIVE mode
//
// ############################################################

// ============================================================
//  computeReference  —  (Delta_p, Delta_theta) from HAC
// ============================================================

FootstepPlanner::StepReference
FootstepPlanner::computeReference(const CoopInput& in)
{
    StepReference ref;
    ref.delta_p     = computeDeltaPCoop(in.e_h, in.e_h_dot, integral_eh_);
    ref.delta_theta = computeDeltaThetaCoop(in.r_l_F_xy, in.r_r_F_xy);
    return ref;
}

// ============================================================
//  updateErrorIntegral
// ============================================================

Eigen::Vector2d FootstepPlanner::updateErrorIntegral(
    const Eigen::Vector2d& e_h)
{
    // Called once per replan (one step): the integration interval is T_step
    const double dt = params_.T_step_ms * 1e-3;

    // Update integral with forward Euler integration + anti-windup via clamping
    integral_eh_.x() = std::clamp(
        integral_eh_.x() + e_h.x() * dt,
        -params_.integral_cap_x, +params_.integral_cap_x
    );

    integral_eh_.y() = std::clamp(
        integral_eh_.y() + e_h.y() * dt,
        -params_.integral_cap_y, +params_.integral_cap_y
    );

    return integral_eh_;

}

// ============================================================
//  resetIntegral
// ============================================================

void FootstepPlanner::resetIntegral()
{
    integral_eh_.setZero();
}

// ============================================================
//  computeDeltaPCoop
// ============================================================

Eigen::Vector2d FootstepPlanner::computeDeltaPCoop(
    const Eigen::Vector2d& e_h,
    const Eigen::Vector2d& e_h_dot,
    const Eigen::Vector2d& integral_eh
    )
{

    return Eigen::Vector2d(
        -(params_.kp_x * e_h.x() + params_.kd_x * e_h_dot.x() + params_.ki_x * integral_eh.x()),
        -(params_.kp_y * e_h.y() + params_.kd_y * e_h_dot.y() + params_.ki_y * integral_eh.y())
    );
}

// ============================================================
//  computeDeltaThetaCoop
// ============================================================

double FootstepPlanner::computeDeltaThetaCoop(
    const Eigen::Vector2d& r_l_F_xy,
    const Eigen::Vector2d& r_r_F_xy)
{
    const Eigen::Vector2d diff = r_r_F_xy - r_l_F_xy;

    double delta_theta;

    if (diff.norm() < params_.transportation_axis_deadband) {
        // Degenerate case: coincident projections.
        // The transportation axis is the line from the origin to the midpoint.
        const Eigen::Vector2d midpoint = 0.5 * (r_l_F_xy + r_r_F_xy);

        if (midpoint.norm() < params_.transportation_axis_deadband) {
            // Hands at the origin of F: no angular information.
            // Freeze the last valid value.
            delta_theta = delta_theta_prev_;
        } else {
            delta_theta = std::atan2(midpoint.y(), midpoint.x());
        }
    } else {
        // Regular case: transportation axis perpendicular to the segment r_l -- r_r.
        // t = (-diff.y, diff.x)  →  Delta_theta = atan2(t.y, t.x)
        const Eigen::Vector2d t(-diff.y(), diff.x());
        delta_theta = std::atan2(t.y(), t.x());
    }
    // delta_theta = std::clamp(delta_theta, -M_PI / 6.0, M_PI / 6.0);  // ±30°
    delta_theta = std::clamp(delta_theta, -0.00001, 0.00001);
    delta_theta_prev_ = delta_theta;
    return delta_theta;
}

// ############################################################
//
//  REMOTE_CONTROL mode
//
// ############################################################

// ============================================================
//  computeReference  —  (Delta_p, Delta_theta) from the velocity command
// ============================================================

FootstepPlanner::StepReference
FootstepPlanner::computeReference(const RemoteControlInput& in)
{
    // Omnidirectional model, forward Euler over one step (T_step): the command
    // is already in the robot frame, which coincides with F, and updateQPMatrices
    // maps delta_p back to world with R_F, so no rotation is needed here.
    const double T_step = params_.T_step_ms * 1e-3;

    StepReference ref;
    ref.delta_p     = Eigen::Vector2d(in.vx, in.vy) * T_step;
    ref.delta_theta = in.omega * T_step;
    return ref;
}

// ============================================================
//  getRemoteLimits
// ============================================================

FootstepPlanner::RemoteLimits
FootstepPlanner::getRemoteLimits() const
{
    // Maximum step allowed by the kinematic box: da_x/2 in x, da_y/2 in y
    // (relative to the previous foot), covered in one T_step
    const double T_step = params_.T_step_ms * 1e-3;
    return RemoteLimits{
        params_.rc_vel_margin * params_.da_x / (2.0 * T_step),
        params_.rc_vel_margin * params_.da_y / (2.0 * T_step),
        params_.rc_omega_max
    };
}

// ============================================================
//  remoteStopRequested  —  stop handler
// ============================================================

bool FootstepPlanner::remoteStopRequested(const RemoteControlInput& remote_cmd)
{
    // Null command <=> no key pressed (keyboardToCommand maps no keys to zero),
    // and it also covers commands given directly with setRemoteCommand()
    const bool idle = remote_cmd.vx == 0.0 && remote_cmd.vy == 0.0 && remote_cmd.omega == 0.0;

    if (!idle) {
        rc_idle_counter_ = 0;
        return false;
    }

    ++rc_idle_counter_;
    std::cout << "[REMOTE] idle counter: " << rc_idle_counter_ << "\n";

    if (rc_idle_counter_ > rc_idle_limit_) {
        rc_idle_counter_ = 0;
        return true;
    }
    return false;
}

// ############################################################
//
//  Verbose printing (common)
//
// ############################################################

namespace {

const char* footToString(Foot f) {
    return (f == Foot::LEFT) ? "L" : "R";
}

const char* walkingStateToShortString(WalkingState ws) {
    switch (ws) {
        case WalkingState::Standing:      return "STA";
        case WalkingState::Starting:      return "STR";
        case WalkingState::DoubleSupport: return "DS";
        case WalkingState::SingleSupport: return "SS";
        case WalkingState::Stopping:      return "STP";
        default:                          return "?";
    }
}

} // end anonymous namespace

void FootstepPlanner::printPlan(const QP2DResult& result, const std::string& title) const
{
    if (!verbose_plan_) return;

    std::cout << title << "\n";
    for (int j = 0; j < result.F; ++j) {
        const Eigen::Vector2d pos = result.getFootPos2D(j);
        std::cout << "  step[" << j << "] swing=" << footToString(result.getSwingFoot(j))
                  << " xy=(" << pos.x() << ", " << pos.y() << ")\n";
    }
}

void FootstepPlanner::printDeque(
    const std::deque<FootstepPlanElement>& footstep_plan,
    const std::string& title,
    int64_t t_msec,
    WalkingState walking_state,
    const Eigen::Vector3d& p_lsole,
    const Eigen::Vector3d& p_rsole) const
{
    if (!verbose_plan_) return;

    std::cout << title << " t=" << t_msec
              << " ws=" << walkingStateToShortString(walking_state)
              << " size=" << footstep_plan.size()
              << " current_lsole=" << p_lsole.transpose()
              << " current_rsole=" << p_rsole.transpose() << "\n";

    for (size_t k = 0; k < footstep_plan.size(); ++k) {
        const auto& e  = footstep_plan[k];
        const auto& fp = e.getFeetPlacement();
        const auto& pl = fp.getLeftFootConfiguration().p;
        const auto& pr = fp.getRightFootConfiguration().p;
        std::cout << "  [" << k << "] " << walkingStateToShortString(e.getWalkingState())
                  << " sup=" << footToString(fp.getSupportFoot())
                  << " dur=" << e.getDuration() << "ms"
                  << " lsole_pos=" << pl.x() << " " << pl.y() << " " << pl.z()
                  << " rsole_pos=" << pr.x() << " " << pr.y() << " " << pr.z()
                  << "\n";
    }
}

void FootstepPlanner::printSupportSwitch(Foot support_foot, int64_t t_msec) const
{
    if (!verbose_plan_) return;

    std::cout << "Support foot switched to "
              << (support_foot == Foot::LEFT ? "LEFT" : "RIGHT")
              << " at t=" << t_msec << "\n";
    std::cout << "Waiting for rolling ...\n";
}

void FootstepPlanner::printRollingStart() const
{
    if (!verbose_plan_) return;

    std::cout << "Foot landed and rolling started\n";
}

void FootstepPlanner::printRollingInfo(
    int64_t t_msec,
    Foot support_foot,
    const Eigen::Vector2d& e_h) const
{
    if (!verbose_plan_) return;

    std::cout << "[FOOTSTEP PLANNER] t=" << t_msec
              << " sf=" << footToString(support_foot)
              << " eh=" << e_h.transpose()
              << " dp=" << last_delta_p_.transpose()
              << " dth=" << delta_theta_prev_ * 180.0 / M_PI << "deg\n";
}

} // end namespace labrob
