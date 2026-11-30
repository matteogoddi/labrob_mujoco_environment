#ifndef LABROB_ZMP_DISTRIBUTOR_HPP_
#define LABROB_ZMP_DISTRIBUTOR_HPP_

#include <Eigen/Dense>

namespace labrob {

    // Contact wrench distributor: maps the desired ZMP (the stabilizer output,
    // after saturation) and the desired total contact force onto one wrench per
    // foot, to be used as wrench references in the WBC.
    //
    //  Double support: p_L#, p_R# are the points of the inner edges of the
    //  soles closest to the ZMP; alpha / p_alpha are the projection of the
    //  ZMP on the segment p_L# -> p_R#, the total force is split by alpha
    //  and the moment M_0 (net horizontal moment about the ZMP = 0) is
    //  split between the feet (sign-based rule by default).
    //  Single support: the whole force on the stance foot, with moment
    //  M = -(p_foot - p_zmp) x F.
    //
    // The split of each foot wrench among its 4 corners is left to the WBC,
    // which tracks weight_wrench_tracking * ||T f - w_des||^2 per foot.
    //
    // Conventions (identical to WholeBodyController::T_l_/T_r_):
    //  wrench = [F; M], world axes, moment about the sole origin.
    class ZMPDistributor {

        public:

            // How M_0 is split between the two feet
            enum class MomentSplit {
                PROPORTIONAL,   // M_R = alpha M_0, M_L = (1-alpha) M_0 (both components)
                SIGN_BASED      // notes: M^x to R if M_0^x < 0 else to L; M^y split by alpha
            };

            struct Params {
                double foot_length = 0.17;        // [m]
                double foot_width  = 0.05;        // [m]
                double min_fz      = 1.0;         // [N] below this no ZMP is computed
                MomentSplit moment_split = MomentSplit::SIGN_BASED;
            };

            explicit ZMPDistributor(const Params& params);

            // Compute the foot wrenches.
            //  zmp_des      desired ZMP (world)
            //  F_total      desired total contact force (world)
            //  R_l, p_l     left sole orientation / position (world)
            //  R_r, p_r     right sole orientation / position (world)
            //  left/right_contact   contact flags
            // Returns false if no foot is in contact (wrenches set to zero).
            bool compute(const Eigen::Vector3d& zmp_des,
                         const Eigen::Vector3d& F_total,
                         const Eigen::Matrix3d& R_l, const Eigen::Vector3d& p_l,
                         const Eigen::Matrix3d& R_r, const Eigen::Vector3d& p_r,
                         bool left_contact, bool right_contact);

            // Outputs
            double get_alpha() const { return alpha_; }
            // Reference point of the force split: p_alpha (DS) or desired ZMP (SS)
            const Eigen::Vector3d& get_p_alpha() const { return p_alpha_; }
            // Closest points to the ZMP on the inner sole edges (DS; foot centers in SS)
            const Eigen::Vector3d& get_p_left_sharp()  const { return p_l_sharp_; }
            const Eigen::Vector3d& get_p_right_sharp() const { return p_r_sharp_; }
            // Foot wrenches [F; M] (world, moment about the sole origin)
            const Eigen::Matrix<double, 6, 1>& get_left_wrench()  const { return wrench_l_; }
            const Eigen::Matrix<double, 6, 1>& get_right_wrench() const { return wrench_r_; }
            // ZMP realized by the two foot wrenches (world, z = zmp_des.z) -- for checks
            Eigen::Vector3d get_realized_zmp() const;

        private:

            // Closest point to `point` on the inner edge of the sole (R, p): the long
            // side y = -w/2 for the left foot, y = +w/2 for the right foot (sole
            // frame, x forward, y left). World frame.
            Eigen::Vector3d closest_point_on_inner_edge(const Eigen::Matrix3d& R,
                                                        const Eigen::Vector3d& p,
                                                        bool is_left_foot,
                                                        const Eigen::Vector3d& point) const;

            Params params_;

            // Results
            double alpha_ = 0.5;
            Eigen::Vector3d p_alpha_ = Eigen::Vector3d::Zero();
            Eigen::Vector3d p_l_sharp_ = Eigen::Vector3d::Zero();
            Eigen::Vector3d p_r_sharp_ = Eigen::Vector3d::Zero();
            Eigen::Vector3d zmp_des_ = Eigen::Vector3d::Zero();
            Eigen::Matrix<double, 6, 1> wrench_l_ = Eigen::Matrix<double, 6, 1>::Zero();
            Eigen::Matrix<double, 6, 1> wrench_r_ = Eigen::Matrix<double, 6, 1>::Zero();
            Eigen::Vector3d p_l_ = Eigen::Vector3d::Zero(), p_r_ = Eigen::Vector3d::Zero();
    };

} // namespace labrob

#endif // LABROB_ZMP_DISTRIBUTOR_HPP_
