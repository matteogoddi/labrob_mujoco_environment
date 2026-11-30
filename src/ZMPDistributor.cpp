#include <ZMPDistributor.hpp>

#include <algorithm>
#include <cmath>

namespace labrob {

    namespace {
        inline Eigen::Matrix3d Rz(double yaw) {
            return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        }

        inline double yaw_of(const Eigen::Matrix3d& R) {
            return std::atan2(R(1, 0), R(0, 0));
        }
    } // namespace


    ZMPDistributor::ZMPDistributor(const Params& params) : params_(params) {}


    bool ZMPDistributor::compute(const Eigen::Vector3d& zmp_des,
                                 const Eigen::Vector3d& F_total,
                                 const Eigen::Matrix3d& R_l, const Eigen::Vector3d& p_l,
                                 const Eigen::Matrix3d& R_r, const Eigen::Vector3d& p_r,
                                 bool left_contact, bool right_contact)
    {
        zmp_des_ = zmp_des;
        p_l_ = p_l;
        p_r_ = p_r;

        if (!left_contact && !right_contact) {
            wrench_l_.setZero(); wrench_r_.setZero();
            return false;
        }

        const bool double_support = left_contact && right_contact;

        Eigen::Vector3d F_r, F_l, M_r, M_l;

        if (!double_support) {
            // Single support: the whole force on the stance foot, moment of that
            // force about the desired ZMP (net horizontal moment about the ZMP = 0).
            alpha_ = right_contact ? 1.0 : 0.0;
            p_alpha_ = zmp_des;
            p_l_sharp_ = p_l;
            p_r_sharp_ = p_r;
            const Eigen::Vector3d& p_st = right_contact ? p_r : p_l;
            Eigen::Vector3d M = -(p_st - zmp_des).cross(F_total);
            M.z() = 0.0;   // no yaw moment requested
            F_r = right_contact ? F_total : Eigen::Vector3d::Zero();
            F_l = left_contact  ? F_total : Eigen::Vector3d::Zero();
            M_r = right_contact ? M : Eigen::Vector3d::Zero();
            M_l = left_contact  ? M : Eigen::Vector3d::Zero();
        } else {
            // Double support: alpha and p_alpha w.r.t. the closest points to the
            // ZMP on the inner edges of the two soles (p_L#, p_R#).
            p_l_sharp_ = closest_point_on_inner_edge(R_l, p_l, true,  zmp_des);
            p_r_sharp_ = closest_point_on_inner_edge(R_r, p_r, false, zmp_des);

            const Eigen::Vector2d d = (p_r_sharp_ - p_l_sharp_).head<2>();
            const double d2 = d.squaredNorm();
            alpha_ = (d2 > 1e-9)
                ? std::clamp(d.dot((zmp_des - p_l_sharp_).head<2>()) / d2, 0.0, 1.0)
                : 0.5;
            p_alpha_ = p_l_sharp_ + alpha_ * (p_r_sharp_ - p_l_sharp_);

            F_r = alpha_ * F_total;
            F_l = (1.0 - alpha_) * F_total;

            // Moment the feet must produce (about their own origins) so that the
            // net horizontal moment about the desired ZMP vanishes.
            Eigen::Vector3d M_0 = -(p_r - zmp_des).cross(F_r) - (p_l - zmp_des).cross(F_l);
            M_0.z() = 0.0;   // no yaw moment requested

            if (params_.moment_split == MomentSplit::PROPORTIONAL) {
                M_r = alpha_ * M_0;
                M_l = (1.0 - alpha_) * M_0;
            } else {
                // Sign-based rule. Local frame: yaw = mean of the feet yaws
                const Eigen::Matrix3d R_loc = Rz(0.5 * (yaw_of(R_l) + yaw_of(R_r)));
                const Eigen::Vector3d M_0_loc = R_loc.transpose() * M_0;
                Eigen::Vector3d M_r_loc = Eigen::Vector3d::Zero();
                Eigen::Vector3d M_l_loc = Eigen::Vector3d::Zero();
                if (M_0_loc.x() < 0.0) M_r_loc.x() = M_0_loc.x();
                else                   M_l_loc.x() = M_0_loc.x();
                M_r_loc.y() = alpha_ * M_0_loc.y();
                M_l_loc.y() = (1.0 - alpha_) * M_0_loc.y();
                M_r = R_loc * M_r_loc;
                M_l = R_loc * M_l_loc;
            }
        }

        wrench_l_ << F_l, M_l;
        wrench_r_ << F_r, M_r;
        return true;
    }


    Eigen::Vector3d ZMPDistributor::closest_point_on_inner_edge(const Eigen::Matrix3d& R,
                                                                const Eigen::Vector3d& p,
                                                                bool is_left_foot,
                                                                const Eigen::Vector3d& point) const
    {
        const double fl = params_.foot_length / 2.0;
        const double fw = params_.foot_width  / 2.0;

        // Inner edge: the long side facing the other foot, i.e. y = -w/2 for the
        // left sole and y = +w/2 for the right sole (sole frame, x fwd, y left)
        const double y_edge = is_left_foot ? -fw : fw;

        // Closest point to `point` on the segment x in [-l/2, l/2], y = y_edge (sole frame)
        const Eigen::Vector3d point_s = R.transpose() * (point - p);
        const Eigen::Vector3d q_s(std::clamp(point_s.x(), -fl, fl), y_edge, 0.0);
        return p + R * q_s;
    }


    Eigen::Vector3d ZMPDistributor::get_realized_zmp() const {
        // Total force and moment about the world origin of the two foot wrenches
        const Eigen::Vector3d F = wrench_l_.head<3>() + wrench_r_.head<3>();
        const Eigen::Vector3d M = wrench_l_.tail<3>() + p_l_.cross(wrench_l_.head<3>())
                                + wrench_r_.tail<3>() + p_r_.cross(wrench_r_.head<3>());
        // Point p on the plane z = h with zero horizontal moment
        const double h = zmp_des_.z();
        Eigen::Vector3d zmp(0.0, 0.0, h);
        if (F.z() > params_.min_fz) {
            zmp.x() = (h * F.x() - M.y()) / F.z();
            zmp.y() = (h * F.y() + M.x()) / F.z();
        }
        return zmp;
    }

} // namespace labrob
