#ifndef LABROB_INTERACTION_GUIDED_FOOTSTEP_ADJUSTER_HPP_
#define LABROB_INTERACTION_GUIDED_FOOTSTEP_ADJUSTER_HPP_

#include <cstddef>
#include <cstdint>
#include <deque>

#include <Eigen/Core>

#include <hrp4_locomotion/CooperativeYawGaitGate.hpp>
#include <hrp4_locomotion/Foot.hpp>
#include <hrp4_locomotion/FootstepPlanElement.hpp>
#include <hrp4_locomotion/SE3.hpp>
#include <hrp4_locomotion/WalkingData.hpp>

namespace labrob {

/**
 * Builds a conservative, finite footstep plan from a prescribed planar
 * velocity command.
 *
 * The default remains the validated one-shot forward plan. Continuous
 * forward walking is opt-in and only replaces the future plan tail at
 * double-support boundaries. A second opt-in layer permits a tightly bounded
 * yaw increment after a physical bimanual yaw-moment gate opens. Lateral,
 * reverse, and in-place yaw motion remain disabled.
 */
class InteractionGuidedFootstepAdjuster {
 public:
  struct Parameters {
    bool enabled = false;

    // Phase-1 safety lock. Relax only after multi-step simulation validation.
    int number_of_translation_steps = 1;
    Foot initial_support_foot = Foot::RIGHT;

    // Opt-in phase-4 mode. The current phase is immutable; at the first update
    // of each DoubleSupport phase only the later tail is rebuilt. A bounded
    // number of future translation steps keeps the MPC preview populated
    // without allowing the queue to grow.
    bool continuous_straight_walking = false;
    // Face-to-face transport requires one partner to step backwards.
    bool allow_backward_steps = false;
    // If positive, transport a point this far ahead of the feet on the
    // commanded centerline. During a turn both partners orbit this point.
    double payload_forward_offset_m = 0.0;
    int continuous_replanning_steps = 3;
    // Per-engagement safety boundary. The conservative module default remains
    // three; longer MuJoCo experiments may raise it in staged validation.
    int maximum_continuous_translation_steps = 3;

    int64_t starting_duration_msec = 600;
    int64_t single_support_duration_msec = 600;
    int64_t double_support_duration_msec = 400;
    int64_t stopping_duration_msec = 400;
    int64_t terminal_standing_duration_msec = 2000;

    // These must match the current hard-coded ISMPC construction.
    int64_t mpc_timestep_msec = 100;
    int64_t mpc_preview_horizon_msec = 2000;

    double swing_foot_height_m = 0.05;
    double command_deadband_mps = 1.0e-4;
    double maximum_forward_velocity_mps = 0.01;
    double maximum_step_length_m = 0.01;
    double maximum_step_length_change_m = 0.0015;
    double minimum_step_width_m = 0.08;
    double maximum_step_width_m = 0.30;

    // Phase-2 interaction-to-command mapping. Hand displacements are the
    // filtered, pre-allocation CRG displacements expressed in the
    // LOCAL_WORLD_ALIGNED frame.
    // With the current 200 N/m CRG translational stiffness, 3 mm is about
    // 0.6 N and the 0.01 m/s output saturates near 4.6 N. This leaves useful
    // amplitude resolution for later varying-force experiments.
    double common_motion_deadband_m = 0.003;
    double common_motion_kp_per_sec = 0.5;
    double maximum_hand_displacement_m = 0.03;
    double nominal_hand_separation_m = 0.50;
    int64_t interaction_activation_dwell_msec = 250;

    // Optional thresholded cooperative turning. The moment gate is kept in a
    // separate module so the decision to rotate is independent of CRG's rho
    // allocation. With yaw_gate.enabled=false, every existing straight-gait
    // path remains locked to omega_z=0.
    CooperativeYawGaitGate::Parameters yaw_gate;
    double minimum_yaw_hand_separation_m = 0.20;
    double maximum_yaw_step_rad = 0.008;
    double maximum_yaw_step_change_rad = 0.003;
    // IS-MPC currently uses a world-axis-aligned support rectangle, so the
    // first validation is deliberately limited to about two degrees.
    double maximum_cumulative_yaw_rad = 0.035;
    // A positive width makes each landed foot a station on the common payload
    // path. Preserve the same stance width when rebuilding a turning formation.
    double fixed_transport_stance_width_m = 0.0;
  };

  struct HandInteractionInput {
    bool enabled = false;
    bool valid = false;
    Eigen::Vector3d left_displacement_world_m =
        Eigen::Vector3d::Zero();
    Eigen::Vector3d right_displacement_world_m =
        Eigen::Vector3d::Zero();

    // Optional nominal/current hand positions for a geometry-consistent yaw
    // diagnostic. The fallback uses nominal_hand_separation_m and the
    // measured foot-side convention.
    bool use_explicit_hand_positions = false;
    Eigen::Vector3d left_hand_position_world_m =
        Eigen::Vector3d::Zero();
    Eigen::Vector3d right_hand_position_world_m =
        Eigen::Vector3d::Zero();

    // Net yaw moment of the two applied hand forces about their midpoint,
    // expressed in the world +z convention. It is intentionally measured
    // before CRG rho allocation.
    bool use_pair_yaw_moment = false;
    double pair_yaw_moment_nm = 0.0;
  };

  struct UpdateResult {
    bool plan_updated = false;
    bool plan_submitted = false;
    bool plan_replanned = false;
    bool stop_plan_committed = false;
    bool command_rejected = false;
    bool used_hand_interaction = false;
    bool interaction_diagnostic_ready = false;
    bool interaction_engaged = false;
    bool translation_step_limit_reached = false;
    std::size_t plan_size = 0;
    std::size_t plan_revision = 0;
    int completed_translation_steps = 0;
    double desired_step_length_m = 0.0;
    double applied_step_length_m = 0.0;
    Eigen::Vector3d common_displacement_gait_m =
        Eigen::Vector3d::Zero();
    // Convention: differential = 0.5 * (left - right), so
    // left = common + differential and right = common - differential.
    Eigen::Vector3d differential_displacement_gait_m =
        Eigen::Vector3d::Zero();
    Eigen::Vector3d generated_planar_command =
        Eigen::Vector3d::Zero();
    double cooperative_yaw_error_rad = 0.0;
    double pair_yaw_moment_nm = 0.0;
    bool yaw_gate_input_valid = false;
    bool yaw_gate_active = false;
    bool yaw_gate_activated = false;
    bool yaw_gate_deactivated = false;
    double desired_yaw_step_rad = 0.0;
    double applied_yaw_step_rad = 0.0;
    double cumulative_yaw_rad = 0.0;
    bool yaw_step_slew_limited = false;
    bool yaw_cumulative_limit_reached = false;
    bool interaction_dwell_satisfied = false;
  };

  InteractionGuidedFootstepAdjuster();
  explicit InteractionGuidedFootstepAdjuster(const Parameters& parameters);

  void reset();

  void setParameters(const Parameters& parameters);
  const Parameters& getParameters() const;

  /**
   * Command ordering is [v_x, v_y, omega_z] in the current average foot
   * heading frame, with units [m/s, m/s, rad/s].
   */
  void setPrescribedPlanarCommand(const Eigen::Vector3d& command);
  void clearPrescribedPlanarCommand();
  const Eigen::Vector3d& getPrescribedPlanarCommand() const;

  void setHandInteractionInput(const HandInteractionInput& input);
  // A clear is a confirmed interaction release and rearms the bounded gait.
  // Report transient upstream failures with enabled=true, valid=false instead.
  void clearHandInteractionInput();
  const HandInteractionInput& getHandInteractionInput() const;

  /**
   * Appends one finite plan only when WalkingData is a singleton Standing
   * phase. The current phase is never replaced or edited.
   */
  UpdateResult update(
      int64_t time_msec,
      const SE3& measured_left_foot,
      const SE3& measured_right_foot,
      WalkingData& walking_data);

 private:
  enum class CommandSource {
    NONE = 0,
    PRESCRIBED_PLANAR,
    HAND_INTERACTION,
  };

  static Foot oppositeFoot(Foot foot);

  void validateParameters(const Parameters& parameters) const;

  bool commandIsFinite(const Eigen::Vector3d& command) const;
  bool commandIsSupported(const Eigen::Vector3d& command) const;
  bool commandIsActive(const Eigen::Vector3d& command) const;
  bool handInteractionInputIsValid() const;

  Eigen::Vector3d resolvePlanarCommand(
      const SE3& measured_left_foot,
      const SE3& measured_right_foot,
      UpdateResult& result);

  UpdateResult updateContinuousStraightPlan(
      int64_t time_msec,
      const SE3& measured_left_foot,
      const SE3& measured_right_foot,
      const Eigen::Vector3d& planar_command,
      WalkingData& walking_data,
      UpdateResult result);

  double desiredStepLength(
      const Eigen::Vector3d& planar_command) const;

  double rateLimitedStepLength(double desired_step_length_m) const;

  double desiredYawStep(
      const Eigen::Vector3d& planar_command) const;

  double rateLimitedYawStep(
      double desired_yaw_step_rad,
      bool& slew_limited,
      bool& cumulative_limit_reached) const;

  std::deque<FootstepPlanElement> buildStraightPlanTail(
      const SE3& left_foot,
      const SE3& right_foot,
      Foot first_support_foot,
      double step_length_m,
      int translation_step_count,
      bool include_starting,
      bool align_center_to_support_station,
      bool include_closing_step) const;

  std::deque<FootstepPlanElement> buildTurningPlanTail(
      const SE3& left_foot,
      const SE3& right_foot,
      Foot first_support_foot,
      double step_length_m,
      double yaw_step_rad,
      int translation_step_count,
      bool include_starting,
      bool align_center_to_support_station,
      bool include_closing_step) const;

  bool candidatePlanIsValid(
      const std::deque<FootstepPlanElement>& candidate,
      int64_t time_msec,
      int64_t current_phase_start_msec) const;

  Parameters parameters_;
  CooperativeYawGaitGate yaw_gate_;
  Eigen::Vector3d prescribed_command_ = Eigen::Vector3d::Zero();
  HandInteractionInput hand_interaction_input_;
  CommandSource command_source_ = CommandSource::NONE;
  bool interaction_diagnostic_emitted_ = false;
  int64_t interaction_active_since_msec_ = -1;
  bool one_shot_plan_submitted_ = false;
  bool continuous_plan_active_ = false;
  bool interaction_engaged_ = false;
  bool restart_requires_command_release_ = false;
  int64_t last_replanned_phase_start_msec_ = -1;
  double last_applied_step_length_m_ = 0.0;
  double last_applied_yaw_step_rad_ = 0.0;
  double cumulative_yaw_rad_ = 0.0;
  std::size_t plan_revision_ = 0;
  int completed_translation_steps_ = 0;
};

}  // namespace labrob

#endif  // LABROB_INTERACTION_GUIDED_FOOTSTEP_ADJUSTER_HPP_
