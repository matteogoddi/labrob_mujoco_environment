#include <hrp4_locomotion/ComplianceReferenceGenerator.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
using CRG = labrob::ComplianceReferenceGenerator;
using V3 = Eigen::Vector3d;

void check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

CRG::Parameters parameters() {
  CRG::Parameters p;
  p.use_measured_wrist_state = true;
  p.filter_alpha = 0.0;
  p.Ma_left = p.Ma_right = 5.0 * CRG::Matrix6d::Identity();
  p.Da_left = p.Da_right = 63.25 * CRG::Matrix6d::Identity();
  p.Ka_left = p.Ka_right = 200.0 * CRG::Matrix6d::Identity();
  p.S_left.setZero();
  p.S_left.topLeftCorner<3, 3>().setIdentity();
  p.S_right = p.S_left;
  p.delta_xc_left_limit = p.delta_xc_right_limit = CRG::Vector6d::Constant(0.03);
  return p;
}

CRG::Input input() {
  CRG::Input in;
  in.dt = 0.002;
  in.measured_wrist_state_valid = true;
  in.left_wrist.actual.position = V3(0.2, 0.25, 0.9);
  in.right_wrist.actual.position = V3(0.2, -0.25, 0.9);
  in.left_wrist.nominal = in.left_wrist.actual;
  in.right_wrist.nominal = in.right_wrist.actual;
  in.use_explicit_Ab = true;
  in.Ab_left = CRG::makeTorsoRotationMap(V3(0.1, 0.25, -0.1));
  in.Ab_right = CRG::makeTorsoRotationMap(V3(0.1, -0.25, -0.1));
  return in;
}

void feedbackAndNoVirtualIntegration() {
  CRG crg(parameters());
  auto in = input();
  auto out = crg.update(in);
  check(out.valid && out.uses_measured_wrist_state, "measured mode enabled");
  check(out.left_wrist_acceleration_world.isZero(), "zero state and force hold");

  in.wrench_left.x() = 4.0;
  out = crg.update(in);
  check(std::abs(out.left_wrist_acceleration_world.x() - 0.8) < 1e-12,
      "F/M at nominal wrist");
  const auto first = out;
  for (int i = 0; i < 1000; ++i) out = crg.update(in);
  check(out.delta_xc_left.isApprox(first.delta_xc_left, 1e-12),
      "frozen real wrist must not grow an independent virtual displacement");
  check(out.right_wrist_acceleration_world.isZero(), "left force does not drive right arm");

  in.left_wrist.actual.position.x() += 0.01;
  in.left_wrist.actual.velocity.x() = 0.02;
  out = crg.update(in);
  const double expected = (4.0 - 200.0 * 0.01 - 63.25 * 0.02) / 5.0;
  check(std::abs(out.left_wrist_acceleration_world.x() - expected) < 1e-12,
      "acceleration changes with measured position AND velocity");
  check(std::abs(out.delta_xc_left.x() - (0.01 + in.dt * (0.02 + in.dt * expected))) < 1e-12,
      "prediction re-anchors to actual state");
  check(out.delta_ddx_left_arm.isZero(), "no finite-differenced residual acceleration command");

  in.left_wrist.nominal.acceleration = V3(0.03, 0.04, -0.02);
  out = crg.update(in);
  check(out.left_wrist_acceleration_world.isApprox(
      V3(expected, 0.0, 0.0) + in.left_wrist.nominal.acceleration, 1e-12),
      "moving nominal acceleration is fed forward exactly once");
  in.wrench_left_ref.x() = 4.0;
  out = crg.update(in);
  check(std::abs(out.delta_ddxc_left.x() - (-2.0 - 1.265) / 5.0) < 1e-12,
      "reference wrench is subtracted");
}

void idealPlantAndRelease() {
  CRG crg(parameters());
  auto in = input();
  in.wrench_left.x() = 4.0;
  for (int i = 0; i < 2500; ++i) {
    const auto out = crg.update(in);
    check(out.valid, "ideal plant update valid");
    in.left_wrist.actual.velocity += in.dt * out.left_wrist_acceleration_world;
    in.left_wrist.actual.position += in.dt * in.left_wrist.actual.velocity;
  }
  check(std::abs(in.left_wrist.actual.position.x() - in.left_wrist.nominal.position.x() - 0.02) < 1e-8,
      "ideal realization reaches F/K equilibrium");
  in.wrench_left.setZero();
  for (int i = 0; i < 2500; ++i) {
    const auto out = crg.update(in);
    in.left_wrist.actual.velocity += in.dt * out.left_wrist_acceleration_world;
    in.left_wrist.actual.position += in.dt * in.left_wrist.actual.velocity;
  }
  check(in.left_wrist.actual.position.isApprox(in.left_wrist.nominal.position, 1e-8),
      "release returns to retained nominal, not a repeatedly reset equilibrium");
}

void limitsAndInvalidFeedback() {
  auto p = parameters();
  CRG crg(p);
  auto in = input();
  in.wrench_left.x() = 1000.0;
  auto out = crg.update(in);
  check(std::abs(out.delta_ddxc_left.x() - 1.2) < 1e-12,
      "force-equivalent equilibrium limited to 3 cm");
  in.left_wrist.actual.position.x() += 0.04;
  out = crg.update(in);
  check(out.delta_ddxc_left.x() < 0.0, "actual wrist outside limit receives restoring acceleration");
  in.left_wrist.actual.position.x() += 1.0;
  out = crg.update(in);
  check(std::abs(out.delta_ddxc_left.x() + 2.0) < 1e-12, "relative acceleration capped");

  in = input();
  in.measured_wrist_state_valid = false;
  check(!crg.update(in).valid, "missing actual state never silently uses virtual state");
  in = input();
  in.right_wrist.actual.velocity.y() = std::numeric_limits<double>::quiet_NaN();
  check(!crg.update(in).valid, "reject NaN velocity");
  in = input();
  in.dt = 0.0;
  check(!crg.update(in).valid, "reject zero dt");
  in = input();
  in.use_manual_delta_xc = true;
  check(!crg.update(in).valid, "manual input cannot override live measured mode");
  p.Ma_left(0, 0) = 0.0;
  crg.setParameters(p);
  check(!crg.update(input()).valid, "reject singular mass");
  p = parameters();
  p.S_left(3, 3) = 1.0;
  crg.setParameters(p);
  check(!crg.update(input()).valid, "angular measured admittance is not silently approximated");
  p = parameters();
  p.use_admittance_dynamics = false;
  crg.setParameters(p);
  check(!crg.update(input()).valid, "static mapping cannot masquerade as measured dynamics");
  p = parameters();
  p.compliance_mode = CRG::ComplianceMode::NONE;
  crg.setParameters(p);
  out = crg.update(input());
  check(out.valid && !out.uses_measured_wrist_state && out.delta_xc_left.isZero(),
      "NONE immediately disables feedback");
}

void torsoAllocationDoesNotChangeTotalCommand() {
  auto p = parameters();
  p.compliance_mode = CRG::ComplianceMode::HAND_AND_TORSO;
  p.Kb *= 0.001;
  p.S_allocation_left = p.S_allocation_right = p.S_left;
  auto in = input();
  in.left_wrist.actual.position.x() += 0.01;
  in.right_wrist.actual.position.x() += 0.01;
  in.wrench_left.x() = in.wrench_right.x() = 4.0;
  p.rho_left = p.rho_right = 0.0;
  CRG arms(p);
  const auto a = arms.update(in);
  p.rho_left = p.rho_right = 1.0;
  CRG torso(p);
  const auto b = torso.update(in);
  check(a.valid && b.valid, "both allocation endpoints valid");
  check(a.delta_xb_final.isZero(1e-8) && b.delta_xb_final.norm() > 1e-4,
      "rho still changes torso target");
  check(a.left_wrist_acceleration_world.isApprox(b.left_wrist_acceleration_world, 1e-12),
      "torso allocation must not subtract compliance twice from total acceleration");
  check((b.delta_x_left_arm + b.delta_x_left_torso).isApprox(b.delta_xc_left_filtered, 1e-12),
      "diagnostic position decomposition retained");
  auto invalid = in;
  invalid.left_wrist.actual.position.x() = std::numeric_limits<double>::infinity();
  check(!torso.update(invalid).valid, "invalid sample rejected before filter history advances");
  const auto recovered = torso.update(in);
  check(recovered.valid && recovered.delta_ddxb.norm() < 1e-6,
      "invalid state does not poison torso derivatives on recovery");
}

void nominalFrameFollowsPlan() {
  labrob::NominalBodyMotion body;
  body.valid = true;
  body.origin.position = V3(1.0, 2.0, 0.7);
  body.origin.velocity = V3(0.1, 0.0, 0.0);
  body.origin.acceleration = V3(0.02, -0.01, 0.0);
  body.rotation = Eigen::AngleAxisd(0.3, V3::UnitZ()).toRotationMatrix();
  body.angular_velocity = V3(0.0, 0.0, 0.2);
  body.angular_acceleration = V3(0.0, 0.0, 0.05);
  const V3 initial_wrist(1.3, 2.2, 0.9);
  const V3 lever = body.rotation.transpose() * (initial_wrist - body.origin.position);
  const auto nominal = body.wrist(lever);
  check(nominal.position.isApprox(initial_wrist, 1e-12), "initial wrist anchor captured exactly");
  constexpr double h = 1e-4;
  const auto plus = body.advanced(h).wrist(lever);
  const auto minus = body.advanced(-h).wrist(lever);
  check(((plus.position - minus.position) / (2.0 * h)).isApprox(nominal.velocity, 1e-7),
      "nominal wrist velocity includes rotation");
  check(((plus.velocity - minus.velocity) / (2.0 * h)).isApprox(nominal.acceleration, 1e-7),
      "nominal acceleration includes tangential and centripetal terms");
  auto in = input();
  in.left_wrist.actual = in.left_wrist.nominal = nominal;
  CRG crg(parameters());
  const auto out = crg.update(in);
  check(out.valid && out.delta_ddxc_left.isZero() &&
      out.left_wrist_acceleration_world.isApprox(nominal.acceleration, 1e-12),
      "perfectly following nominal gait produces zero compliance correction");
  check(out.x_left_ref_world.head<3>().isApprox(
      nominal.position + in.dt * nominal.velocity + in.dt * in.dt * nominal.acceleration, 1e-12),
      "absolute prediction includes nominal motion exactly once");
}
}  // namespace

int main() {
  feedbackAndNoVirtualIntegration();
  idealPlantAndRelease();
  limitsAndInvalidFeedback();
  torsoAllocationDoesNotChangeTotalCommand();
  nominalFrameFollowsPlan();
  std::cout << "PASS: measured wrist feedback, nominal motion, allocation, release and invalid-state guards\n";
  return EXIT_SUCCESS;
}
