#pragma once

#include <TransportGrasp.hpp>
#include <memory>

namespace labrob { class WalkingData; }

namespace transport {

// A slow or absent local observer can drop an observation without delaying physics.
class LiveTelemetry {
 public:
  LiveTelemetry(const std::string& socket_path, const mjModel* model);
  ~LiveTelemetry();
  bool due(int control_tick) const;
  void publish(const mjData* data, const labrob::WalkingData& follower_plan,
               const labrob::WalkingData& leader_plan, const std::array<HandContact, 4>& contacts,
               double follower_crg_yaw, bool crg_active);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace transport
