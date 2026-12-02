#pragma once

#include "../MujocoUI.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace transport {

// GLFW stays on the main thread. The worker exclusively owns the simulation
// mjData; only the newest measured configuration crosses into the viewer.
class TransportViewer {
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<double>;

public:
    TransportViewer(mjModel* model, const mjData* initial, int box, double hz)
        : model_(model), display_(mj_makeData(model), mj_deleteData), box_(box),
          period_(std::chrono::duration_cast<Clock::duration>(Seconds(1.0 / hz))),
          pose_(initial->qpos, initial->qpos + model->nq) {
        if (!display_) throw std::runtime_error("Cannot allocate viewer state");
        mj_copyData(display_.get(), model, initial);
        ui_.reset(labrob::MujocoUI::getInstance(model, display_.get(), true));
        const auto* center = initial->xipos + 3 * box;
        camera_x_ = center[0];
        camera_y_ = center[1];
        ui_->setCameraView(center, 2.75, 100, -17);
        ui_->setRobotOpacity(1);
    }

    // Called at each control update. Never wait for GPU rendering. Pace a
    // faster-than-real-time physics run to 1x for interactive observation.
    bool publish(const mjData* data) {
        if (closed_.load(std::memory_order_relaxed)) return false;
        const auto due = started_ + std::chrono::duration_cast<Clock::duration>(Seconds(data->time));
        if (due > Clock::now()) std::this_thread::sleep_until(due);
        std::lock_guard<std::mutex> guard(mutex_);
        mju_copy(pose_.data(), data->qpos, model_->nq);
        sim_time_ = data->time;
        return true;
    }

    template<class Simulate>
    int run(Simulate simulate) {
        ui_->render();  // Warm up the GL context before starting the physics clock.
        started_ = Clock::now();
        auto worker = std::async(std::launch::async, simulate);
        auto deadline = started_, previous = started_;
        auto title_start = started_;
        int title_draws = 0, title_poses = 0;
        double title_sim_time = 0;
        std::vector<double> intervals;
        double previous_time = -1;
        size_t fresh_count = 0;
        try {
            while (worker.wait_for(Seconds(0)) != std::future_status::ready) {
                std::this_thread::sleep_until(deadline);
                {
                    std::lock_guard<std::mutex> guard(mutex_);
                    mju_copy(display_->qpos, pose_.data(), model_->nq);
                    display_->time = sim_time_;
                }
                const bool fresh = display_->time != previous_time;
                if (fresh) {
                    // This scene has rigid links, fixed eyes/lights and no flex bodies.
                    // Computing only poses avoids rerunning contacts and solvers for display.
                    mj_kinematics(model_, display_.get());
                    mj_comPos(model_, display_.get());
                    mj_camlight(model_, display_.get());
                    const auto* center = display_->xipos + 3 * box_;
                    // Follow slow translation without magnifying side-to-side gait sway.
                    const double dx = .025 * (center[0] - camera_x_);
                    const double dy = .025 * (center[1] - camera_y_);
                    camera_x_ += dx;
                    camera_y_ += dy;
                    ui_->translateCamera(dx, dy);
                }
                ui_->render();
                const auto now = Clock::now();
                ++title_draws;
                title_poses += fresh;
                const double title_seconds = Seconds(now - title_start).count();
                if (title_seconds >= 1) {
                    char title[128];
                    std::snprintf(title, sizeof(title),
                        "Dual G1 transport   |   %.0f FPS   |   %.0f new poses/s   |   simulation %.2fx",
                        title_draws / title_seconds, title_poses / title_seconds,
                        (display_->time - title_sim_time) / title_seconds);
                    ui_->setWindowTitle(title);
                    title_start = now;
                    title_draws = title_poses = 0;
                    title_sim_time = display_->time;
                }
                if (previous - started_ >= std::chrono::milliseconds(500)) {
                    intervals.push_back(Seconds(now - previous).count());
                    fresh_count += fresh;
                }
                previous_time = display_->time;
                previous = now;
                deadline = std::max(deadline + period_, now);
                if (ui_->windowShouldClose()) {
                    closed_.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        } catch (...) {
            closed_.store(true, std::memory_order_relaxed);
            throw;
        }
        mjr_finish();
        const int status = worker.get();
        const double wall_time = Seconds(Clock::now() - started_).count();
        std::cerr << "Native viewer: simulated_s=" << sim_time_ << " wall_s=" << wall_time
                  << " realtime_factor=" << sim_time_ / wall_time
                  << " target_hz=" << 1.0 / Seconds(period_).count();
        if (!intervals.empty()) {
            double elapsed = 0;
            size_t late = 0;
            for (double interval : intervals) {
                elapsed += interval;
                late += interval > 1.0 / 60.0;
            }
            std::sort(intervals.begin(), intervals.end());
            auto percentile_ms = [&](double p) {
                return 1000 * intervals[static_cast<size_t>(std::ceil(p * intervals.size())) - 1];
            };
            std::cerr << " frames=" << intervals.size() << " render_hz=" << intervals.size() / elapsed
                      << " fresh_pose_hz=" << fresh_count / elapsed
                      << " p95_ms=" << percentile_ms(.95) << " p99_ms=" << percentile_ms(.99)
                      << " max_ms=" << 1000 * intervals.back()
                      << " gaps_over_16.67ms=" << late;
        }
        std::cerr << '\n';
        const char* hold = std::getenv("G1_DUAL_HOLD_FINAL");
        if (status == 0 && hold && hold[0] == '1' && !ui_->windowShouldClose()) {
            // The final control tick may arrive between two drawings. Publish
            // its exact measured pose to the display before waiting for input.
            mju_copy(display_->qpos, pose_.data(), model_->nq);
            display_->time = sim_time_;
            mj_kinematics(model_, display_.get());
            mj_comPos(model_, display_.get());
            mj_camlight(model_, display_.get());
            char title[128];
            std::snprintf(title, sizeof(title),
                          "Dual G1 transport   |   Finished at %.2f s   |   Close either window to exit", sim_time_);
            ui_->setWindowTitle(title);
            while (!ui_->windowShouldClose()) {
                ui_->render();
                ui_->waitForInput();
            }
        }
        return status;
    }

private:
    mjModel* model_;
    std::unique_ptr<mjData, decltype(&mj_deleteData)> display_;
    std::unique_ptr<labrob::MujocoUI> ui_;
    int box_;
    Clock::duration period_;
    std::vector<mjtNum> pose_;
    std::mutex mutex_;
    std::atomic<bool> closed_{false};
    Clock::time_point started_;
    double sim_time_ = 0, camera_x_ = 0, camera_y_ = 0;
};
} // namespace transport
