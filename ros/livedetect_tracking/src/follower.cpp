#include "livedetect_tracking/follower.hpp"

#include <algorithm>
#include <cmath>

namespace livedetect_tracking
{
namespace
{

// How far to move this frame: go along with the target, then close part of
// the rest. The target moved `aim_velocity * dt` since the last frame and
// `aim` already includes that. Moving the same distance keeps the error where
// it was; `gain` of that error is then removed.
double step(double position, double aim, double aim_velocity, double dt, double gain)
{
  const double along = aim_velocity * dt;
  return along + (aim - (position + along)) * gain;
}

double limited(double value, double limit)
{
  return std::clamp(value, -limit, limit);
}

}  // namespace

Follower::Follower(FollowerParams params)
: params_(params) {}

void Follower::lock_at(double x, double y)
{
  std::lock_guard<std::mutex> lock(mutex_);
  requested_ = std::make_pair(x, y);
}

View Follower::update(const std::vector<Track> & tracks, int width, int height, double t)
{
  if (!last_t_) {
    cx_ = width / 2.0;
    cy_ = height / 2.0;
  }
  // A long gap (a reconnect) is not a reason for one enormous step.
  const double dt = last_t_ ? std::min(std::max(t - *last_t_, 0.0), 0.5) : 0.0;
  last_t_ = t;

  double aim_x, aim_y, aim_vx = 0.0, aim_vy = 0.0, aim_zoom;
  const Track * target = choose(tracks);
  if (target != nullptr) {
    lost_at_.reset();
    aim_x = target->cx;
    aim_y = target->cy;
    aim_vx = target->vx;
    aim_vy = target->vy;
    // Fit the target's height, or its width if it is wider than the view's shape.
    const double window_h =
      std::max(target->h, target->w * height / static_cast<double>(width)) / params_.fill;
    aim_zoom = std::min(std::max(height / std::max(window_h, 1.0), 1.0), params_.max_zoom);
  } else {
    if (!lost_at_) {
      lost_at_ = t;
    }
    if (t - *lost_at_ < params_.hold_s) {  // it may come straight back
      aim_x = cx_;
      aim_y = cy_;
      aim_zoom = zoom_;
    } else {  // give up and look at everything again
      aim_x = width / 2.0;
      aim_y = height / 2.0;
      aim_zoom = 1.0;
    }
  }

  // 1 - exp(-dt / T) is the share of the error a first-order system closes in
  // dt. Unlike dt / T it cannot exceed 1, so a slow frame rate makes the view
  // sluggish but never makes it overshoot.
  const double gain = 1.0 - std::exp(-dt / params_.pan_time_s);
  const double limit = params_.max_pan * width * dt;
  cx_ += limited(step(cx_, aim_x, aim_vx, dt, gain), limit);
  cy_ += limited(step(cy_, aim_y, aim_vy, dt, gain), limit);
  // Zoom is a ratio, so it is eased in logarithms: 1x -> 2x takes as long as 2x -> 4x.
  const double zoom_gain = 1.0 - std::exp(-dt / params_.zoom_time_s);
  zoom_ *= std::pow(aim_zoom / zoom_, zoom_gain);

  // The window cannot leave the frame, as a mount cannot turn past its stops.
  const double w = width / zoom_;
  const double h = height / zoom_;
  cx_ = std::min(std::max(cx_, w / 2.0), width - w / 2.0);
  cy_ = std::min(std::max(cy_, h / 2.0), height - h / 2.0);
  return View{cx_, cy_, w, h, zoom_, target != nullptr ? target->id : -1};
}

const Track * Follower::choose(const std::vector<Track> & tracks)
{
  std::optional<std::pair<double, double>> requested;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    requested.swap(requested_);
  }
  if (requested && !tracks.empty()) {
    const auto [x, y] = *requested;
    const auto nearest = std::min_element(
      tracks.begin(), tracks.end(), [x = x, y = y](const Track & a, const Track & b) {
        return std::hypot(a.cx - x, a.cy - y) < std::hypot(b.cx - x, b.cy - y);
      });
    target_ = nearest->id;
  }
  for (const auto & track : tracks) {
    if (track.id == target_) {
      return &track;  // stay on it, also while it is coasting
    }
  }
  // No target, or it is gone: take the track seen most often, which is the one
  // least likely to be a false alarm.
  const Track * best = nullptr;
  for (const auto & track : tracks) {
    if (!track.coasting && (best == nullptr || track.hits > best->hits)) {
      best = &track;
    }
  }
  target_ = best != nullptr ? best->id : -1;
  return best;
}

PanTilt pan_tilt(double u, double v, double fx, double fy, double cx, double cy)
{
  const double x = (u - cx) / fx;  // the ray through (u, v), at unit depth
  const double y = (v - cy) / fy;
  return PanTilt{std::atan2(x, 1.0), std::atan2(y, std::hypot(x, 1.0))};
}

}  // namespace livedetect_tracking
