// A tracking camera: a window that keeps one track in the middle of its view.
//
// A C++ port of livedetect.follow.Follower. A real tracking camera sits on a
// motorised mount with a zoom lens; here the mount is a window that moves over
// the frame and the lens is the size of that window. The control law is the
// one a mount needs:
//
//     pan rate = error / time constant + target velocity,  limited to a top speed

#pragma once

#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "livedetect_tracking/tracker.hpp"

namespace livedetect_tracking
{

struct View
{
  double cx, cy;  // centre of the window, frame pixels
  double w, h;    // size of the window, frame pixels
  double zoom;    // frame width / window width
  int target;     // id of the track being followed, -1 while searching
};

struct FollowerParams
{
  double fill = 0.25;        // share of the view's height the target should take up
  double max_zoom = 6.0;     // closest zoom; 6 shows a sixth of the frame's width
  double pan_time_s = 0.25;  // time constant of the pan; smaller is snappier
  double zoom_time_s = 0.8;  // time constant of the zoom; slow, so box jitter does not pump it
  double max_pan = 1.5;      // top pan speed, frame widths per second
  double hold_s = 1.0;       // after losing the target, wait this long before zooming out
};

class Follower
{
public:
  explicit Follower(FollowerParams params = {});

  // Follow the track nearest to this point of the frame. Safe from any thread.
  void lock_at(double x, double y);

  // Advance to time `t` (seconds) and return where the view is now.
  View update(const std::vector<Track> & tracks, int width, int height, double t);

private:
  const Track * choose(const std::vector<Track> & tracks);

  FollowerParams params_;
  std::mutex mutex_;
  std::optional<std::pair<double, double>> requested_;  // a click, not yet acted on
  int target_ = -1;
  std::optional<double> lost_at_;
  std::optional<double> last_t_;
  double cx_ = 0.0, cy_ = 0.0, zoom_ = 1.0;
};

// Pan and tilt, in radians, that turn a pinhole camera's optical axis onto the
// ray through pixel (u, v). Optical frame: x right, y down, z forward; pan is
// about y (positive to the right), then tilt about the panned x (positive down).
struct PanTilt
{
  double pan, tilt;
};
PanTilt pan_tilt(double u, double v, double fx, double fy, double cx, double cy);

}  // namespace livedetect_tracking
