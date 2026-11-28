// Draws tracks onto frames. A port of livedetect.render.

#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "livedetect_tracking/follower.hpp"
#include "livedetect_tracking/tracker.hpp"

namespace livedetect_tracking
{

// The whole frame, with a box on each track and the tracking camera's window.
cv::Mat draw_overview(const cv::Mat & frame, const std::vector<Track> & tracks, const View & view);

// The tracking camera's picture: its window of the frame, enlarged to
// `out_width` pixels wide. Resampled through one affine map, so the window
// can move by fractions of a pixel and the picture glides instead of juddering.
cv::Mat draw_view(
  const cv::Mat & frame, const std::vector<Track> & tracks, const View & view, int out_width);

}  // namespace livedetect_tracking
