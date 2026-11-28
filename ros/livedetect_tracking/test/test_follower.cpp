#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "livedetect_tracking/follower.hpp"

using livedetect_tracking::Follower;
using livedetect_tracking::pan_tilt;
using livedetect_tracking::Track;
using livedetect_tracking::View;

namespace
{

constexpr int kWidth = 960, kHeight = 540;
constexpr double kFrame = 1.0 / 30.0;

Track track(int id, double x, double y, double size = 20.0, int hits = 10)
{
  return Track{id, x, y, size, size, 0.0, 0.0, 0.9, "drone", hits, false};
}

View run(Follower & follower, const std::vector<Track> & tracks, double from, double seconds)
{
  View view{};
  for (double t = from; t < from + seconds; t += kFrame) {
    view = follower.update(tracks, kWidth, kHeight, t);
  }
  return view;
}

}  // namespace

TEST(Follower, LooksAtTheWholeFrameWhileThereIsNothingToFollow)
{
  Follower follower;
  const View view = run(follower, {}, 0.0, 1.0);
  EXPECT_EQ(view.target, -1);
  EXPECT_DOUBLE_EQ(view.zoom, 1.0);
  EXPECT_DOUBLE_EQ(view.cx, kWidth / 2.0);
  EXPECT_DOUBLE_EQ(view.cy, kHeight / 2.0);
}

TEST(Follower, CentresAndZoomsOntoATrack)
{
  Follower follower;
  // A 20-pixel target should fill a quarter of the view's height: 80 of 540
  // pixels, a zoom of 6.75, limited to max_zoom 6.
  const View view = run(follower, {track(1, 600, 300)}, 0.0, 5.0);
  EXPECT_EQ(view.target, 1);
  EXPECT_NEAR(view.cx, 600, 1.0);
  EXPECT_NEAR(view.cy, 300, 1.0);
  EXPECT_NEAR(view.zoom, 6.0, 0.05);
  EXPECT_NEAR(view.w, kWidth / view.zoom, 1e-9);
}

TEST(Follower, TheWindowNeverLeavesTheFrame)
{
  Follower follower;
  const View view = run(follower, {track(1, 5, 5)}, 0.0, 5.0);
  EXPECT_GE(view.cx - view.w / 2, 0.0);
  EXPECT_GE(view.cy - view.h / 2, 0.0);
}

TEST(Follower, PansNoFasterThanItsTopSpeed)
{
  Follower follower;
  follower.update({}, kWidth, kHeight, 0.0);
  const View view = follower.update({track(1, 900, 270)}, kWidth, kHeight, kFrame);
  // 1.5 frame widths per second, for one frame.
  EXPECT_LE(view.cx - kWidth / 2.0, 1.5 * kWidth * kFrame + 1e-9);
}

TEST(Follower, PrefersTheTrackSeenMostOftenUntilAskedForAnother)
{
  Follower follower;
  const std::vector<Track> tracks{track(1, 200, 200, 20, 4), track(2, 700, 300, 20, 40)};
  EXPECT_EQ(run(follower, tracks, 0.0, 0.5).target, 2);
  follower.lock_at(210, 190);
  EXPECT_EQ(run(follower, tracks, 0.5, 0.5).target, 1);
}

TEST(Follower, HoldsAfterLosingTheTargetThenZoomsOut)
{
  Follower follower;
  const View locked = run(follower, {track(1, 600, 300)}, 0.0, 3.0);
  const View held = run(follower, {}, 3.0, 0.5);  // within hold_s
  EXPECT_EQ(held.target, -1);
  EXPECT_NEAR(held.zoom, locked.zoom, 1e-6);
  const View searching = run(follower, {}, 3.5, 6.0);
  EXPECT_NEAR(searching.zoom, 1.0, 0.01);
}

TEST(PanTilt, IsZeroOnTheOpticalAxis)
{
  const auto angles = pan_tilt(480, 270, 800, 800, 480, 270);
  EXPECT_DOUBLE_EQ(angles.pan, 0.0);
  EXPECT_DOUBLE_EQ(angles.tilt, 0.0);
}

TEST(PanTilt, TurnsRightAndDownTowardsAPixelRightAndBelow)
{
  // fx = 480 puts the right edge of a 960-pixel image at 45 degrees.
  const auto right = pan_tilt(960, 270, 480, 480, 480, 270);
  EXPECT_NEAR(right.pan, M_PI / 4, 1e-12);
  EXPECT_NEAR(right.tilt, 0.0, 1e-12);
  const auto corner = pan_tilt(960, 540, 480, 480, 480, 270);
  EXPECT_GT(corner.pan, 0.0);
  EXPECT_GT(corner.tilt, 0.0);
  // The turned axis is the ray through the pixel: (cos t sin p, sin t, cos t cos p)
  // is parallel to (1, 270 / 480, 1).
  const double x = std::cos(corner.tilt) * std::sin(corner.pan);
  const double y = std::sin(corner.tilt);
  const double z = std::cos(corner.tilt) * std::cos(corner.pan);
  EXPECT_NEAR(x / z, 1.0, 1e-12);
  EXPECT_NEAR(y / z, 270.0 / 480.0, 1e-12);
}
