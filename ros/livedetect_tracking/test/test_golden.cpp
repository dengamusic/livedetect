// The C++ tracker and follower against livedetect's Python ones: the same
// detections must give the same tracks and the same view, frame by frame.
// test/data/golden.txt is written by test/make_golden.py.

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "livedetect_tracking/follower.hpp"
#include "livedetect_tracking/tracker.hpp"

using livedetect_tracking::Detection;
using livedetect_tracking::Follower;
using livedetect_tracking::Track;
using livedetect_tracking::Tracker;
using livedetect_tracking::View;

namespace
{

struct Frame
{
  double t = 0.0;
  std::vector<Detection> detections;
  bool lock = false;
  double lock_x = 0.0, lock_y = 0.0;
  std::vector<Track> tracks;
  View view{};
};

std::vector<Frame> load(const std::string & path, int & width, int & height)
{
  std::ifstream file(path);
  std::vector<Frame> frames;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream in(line);
    std::string kind;
    in >> kind;
    if (kind == "size") {
      in >> width >> height;
    } else if (kind == "frame") {
      frames.emplace_back();
      in >> frames.back().t;
    } else if (kind == "det") {
      Detection d{};
      in >> d.cx >> d.cy >> d.w >> d.h >> d.score >> d.label;
      frames.back().detections.push_back(d);
    } else if (kind == "lock") {
      frames.back().lock = true;
      in >> frames.back().lock_x >> frames.back().lock_y;
    } else if (kind == "track") {
      Track k{};
      int coasting = 0;
      in >> k.id >> k.cx >> k.cy >> k.w >> k.h >> k.vx >> k.vy >> k.score >> k.label >> k.hits >>
      coasting;
      k.coasting = coasting != 0;
      frames.back().tracks.push_back(k);
    } else if (kind == "view") {
      View & v = frames.back().view;
      in >> v.cx >> v.cy >> v.w >> v.h >> v.zoom >> v.target;
    }
  }
  return frames;
}

}  // namespace

TEST(Golden, SameTracksAndViewAsThePythonImplementation)
{
  int width = 0, height = 0;
  const auto frames = load(GOLDEN_FILE, width, height);
  ASSERT_EQ(frames.size(), 240u);

  Tracker tracker;
  Follower follower;
  constexpr double tol = 1e-6;  // pixels; std::hypot and math.hypot may differ in the last bit
  size_t compared = 0;
  for (size_t i = 0; i < frames.size(); ++i) {
    SCOPED_TRACE("frame " + std::to_string(i));
    const Frame & f = frames[i];
    if (f.lock) {
      follower.lock_at(f.lock_x, f.lock_y);
    }
    const auto tracks = tracker.update(f.detections, f.t);
    const View view = follower.update(tracks, width, height, f.t);

    ASSERT_EQ(tracks.size(), f.tracks.size());
    for (size_t k = 0; k < tracks.size(); ++k) {
      const Track & got = tracks[k];
      const Track & want = f.tracks[k];
      EXPECT_EQ(got.id, want.id);
      EXPECT_NEAR(got.cx, want.cx, tol);
      EXPECT_NEAR(got.cy, want.cy, tol);
      EXPECT_NEAR(got.w, want.w, tol);
      EXPECT_NEAR(got.h, want.h, tol);
      EXPECT_NEAR(got.vx, want.vx, tol);
      EXPECT_NEAR(got.vy, want.vy, tol);
      EXPECT_EQ(got.hits, want.hits);
      EXPECT_EQ(got.coasting, want.coasting);
      EXPECT_EQ(got.label, want.label);
      ++compared;
    }
    EXPECT_EQ(view.target, f.view.target);
    EXPECT_NEAR(view.cx, f.view.cx, tol);
    EXPECT_NEAR(view.cy, f.view.cy, tol);
    EXPECT_NEAR(view.zoom, f.view.zoom, tol);
  }
  EXPECT_EQ(compared, 618u);
}
