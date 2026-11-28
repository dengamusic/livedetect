#include <gtest/gtest.h>

#include <vector>

#include "livedetect_tracking/tracker.hpp"

using livedetect_tracking::Detection;
using livedetect_tracking::Tracker;

namespace
{

Detection at(double x, double y)
{
  return Detection{x, y, 6.0, 6.0, 0.9, "drone"};
}

constexpr double kFrame = 1.0 / 30.0;

}  // namespace

TEST(Tracker, ReportsATrackOnlyAfterThreeDetections)
{
  Tracker tracker;
  EXPECT_TRUE(tracker.update({at(100, 100)}, 0 * kFrame).empty());
  EXPECT_TRUE(tracker.update({at(101, 100)}, 1 * kFrame).empty());
  const auto tracks = tracker.update({at(102, 100)}, 2 * kFrame);
  ASSERT_EQ(tracks.size(), 1u);
  EXPECT_EQ(tracks[0].id, 1);
  EXPECT_EQ(tracks[0].hits, 3);
  EXPECT_FALSE(tracks[0].coasting);
  EXPECT_EQ(tracks[0].label, "drone");
}

TEST(Tracker, NoiseThatDoesNotRepeatNeverBecomesATrack)
{
  Tracker tracker;
  for (int i = 0; i < 30; ++i) {
    // A detection somewhere new every frame, far from the last one.
    EXPECT_TRUE(tracker.update({at(20.0 + 50 * (i % 10), 30.0 + 40 * (i % 7))}, i * kFrame).empty());
  }
}

TEST(Tracker, LearnsTheVelocityOfATargetMovingSteadily)
{
  Tracker tracker;
  std::vector<livedetect_tracking::Track> tracks;
  for (int i = 0; i < 60; ++i) {
    tracks = tracker.update({at(100 + 3.0 * i, 200 - 1.5 * i)}, i * kFrame);  // 90, -45 px/s
  }
  ASSERT_EQ(tracks.size(), 1u);
  EXPECT_NEAR(tracks[0].vx, 90.0, 1.0);
  EXPECT_NEAR(tracks[0].vy, -45.0, 1.0);
  EXPECT_NEAR(tracks[0].cx, 100 + 3.0 * 59, 0.5);
}

TEST(Tracker, CoastsOnItsPredictionThenGivesUp)
{
  Tracker tracker;
  int i = 0;
  for (; i < 10; ++i) {
    tracker.update({at(100 + 3.0 * i, 100)}, i * kFrame);
  }
  // Unseen for 0.2 s: still there, predicted along its path.
  std::vector<livedetect_tracking::Track> tracks;
  for (int k = 0; k < 6; ++k, ++i) {
    tracks = tracker.update({}, i * kFrame);
  }
  ASSERT_EQ(tracks.size(), 1u);
  EXPECT_TRUE(tracks[0].coasting);
  EXPECT_NEAR(tracks[0].cx, 100 + 3.0 * (i - 1), 2.0);
  // Seen again where the prediction says: the same track, not a new one.
  tracks = tracker.update({at(100 + 3.0 * i, 100)}, i * kFrame);
  ASSERT_EQ(tracks.size(), 1u);
  EXPECT_EQ(tracks[0].id, 1);
  EXPECT_FALSE(tracks[0].coasting);
  // Unseen for longer than max_coast_s (0.5 s): gone.
  for (int k = 0; k < 20; ++k) {
    tracks = tracker.update({}, (++i) * kFrame);
  }
  EXPECT_TRUE(tracks.empty());
}

TEST(Tracker, ALongPauseDiscardsEveryTrack)
{
  Tracker tracker;
  for (int i = 0; i < 5; ++i) {
    tracker.update({at(100, 100)}, i * kFrame);
  }
  // 2 s without a frame (a reconnect): the old track is not continued.
  EXPECT_TRUE(tracker.update({at(100, 100)}, 2.0 + 5 * kFrame).empty());
}

TEST(Tracker, TwoTargetsKeepTheirOwnIds)
{
  Tracker tracker;
  auto id_of_upper = [](const std::vector<livedetect_tracking::Track> & tracks) {
      return tracks[0].cy < tracks[1].cy ? tracks[0].id : tracks[1].id;
    };
  std::vector<livedetect_tracking::Track> tracks;
  int upper = 0;
  for (int i = 0; i < 40; ++i) {
    tracks = tracker.update({at(100 + 4.0 * i, 100), at(400 - 4.0 * i, 300)}, i * kFrame);
    if (i == 2) {
      ASSERT_EQ(tracks.size(), 2u);
      EXPECT_NE(tracks[0].id, tracks[1].id);
      upper = id_of_upper(tracks);
    }
  }
  ASSERT_EQ(tracks.size(), 2u);
  EXPECT_EQ(id_of_upper(tracks), upper);
}
