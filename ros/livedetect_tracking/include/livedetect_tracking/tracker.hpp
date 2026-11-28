// Links detections across frames into tracks with stable ids.
//
// A C++ port of livedetect.tracker.Tracker; test/test_golden.cpp checks that
// both give the same tracks for the same detections. Matching is by distance
// between box centres, not box overlap: the targets are a few pixels wide, and
// two boxes that small rarely overlap from one frame to the next even when they
// are the same object.

#pragma once

#include <optional>
#include <string>
#include <vector>

namespace livedetect_tracking
{

struct Detection
{
  double cx, cy, w, h;  // box centre and size, pixels
  double score;         // 0..1
  std::string label;
};

struct Track
{
  int id;
  double cx, cy, w, h;
  double vx, vy;  // pixels per second
  double score;
  std::string label;
  int hits;       // detections matched to this track so far
  bool coasting;  // true while the position is predicted, not observed
};

// Limits are in seconds, not frames, because the frame rate is not fixed: it
// falls whenever the detector is slower than the camera.
struct TrackerParams
{
  double gate_px = 20.0;     // how far a detection may be from a track's predicted position
  double gate_px_s = 450.0;  // added to the gate per second since the last frame
  int confirm_hits = 3;      // detections needed before a track is reported
  double max_coast_s = 0.5;  // how long a confirmed track survives without a detection
  double alpha = 0.6;        // how strongly a detection corrects position
  double beta = 0.3;         // ... and velocity
  double max_gap_s = 1.0;    // a pause longer than this (a reconnect) discards all tracks
};

// Constant-velocity tracker with an alpha-beta filter.
class Tracker
{
public:
  explicit Tracker(TrackerParams params = {});

  // Advance to time `t` (seconds) and return the confirmed tracks.
  std::vector<Track> update(const std::vector<Detection> & detections, double t);

  const TrackerParams & params() const {return params_;}

private:
  struct State
  {
    double cx, cy, w, h, score;
    std::string label;
    double vx = 0.0, vy = 0.0;
    int hits = 1;
    double last_seen = 0.0;  // time of the last detection matched to this track
    int id = 0;              // 0 until the track is confirmed
  };

  void correct(State & s, const Detection & d, double t);

  TrackerParams params_;
  std::vector<State> tracks_;
  std::optional<double> last_t_;
  int next_id_ = 1;
};

}  // namespace livedetect_tracking
