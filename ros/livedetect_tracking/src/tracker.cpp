#include "livedetect_tracking/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

namespace livedetect_tracking
{

Tracker::Tracker(TrackerParams params)
: params_(std::move(params)) {}

std::vector<Track> Tracker::update(const std::vector<Detection> & detections, double t)
{
  double dt = last_t_ ? t - *last_t_ : 0.0;
  if (dt < 0.0 || dt > params_.max_gap_s) {
    tracks_.clear();
    dt = 0.0;
  }
  last_t_ = t;

  // 1. Predict where each track is now.
  for (auto & s : tracks_) {
    s.cx += s.vx * dt;
    s.cy += s.vy * dt;
  }

  // 2. Match tracks to detections, closest pair first.
  std::vector<std::tuple<double, size_t, size_t>> pairs;
  for (size_t ti = 0; ti < tracks_.size(); ++ti) {
    const auto & s = tracks_[ti];
    const double gate = params_.gate_px + params_.gate_px_s * dt + 0.5 * std::max(s.w, s.h);
    for (size_t di = 0; di < detections.size(); ++di) {
      const double distance = std::hypot(detections[di].cx - s.cx, detections[di].cy - s.cy);
      if (distance <= gate) {
        pairs.emplace_back(distance, ti, di);
      }
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<bool> track_matched(tracks_.size(), false);
  std::vector<bool> detection_matched(detections.size(), false);
  for (const auto & [distance, ti, di] : pairs) {
    if (track_matched[ti] || detection_matched[di]) {
      continue;
    }
    track_matched[ti] = detection_matched[di] = true;
    correct(tracks_[ti], detections[di], t);
  }

  // 3. Tracks with no detection coast on their prediction, then die. An
  //    unconfirmed one dies at once: noise rarely repeats in the same place.
  std::vector<State> survivors;
  survivors.reserve(tracks_.size());
  for (size_t ti = 0; ti < tracks_.size(); ++ti) {
    const auto & s = tracks_[ti];
    if (!track_matched[ti]) {
      const bool confirmed = s.id != 0;
      if (!confirmed || t - s.last_seen > params_.max_coast_s) {
        continue;
      }
    }
    survivors.push_back(s);
  }
  tracks_ = std::move(survivors);

  // 4. Detections with no track start a new, unconfirmed one.
  for (size_t di = 0; di < detections.size(); ++di) {
    if (!detection_matched[di]) {
      const auto & d = detections[di];
      State s{d.cx, d.cy, d.w, d.h, d.score, d.label};
      s.last_seen = t;
      tracks_.push_back(std::move(s));
    }
  }

  std::vector<Track> out;
  for (const auto & s : tracks_) {
    if (s.id != 0) {
      out.push_back(
        Track{s.id, s.cx, s.cy, s.w, s.h, s.vx, s.vy, s.score, s.label, s.hits, s.last_seen < t});
    }
  }
  return out;
}

void Tracker::correct(State & s, const Detection & d, double t)
{
  const double rx = d.cx - s.cx;  // how wrong the prediction was
  const double ry = d.cy - s.cy;
  s.cx += params_.alpha * rx;
  s.cy += params_.alpha * ry;
  // The error built up since the last detection, which is longer than one
  // frame if the track was coasting. Dividing by the frame time instead would
  // turn every re-acquired target into a burst of false speed.
  const double elapsed = t - s.last_seen;
  if (elapsed > 0.0) {
    s.vx += params_.beta * rx / elapsed;
    s.vy += params_.beta * ry / elapsed;
  }
  s.w += params_.alpha * (d.w - s.w);
  s.h += params_.alpha * (d.h - s.h);
  s.score = d.score;
  s.label = d.label;
  s.hits += 1;
  s.last_seen = t;
  if (s.id == 0 && s.hits >= params_.confirm_hits) {
    s.id = next_id_++;
  }
}

}  // namespace livedetect_tracking
