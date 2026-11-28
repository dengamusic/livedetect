#include "livedetect_tracking/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include <opencv2/imgproc.hpp>

namespace livedetect_tracking
{
namespace
{

const cv::Scalar kLive(60, 200, 60);         // BGR green: seen in this frame
const cv::Scalar kCoasting(160, 160, 160);   // grey: position is predicted
const cv::Scalar kWindow(255, 255, 255);     // white: what the tracking camera is looking at
constexpr double kMinBox = 14.0;  // pixels; a 5-pixel target needs a box the eye can find
constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;

std::string label(const Track & t)
{
  char buffer[128];
  std::snprintf(buffer, sizeof(buffer), "#%d %s %.2f", t.id, t.label.c_str(), t.score);
  return buffer;
}

// Four corners instead of a full box: marks the target without covering it.
void corner_brackets(cv::Mat & image, cv::Point2d p0, cv::Point2d p1, const cv::Scalar & colour)
{
  const int arm = static_cast<int>(std::max(6.0, std::min(p1.x - p0.x, p1.y - p0.y) / 4.0));
  const double xs[2] = {p0.x, p1.x}, ys[2] = {p0.y, p1.y};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      const cv::Point corner(static_cast<int>(xs[i]), static_cast<int>(ys[j]));
      const int dx = i == 0 ? arm : -arm, dy = j == 0 ? arm : -arm;
      cv::line(image, corner, corner + cv::Point(dx, 0), colour, 2, cv::LINE_AA);
      cv::line(image, corner, corner + cv::Point(0, dy), colour, 2, cv::LINE_AA);
    }
  }
}

void caption(cv::Mat & image, const std::string & text)
{
  int baseline = 0;
  const cv::Size size = cv::getTextSize(text, kFont, 0.5, 1, &baseline);
  cv::rectangle(image, {0, 0}, {size.width + 12, size.height + 12}, cv::Scalar(0, 0, 0), -1);
  cv::putText(
    image, text, {6, size.height + 6}, kFont, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

}  // namespace

cv::Mat draw_overview(const cv::Mat & frame, const std::vector<Track> & tracks, const View & view)
{
  cv::Mat image = frame.clone();
  if (view.zoom > 1.05) {  // at 1x the window is the frame itself
    const cv::Point p0(view.cx - view.w / 2, view.cy - view.h / 2);
    const cv::Point p1(view.cx + view.w / 2, view.cy + view.h / 2);
    cv::rectangle(image, p0, p1, cv::Scalar(0, 0, 0), 3);
    cv::rectangle(image, p0, p1, kWindow, 1);
  }
  for (const auto & t : tracks) {
    const cv::Scalar & colour = t.coasting ? kCoasting : kLive;
    const double half_w = std::max(t.w, kMinBox) / 2, half_h = std::max(t.h, kMinBox) / 2;
    const cv::Point p0(t.cx - half_w, t.cy - half_h), p1(t.cx + half_w, t.cy + half_h);
    cv::rectangle(image, p0, p1, colour, 2);
    // Label: dark text on a filled tab, readable against sky and clouds alike.
    const std::string text = label(t);
    int baseline = 0;
    const cv::Size size = cv::getTextSize(text, kFont, 0.5, 1, &baseline);
    const int tab_top = std::max(p0.y - size.height - 8, 0);
    cv::rectangle(
      image, {p0.x - 1, tab_top}, {p0.x + size.width + 6, tab_top + size.height + 8}, colour, -1);
    cv::putText(
      image, text, {p0.x + 3, tab_top + size.height + 4}, kFont, 0.5, cv::Scalar(0, 0, 0), 1,
      cv::LINE_AA);
  }
  return image;
}

cv::Mat draw_view(
  const cv::Mat & frame, const std::vector<Track> & tracks, const View & view, int out_width)
{
  const int out_height =
    static_cast<int>(std::lround(out_width * frame.rows / static_cast<double>(frame.cols) / 2)) * 2;
  // One affine map takes frame pixels to view pixels (pixel centres at +0.5).
  const double scale = out_width / view.w;
  const double left = view.cx - view.w / 2, top = view.cy - view.h / 2;
  const cv::Matx23d to_view(
    scale, 0, scale * (0.5 - left) - 0.5,
    0, scale, scale * (0.5 - top) - 0.5);
  cv::Mat out;
  cv::warpAffine(
    frame, out, to_view, {out_width, out_height}, scale > 1 ? cv::INTER_CUBIC : cv::INTER_AREA,
    cv::BORDER_REPLICATE);

  std::string status = "SEARCHING";
  for (const auto & t : tracks) {
    if (t.id != view.target) {
      continue;
    }
    status = (t.coasting ? "PREDICTED #" : "LOCKED #") + std::to_string(t.id);
    const cv::Scalar & colour = t.coasting ? kCoasting : kLive;
    const double half_w = std::max(t.w, kMinBox) * scale / 2 + 6;
    const double half_h = std::max(t.h, kMinBox) * scale / 2 + 6;
    const double cx = (t.cx - left) * scale, cy = (t.cy - top) * scale;
    corner_brackets(out, {cx - half_w, cy - half_h}, {cx + half_w, cy + half_h}, colour);
  }
  char zoom[32];
  std::snprintf(zoom, sizeof(zoom), "  %.1fx", view.zoom);
  caption(out, status + zoom);
  return out;
}

}  // namespace livedetect_tracking
