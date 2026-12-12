// Offline experiment only. See docs/tasks/D420_ADAPTIVE_DEPTH.md.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace sonar::live::experimental {

struct DepthSelection {
  std::vector<std::size_t> indices;  ///< Retained depth indices in ascending order, including both endpoints.
  double max_speed_error;            ///< Largest absolute reconstruction error at an input knot, m/s.
};

/// Select a shortest subsequence of the depth grid for piecewise linear interpolation (ours).
/// Depths in metres must increase strictly. Speed is a sequence of complete profiles in m/s,
/// with depth varying fastest. A single selection must fit every profile within tolerance_m_s.
/// Only the speed values are bounded. Gradients and downstream outputs may change.
inline DepthSelection select_depth_knots(std::span<const double> depth, std::span<const double> speed,
                                         double tolerance_m_s) {
  const std::size_t n = depth.size();
  if (!std::isfinite(tolerance_m_s) || tolerance_m_s < 0.0) {
    throw std::invalid_argument("select_depth_knots: tolerance must be finite and nonnegative");
  }
  if (n < 2 || !std::isfinite(depth.back() - depth.front())) {
    throw std::invalid_argument("select_depth_knots: need at least two depths with finite span");
  }
  for (std::size_t i = 1; i < n; ++i) {
    if (!(depth[i] > depth[i - 1])) {
      throw std::invalid_argument("select_depth_knots: depths must increase strictly");
    }
  }
  if (speed.empty() || speed.size() % n != 0) {
    throw std::invalid_argument("select_depth_knots: need complete profiles on the same depth grid");
  }
  for (double c : speed) {
    if (!std::isfinite(c) || c <= 0.0) {
      throw std::invalid_argument("select_depth_knots: speeds must be finite and positive");
    }
  }

  // Shortest path from 0 to n-1. An edge i -> j exists when the interpolant
  // between these two original knots fits every interior value of every row.
  // Adjacent knots always fit. Equal-cost choices keep the earliest predecessor.
  struct Prefix {
    std::size_t intervals, previous;
    double error;
  };
  std::vector<Prefix> best(n, {n, 0, 0.0});
  best[0].intervals = 0;
  for (std::size_t j = 1; j < n; ++j) {
    for (std::size_t i = 0; i < j; ++i) {
      if (best[i].intervals + 1 >= best[j].intervals) continue;
      double error = best[i].error;
      for (auto k = i + 1; k < j && error <= tolerance_m_s; ++k) {
        const double fraction = (depth[k] - depth[i]) / (depth[j] - depth[i]);
        for (std::size_t row = 0; row < speed.size(); row += n) {
          const double value = std::lerp(speed[row + i], speed[row + j], fraction);
          error = std::max(error, std::abs(value - speed[row + k]));
          if (error > tolerance_m_s) break;
        }
      }
      if (error <= tolerance_m_s) best[j] = {best[i].intervals + 1, i, error};
    }
  }
  DepthSelection result{{}, best.back().error};
  for (auto j = n - 1; j > 0; j = best[j].previous) result.indices.push_back(j);
  result.indices.push_back(0);
  std::reverse(result.indices.begin(), result.indices.end());
  return result;
}

}  // namespace sonar::live::experimental
