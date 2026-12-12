#include "sonar/live/adaptive_depth.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {
using sonar::live::experimental::select_depth_knots;
using Indices = std::vector<std::size_t>;
using Values = std::vector<double>;

TEST(AdaptiveDepth, NonuniformDepthsAndAllProfilesShareOneSelection) {
  const Values depth{0, 1, 3, 4, 8};
  const Values speed{1500, 1501, 1503, 1504, 1508, 1501, 1502, 1504, 1503, 1499};
  const auto selected = select_depth_knots(depth, speed, 0.0);
  EXPECT_EQ(selected.indices, (Indices{0, 2, 4}));
  EXPECT_EQ(selected.max_speed_error, 0.0);
}

TEST(AdaptiveDepth, InclusiveToleranceAndEndpoints) {
  const Values depth{0, 5, 10};
  const Values speed{1500, 1499.75, 1500};
  const auto selected = select_depth_knots(depth, speed, 0.25);
  EXPECT_EQ(selected.indices, (Indices{0, 2}));
  EXPECT_EQ(selected.max_speed_error, 0.25);
  EXPECT_EQ(select_depth_knots(depth, speed, std::nextafter(0.25, 0.0)).indices, (Indices{0, 1, 2}));
  EXPECT_EQ(select_depth_knots(Values{1, 2}, Values{1500, 1500}, 0.0).indices, (Indices{0, 1}));
}

TEST(AdaptiveDepth, EqualCostUsesEarliestPredecessor) {
  const Values depth{0, 1, 2, 3};
  const Values speed{1500, 1501, 1501, 1500};
  // Either interior knot suffices and both omissions would exceed the bound.
  const auto selected = select_depth_knots(depth, speed, 0.5);
  EXPECT_EQ(selected.indices, (Indices{0, 1, 3}));
  EXPECT_EQ(selected.max_speed_error, 0.5);
}

TEST(AdaptiveDepth, RejectsMalformedInputs) {
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  const Values depth{0, 1}, speed{1480, 1500};
  for (double bad : {-1.0, inf, nan}) {
    EXPECT_THROW(select_depth_knots(depth, speed, bad), std::invalid_argument);
  }
  for (const Values& bad : std::vector<Values>{{}, {0}, {0, 0}, {1, 0}, {0, inf}, {nan, 1}, {0, nan, 1}}) {
    EXPECT_THROW(select_depth_knots(bad, speed, 0.0), std::invalid_argument);
  }
  for (const Values& bad : std::vector<Values>{{}, {1}, {1, 2, 3}, {1, 0}, {-1, 1}, {1, nan}, {inf, 1}}) {
    EXPECT_THROW(select_depth_knots(depth, bad, 0.0), std::invalid_argument);
  }
}

// Evaluate each candidate independently of the shortest-path algorithm.
double max_error(const Values& z, const Values& speed, const Indices& knots) {
  double worst = 0.0;
  for (std::size_t p = 1; p < knots.size(); ++p) {
    const auto i = knots[p - 1], j = knots[p];
    for (std::size_t row = 0; row < speed.size(); row += z.size()) {
      const double slope = (speed[row + j] - speed[row + i]) / (z[j] - z[i]);
      for (auto k = i + 1; k < j; ++k) {
        const double predicted = speed[row + i] + slope * (z[k] - z[i]);
        worst = std::max(worst, std::abs(predicted - speed[row + k]));
      }
    }
  }
  return worst;
}

TEST(AdaptiveDepth, MatchesExhaustiveMinimumForSmallSections) {
  const Values z{0, 1, 3, 6, 9, 14, 20, 25, 29};
  std::mt19937 rng(420);
  for (int sample = 0; sample < 32; ++sample) {
    Values speed(z.size() * 2);
    for (auto& value : speed) value = 1495.0 + static_cast<double>(rng() % 10);
    for (double tolerance : {0.0, 1.13, 2.89, 5.37, 10.0}) {
      std::size_t minimum = z.size();
      for (unsigned mask = 0; mask < (1u << (z.size() - 2)); ++mask) {
        Indices trial{0};
        for (std::size_t i = 1; i + 1 < z.size(); ++i) {
          if (mask & (1u << (i - 1))) trial.push_back(i);
        }
        trial.push_back(z.size() - 1);
        if (max_error(z, speed, trial) <= tolerance) minimum = std::min(minimum, trial.size());
      }
      const auto selected = select_depth_knots(z, speed, tolerance);
      ASSERT_EQ(selected.indices.size(), minimum);
      ASSERT_EQ(selected.indices.front(), 0u);
      ASSERT_EQ(selected.indices.back(), z.size() - 1);
      ASSERT_TRUE(std::is_sorted(selected.indices.begin(), selected.indices.end()));
      EXPECT_LE(selected.max_speed_error, tolerance);
      EXPECT_NEAR(max_error(z, speed, selected.indices), selected.max_speed_error, 1e-11);
    }
  }
}
}  // namespace
