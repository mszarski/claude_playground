// Standalone CPU comparison for SectionRayFan. Build this file against each
// revision of raytrace.cpp with the same compiler (docs/tasks/D420_VALIDATION.md).
// Only fan construction is timed. Compare stdout byte for byte between builds.
#include <algorithm>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "sonar/live/raytrace.hpp"

int main() {
  using namespace sonar::live;
  std::mt19937 generator(3499);
  std::uniform_real_distribution<double> noise(-1., 1.);
  const std::vector<double> r{0., 135., 396., 510., 803., 932., 1290.};
  const std::vector<double> z{0., 5., 8., 20., 40., 50., 74., 82., 110., 130., 175.};
  const RayBottom rock{true, 1650., 1.4, 0.3};
  std::vector<RayArrival> arrivals;
  std::clock_t ticks = 0;
  std::cout << std::hexfloat;
  for (int i = 0; i < 40; ++i) {
    std::vector<double> speeds, bed;
    for (double x : r) {
      bed.push_back(130. + 19. * noise(generator));
      for (double y : z) speeds.push_back(1490. + 4. * noise(generator) + 0.02 * y + x * 0.001);
    }
    if (i % 5 == 0) bed.clear();
    const RaySection2D sec(r, z, speeds, bed, i % 3 == 0 ? 155. : 0.);
    // Include range knots, a near-knot query, repeated queries and many
    // intervals shorter than a typical integration step.
    std::vector<double> ranges = r;
    for (int j = 0; j < 32; ++j) ranges.push_back(980. + j * 4. + noise(generator));
    ranges.insert(ranges.end(), {1010., 1010., 510. + 1e-13});
    std::sort(ranges.begin(), ranges.end());
    const double source = 35. + 18. * noise(generator);
    const auto start = std::clock();
    const SectionRayFan fan(sec, source, ranges, 0.95, 115, i % 6, 10., rock, i % 2 ? 10. : 20.);
    ticks += std::clock() - start;
    for (std::size_t k = 0; k < ranges.size(); ++k) {
      for (double depth : {0.01, 1., 9., 45., 80., 110., 126., 135.}) {
        arrivals.clear();
        fan.arrivals(k, depth, arrivals);
        for (const auto& a : arrivals) {
          std::cout << i << ' ' << k << ' ' << depth << ' ' << a.time << ' ' << a.p << ' ' << a.launch << ' '
                    << a.s_end << ' ' << a.amplitude << ' ' << a.grazing_surface << ' ' << a.grazing_bottom << ' '
                    << a.n_surface << ' ' << a.n_bottom << ' ' << a.caustic << ' ' << a.has_bottom_refl << ' '
                    << a.bottom_refl << '\n';
        }
      }
    }
  }
  std::cerr << "Fan construction CPU seconds " << static_cast<double>(ticks) / CLOCKS_PER_SEC << '\n';
  return std::cout.flush() ? 0 : 1;
}
