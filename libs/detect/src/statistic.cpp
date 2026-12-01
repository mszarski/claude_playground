#include "sonar/detect/statistic.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Dense>

namespace sonar::detect {
namespace {

// P(Erlang with `m` looks and mean 1 > x) = exp(-m x) sum_{j < m} (m x)^j / j!
double erlang_tail(std::int64_t m, double x) {
  const double y = static_cast<double>(m) * x;
  if (!(y > 0.0)) return 1.0;
  if (y > 500.0) {
    // Log-domain accumulation avoids exp(-y) == 0 times sum == +Inf -> NaN.
    double log_term = -y, max_lp = -y;
    std::vector<double> lps(static_cast<std::size_t>(m));
    lps[0] = log_term;
    for (std::int64_t j = 1; j < m; ++j) {
      log_term += std::log(y) - std::log(static_cast<double>(j));
      lps[static_cast<std::size_t>(j)] = log_term;
      if (log_term > max_lp) max_lp = log_term;
    }
    if (max_lp < -745.0) return 0.0;
    double s = 0.0;
    for (double lp : lps) s += std::exp(lp - max_lp);
    return std::clamp(std::exp(max_lp) * s, 0.0, 1.0);
  }
  double term = 1.0, sum = 1.0;
  for (std::int64_t j = 1; j < m; ++j) {
    term *= y / static_cast<double>(j);
    sum += term;
  }
  return std::exp(-y) * sum;
}

}  // namespace

std::vector<double> mean_power_weights(const std::vector<double>& correlation, std::int64_t n, std::int64_t max_exact) {
  if (n < 1 || correlation.empty()) throw std::invalid_argument("mean_power_weights: n >= 1 and a correlation");
  const auto at = [&](std::int64_t d) { return d < static_cast<std::int64_t>(correlation.size()) ? correlation[static_cast<std::size_t>(d)] : 0.0; };
  if (n == 1) return {1.0};
  if (n > max_exact) {
    // Variance of the mean of n powers whose correlation at lag d is |rho_d|^2: (1 / n) sum_d (1 - |d| / n) |rho_d|^2.
    double s = 1.0;
    for (std::int64_t d = 1; d < n; ++d) s += 2.0 * (1.0 - static_cast<double>(d) / static_cast<double>(n)) * at(d) * at(d);
    const double looks = std::max(static_cast<double>(n) / s, 1.0);
    const auto whole = static_cast<std::int64_t>(std::floor(looks));
    std::vector<double> w(static_cast<std::size_t>(whole), 1.0 / looks);
    if (looks - static_cast<double>(whole) > 1e-9) w.push_back((looks - static_cast<double>(whole)) / looks);
    return w;
  }
  Eigen::MatrixXd c(n, n);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < n; ++j) c(i, j) = at(std::abs(i - j));
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(c, Eigen::EigenvaluesOnly);
  std::vector<double> w;
  double total = 0.0;
  for (std::int64_t i = 0; i < n; ++i) {
    const double v = std::max(es.eigenvalues()(i), 0.0);
    total += v;
    w.push_back(v);
  }
  if (!(total > 0.0)) throw std::invalid_argument("mean_power_weights: non-positive total variance");
  for (double& v : w) v /= total;
  std::sort(w.begin(), w.end(), [](double a, double b) { return a > b; });
  while (w.size() > 1 && w.back() < 1e-12) w.pop_back();
  return w;
}

double equivalent_looks(const std::vector<double>& weights) {
  double s = 0.0, t = 0.0;
  for (double w : weights) {
    if (w > 0.0) {
      s += w * w;
      t += w;
    }
  }
  if (!(s > 0.0 && t > 0.0)) throw std::invalid_argument("equivalent_looks: positive weights required");
  return t * t / s;
}

double weighted_exponential_tail(const std::vector<double>& weights, std::int64_t rows, double x) {
  if (weights.empty() || rows < 1) throw std::invalid_argument("weighted_exponential_tail: weights and rows >= 1");
  if (!(x > 0.0)) return 1.0;
  if (weights.size() == 1) {
    if (!(weights[0] > 0.0)) throw std::invalid_argument("weighted_exponential_tail: positive weights required");
    return erlang_tail(rows, x);
  }
  const auto r = static_cast<double>(rows);
  double total = 0.0, top = 0.0;
  for (double w : weights) {
    if (w > 0.0) {
      total += w;
      top = std::max(top, w);
    }
  }
  if (!(total > 0.0 && top > 0.0)) throw std::invalid_argument("weighted_exponential_tail: positive weights required");
  // Cumulant generating function K(t) = -rows sum ln(1 - a_i t), a_i = w_i / (rows total); K'(t) = x at the saddlepoint.
  const auto derivative = [&](double t) {
    double s = 0.0;
    for (double w : weights) {
      const double a = w / (r * total);
      s += r * a / (1.0 - a * t);
    }
    return s;
  };
  if (x <= 1.0 + 1e-9) return 0.5;                  // at or below the mean: not a threshold anyone asks for
  double lo = 0.0, hi = r * total / top * (1.0 - 1e-14);
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    (derivative(mid) < x ? lo : hi) = mid;
  }
  const double t = 0.5 * (lo + hi);
  double k = 0.0, k2 = 0.0;
  for (double w : weights) {
    const double a = w / (r * total);
    k -= r * std::log1p(-a * t);
    k2 += r * a * a / ((1.0 - a * t) * (1.0 - a * t));
  }
  const double w0 = std::sqrt(std::max(2.0 * (t * x - k), 0.0)), u = t * std::sqrt(k2);
  if (!(w0 > 1e-6) || !(u > 0.0)) return 0.5;
  const double pdf = std::exp(-0.5 * w0 * w0) / std::sqrt(2.0 * 3.14159265358979323846);
  return std::clamp(0.5 * std::erfc(w0 / std::sqrt(2.0)) + pdf * (1.0 / u - 1.0 / w0), 0.0, 1.0);
}

double weighted_exponential_threshold(const std::vector<double>& weights, std::int64_t rows, double pfa) {
  if (!(pfa > 0.0 && pfa < 0.2)) throw std::invalid_argument("weighted_exponential_threshold: pfa in (0, 0.2)");
  double lo = 1.0 + 0.5 / std::sqrt(equivalent_looks(weights) * static_cast<double>(rows)), hi = 2.0 * lo;
  while (weighted_exponential_tail(weights, rows, hi) > pfa) hi *= 1.5;
  for (int it = 0; it < 100; ++it) {
    const double mid = 0.5 * (lo + hi);
    (weighted_exponential_tail(weights, rows, mid) > pfa ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

double training_correction(double pfa, double n_train) {
  if (!(n_train > 0.0) || !std::isfinite(n_train) || !(pfa > 0.0 && pfa < 1.0)) return 1.0;
  return n_train * std::expm1(-std::log(pfa) / n_train) / (-std::log(pfa));
}

namespace {

// ln Q(a, z) = ln(1 / Gamma(a) * integral_z^inf u^(a - 1) exp(-u) du) for a > 0, z >= 0 (series below a + 1, Lentz
// continued fraction from a + 1 up; relative error < 1e-12 without underflow at large z).
double log_upper_gamma_q(double a, double z) {
  if (!(z > 0.0)) return 0.0;
  if (z < a + 1.0) {
    double ap = a, term = 1.0 / a, sum = term;
    for (int it = 0; it < 500; ++it) {
      ap += 1.0;
      term *= z / ap;
      sum += term;
      if (std::abs(term) < std::abs(sum) * 1e-15) break;
    }
    const double log_p = a * std::log(z) - z - std::lgamma(a) + std::log(sum);
    if (log_p >= 0.0) return -36.8;
    const double p = std::min(std::exp(log_p), 1.0 - 1e-16);
    return std::log1p(-p);
  }
  constexpr double kTiny = 1e-300;
  double b = z + 1.0 - a, c = 1.0 / kTiny, d = 1.0 / b, h = d;
  for (int i = 1; i <= 500; ++i) {
    const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
    b += 2.0;
    d = an * d + b;
    if (std::abs(d) < kTiny) d = kTiny;
    c = b + an / c;
    if (std::abs(c) < kTiny) c = kTiny;
    d = 1.0 / d;
    const double delta = d * c;
    h *= delta;
    if (std::abs(delta - 1.0) < 1e-15) break;
  }
  return a * std::log(z) - z - std::lgamma(a) + std::log(std::max(h, kTiny));
}

// P(Binomial(m, p) >= k_min) given log_p = ln(p) <= 0.
double binom_upper_tail(std::int64_t m, std::int64_t k_min, double log_p) {
  if (k_min <= 0) return 1.0;
  if (k_min > m || log_p < -700.0) return 0.0;
  const double p = std::exp(log_p);
  if (p >= 1.0) return 1.0;
  const double log_q = log_p > -1e-6 ? std::log(std::max(1.0 - p, 1e-300)) : std::log1p(-p);
  const double lg_m1 = std::lgamma(static_cast<double>(m) + 1.0);
  double max_lp = -1e300;
  std::vector<double> lps;
  lps.reserve(static_cast<std::size_t>(m - k_min + 1));
  for (std::int64_t j = k_min; j <= m; ++j) {
    const double lp = lg_m1 - std::lgamma(static_cast<double>(j) + 1.0) - std::lgamma(static_cast<double>(m - j) + 1.0) +
                      static_cast<double>(j) * log_p + static_cast<double>(m - j) * log_q;
    lps.push_back(lp);
    if (lp > max_lp) max_lp = lp;
  }
  if (max_lp < -745.0) return 0.0;
  double s = 0.0;
  for (double lp : lps) s += std::exp(lp - max_lp);
  return std::clamp(std::exp(max_lp) * s, 0.0, 1.0);
}

// Positive abscissae and weights of the 48-point Gauss-Legendre rule on [-1, 1].
constexpr double kGl48Nodes[24] = {
    0.03238017096286936203, 0.09700469920946269893, 0.16122235606889171806, 0.22476379039468906123,
    0.28736248735545557674, 0.34875588629216073816, 0.40868648199071672992, 0.46690290475095840455,
    0.52316097472223303368, 0.57722472608397270382, 0.62886739677651362399, 0.67787237963266390521,
    0.72403413092381465467, 0.76715903251574033925, 0.80706620402944262708, 0.84358826162439353071,
    0.87657202027424788591, 0.90587913671556967282, 0.93138669070655433311, 0.95298770316043086072,
    0.97059159254624725046, 0.98412458372282685775, 0.99353017226635075755, 0.99877100725242611860};
constexpr double kGl48Weights[24] = {
    0.06473769681268392250, 0.06446616443595008221, 0.06392423858464818662, 0.06311419228625402565,
    0.06203942315989266390, 0.06070443916589388005, 0.05911483969839563575, 0.05727729210040321571,
    0.05519950369998416287, 0.05289018948519366710, 0.05035903555385447496, 0.04761665849249047483,
    0.04467456085669428042, 0.04154508294346474921, 0.03824135106583070632, 0.03477722256477043889,
    0.03116722783279808890, 0.02742650970835694820, 0.02357076083932437914, 0.01961616045735552781,
    0.01557931572294384873, 0.01147723457923453949, 0.00732755390127626210, 0.00315334605230583863};

}  // namespace

double topk_gamma_tail(std::int64_t m_blocks, std::int64_t k_highlights, double looks, double x) {
  if (m_blocks < 1 || k_highlights < 1 || !(looks > 0.0)) {
    throw std::invalid_argument("topk_gamma_tail: m_blocks >= 1, k_highlights >= 1 and looks > 0");
  }
  const std::int64_t k = std::min(k_highlights, m_blocks);
  if (!(x > 1.0 + 1e-9)) return 0.5;
  if (k == m_blocks) {
    const double ma = static_cast<double>(m_blocks) * looks;
    return std::clamp(std::exp(log_upper_gamma_q(ma, ma * x)), 0.0, 1.0);
  }
  const double lp0 = log_upper_gamma_q(looks, looks * x);
  if (k == 1) {
    if (lp0 < -700.0) return 0.0;
    const double p0 = std::exp(lp0);
    if (p0 >= 1.0) return 1.0;
    return std::clamp(-std::expm1(static_cast<double>(m_blocks) * std::log1p(-p0)), 0.0, 1.0);
  }
  double total = binom_upper_tail(m_blocks, k + 1, lp0);
  const double log_comb = std::lgamma(static_cast<double>(m_blocks) + 1.0) - std::lgamma(static_cast<double>(k) + 1.0) -
                          std::lgamma(static_cast<double>(m_blocks - k));
  const double log_a_norm = looks * std::log(looks) - std::lgamma(looks);
  const double kd = static_cast<double>(k);
  for (int qi = 0; qi < 48; ++qi) {
    const double node = qi < 24 ? -kGl48Nodes[23 - qi] : kGl48Nodes[qi - 24];
    const double weight = qi < 24 ? kGl48Weights[23 - qi] : kGl48Weights[qi - 24];
    const double t = 0.5 * x * (1.0 + node), wt = 0.5 * x * weight;
    const double log_sf_t = log_upper_gamma_q(looks, looks * t);
    if (log_sf_t < -700.0) continue;
    const double sf_t = std::exp(log_sf_t);
    const double f_cdf = log_sf_t > -1e-6 ? -std::expm1(log_sf_t) : (1.0 - sf_t);
    if (!(f_cdf > 0.0) && m_blocks - k - 1 > 0) continue;
    const double log_f_t = log_a_norm + (looks - 1.0) * std::log(t) - looks * t;
    const double log_ord = log_comb + log_f_t +
                           (m_blocks - k - 1 > 0 ? static_cast<double>(m_blocks - k - 1) * std::log(f_cdf) : 0.0) + kd * log_sf_t;
    if (log_ord < -700.0) continue;
    const double cond_mean = std::exp(log_upper_gamma_q(looks + 1.0, looks * t) - log_sf_t);
    double p_cond = 0.5;
    if (x > cond_mean + 1e-12) {
      if (std::abs(looks - 1.0) < 1e-12) {
        p_cond = erlang_tail(k, x - t);
      } else {
        const auto cgf = [&](double th, double& kap, double& kap1, double& kap2) {
          const double lam = looks - th, z = lam * t;
          const double log_s0 = log_upper_gamma_q(looks, z);
          const double log_num = (looks - 1.0) * std::log(std::max(z, 1e-300)) - z - std::lgamma(looks);
          const double r = std::exp(log_num - log_s0);
          kap = -looks * std::log(lam / looks) + log_s0 - log_sf_t;
          kap1 = looks / lam + t * r;
          const double dr_dz = r * ((looks - 1.0) / std::max(z, 1e-300) - 1.0 + r);
          kap2 = std::max(looks / (lam * lam) - t * t * dr_dz, 1e-18);
        };
        double lo = 0.0, hi = looks * (1.0 - 1e-12), kap = 0.0, kap1 = 0.0, kap2 = 1.0;
        for (int it = 0; it < 64; ++it) {
          const double mid = 0.5 * (lo + hi);
          cgf(mid, kap, kap1, kap2);
          (kap1 < x ? lo : hi) = mid;
        }
        const double th = 0.5 * (lo + hi);
        cgf(th, kap, kap1, kap2);
        const double w0 = std::sqrt(std::max(2.0 * kd * (th * x - kap), 0.0)), u0 = th * std::sqrt(kd * kap2);
        if (w0 > 1e-5 && u0 > 0.0) {
          const double pdf = std::exp(-0.5 * w0 * w0) / std::sqrt(2.0 * 3.14159265358979323846);
          p_cond = std::clamp(0.5 * std::erfc(w0 / std::sqrt(2.0)) + pdf * (1.0 / u0 - 1.0 / w0), 0.0, 1.0);
        }
      }
    }
    total += wt * std::exp(log_ord) * p_cond;
  }
  return std::clamp(total, 0.0, 1.0);
}

double topk_gamma_threshold(std::int64_t m_blocks, std::int64_t k_highlights, double looks, double pfa) {
  if (!(pfa > 0.0 && pfa < 0.2)) throw std::invalid_argument("topk_gamma_threshold: pfa in (0, 0.2)");
  const std::int64_t k = std::min(k_highlights, m_blocks);
  double lo = 1.0 + 0.2 / std::sqrt(static_cast<double>(k) * looks), hi = 2.0 * lo;
  while (topk_gamma_tail(m_blocks, k_highlights, looks, hi) > pfa) hi *= 1.5;
  for (int it = 0; it < 100; ++it) {
    const double mid = 0.5 * (lo + hi);
    (topk_gamma_tail(m_blocks, k_highlights, looks, mid) > pfa ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

}  // namespace sonar::detect
