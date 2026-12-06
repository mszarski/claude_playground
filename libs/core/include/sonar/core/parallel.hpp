// parallel_for on the host backend. The CUDA counterpart is in parallel_cuda.hpp
// and is only included from .cu files.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>

#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

namespace sonar {

namespace detail {

inline int cgroup_and_affinity_cpu_cap() {
  int cap = 1024;
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
    const int aff = CPU_COUNT(&mask);
    if (aff > 0) cap = std::min(cap, aff);
  }
  // cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
  {
    std::ifstream f2("/sys/fs/cgroup/cpu.max");
    std::string q_tok;
    long long period = 0;
    if ((f2 >> q_tok >> period) && q_tok != "max" && period > 0) {
      char* end = nullptr;
      const long long quota = std::strtoll(q_tok.c_str(), &end, 10);
      if (end != q_tok.c_str() && quota > 0) {
        const auto q_cpus = static_cast<int>((quota + period - 1) / period);
        cap = std::min(cap, std::max(1, q_cpus));
      }
    } else {
      // cgroup v1 fallback
      std::ifstream fq("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
      std::ifstream fp("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
      long long quota = -1, per1 = 0;
      if ((fq >> quota) && (fp >> per1) && quota > 0 && per1 > 0) {
        const auto q_cpus = static_cast<int>((quota + per1 - 1) / per1);
        cap = std::min(cap, std::max(1, q_cpus));
      }
    }
  }
#endif
  return std::max(1, cap);
}

inline int host_thread_limit() {
#if defined(_OPENMP)
  static const int env_or_cgroup_cap = []() {
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env != nullptr && env[0] != '\0') return 1024;
    return cgroup_and_affinity_cpu_cap();
  }();
  return std::max(1, std::min(omp_get_max_threads(), env_or_cgroup_cap));
#else
  return 1;
#endif
}

}  // namespace detail

/// Call f(i) for i in [0, n) on CPU threads. f must be safe to call concurrently
/// for different i.
template <typename F>
void parallel_for_host(std::int64_t n, const F& f) {
  if (n <= 0) return;
#if defined(_OPENMP)
  const int limit = detail::host_thread_limit();
  if (n == 1 || limit <= 1 || omp_in_parallel() != 0) {
    for (std::int64_t i = 0; i < n; ++i) f(i);
    return;
  }
  const int threads = static_cast<int>(std::min<std::int64_t>(limit, n));
  const std::int64_t chunk = std::clamp<std::int64_t>(n / (4 * static_cast<std::int64_t>(threads)), 1, 16);
#pragma omp parallel for num_threads(threads) schedule(dynamic, chunk)
  for (std::int64_t i = 0; i < n; ++i) f(i);
#else
  for (std::int64_t i = 0; i < n; ++i) f(i);
#endif
}

}  // namespace sonar
