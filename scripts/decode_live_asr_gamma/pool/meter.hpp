#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>

namespace pool_meter {
using Count = std::uint64_t;

struct Stage {
  Count calls, failures, wall, cpu, peak_wall;
};

using Totals = std::array<Stage, 5>;
inline thread_local Totals totals{};
inline thread_local bool active = false;

inline Count now(clockid_t clock) {
  timespec t;
  if (clock_gettime(clock, &t)) std::abort();
  return Count(t.tv_sec) * 1000000000 + t.tv_nsec;
}

template <typename Run>
auto measure(size_t stage, Run run) -> decltype(run()) {
  if (!active) return run();
  auto &record = totals.at(stage);
  auto start_cpu = now(CLOCK_PROCESS_CPUTIME_ID);
  auto start_wall = now(CLOCK_MONOTONIC);
  auto status = run();
  auto elapsed = now(CLOCK_MONOTONIC) - start_wall;
  record.cpu += now(CLOCK_PROCESS_CPUTIME_ID) - start_cpu;
  record.wall += elapsed;
  record.peak_wall = std::max(record.peak_wall, elapsed);
  record.calls++;
  record.failures += status != nullptr;
  return status;
}
}

extern "C" {
__attribute__((visibility("default"))) int adaptive_pool_start() {
  if (pool_meter::active) return -1;
  pool_meter::active = true;
  pool_meter::totals = {};
  return 0;
}

__attribute__((visibility("default"))) int adaptive_pool_finish(void *output, size_t size) {
  if (!pool_meter::active || !output || size != sizeof(pool_meter::totals)) return -1;
  std::memcpy(output, &pool_meter::totals, size);
  pool_meter::active = false;
  return 0;
}
}
