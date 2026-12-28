#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mach/mach_time.h>

namespace width_meter {
using Count = std::uint64_t;

inline Count now() {
  static const auto scale = [] {
    mach_timebase_info_data_t info{};
    if (mach_timebase_info(&info) != 0 || !info.denom) std::abort();
    return info;
  }();
  const auto t = mach_absolute_time();
  return (t / scale.denom) * scale.numer + (t % scale.denom) * scale.numer / scale.denom;
}

inline Count cpu() {
  timespec ts{};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts)) std::abort();
  return Count(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

struct Event {
  Count stage, begin, end, cpu_begin, cpu_end, error;
};

inline thread_local std::array<Event, 2048> events{};
inline thread_local size_t count = 0;
inline thread_local bool active = false;

template <typename Run>
auto measure(size_t stage, Run run) -> decltype(run()) {
  if (!active) return run();
  const auto index = count++;
  const auto cpu_start = cpu();
  const auto start = now();
  auto result = run();
  const auto stop = now();
  const auto cpu_end = cpu();
  if (index < events.size()) events[index] = {stage, start, stop, cpu_start, cpu_end, result != nullptr};
  return result;
}
}

extern "C" {
__attribute__((visibility("default"))) std::uint64_t adaptive_width_time() {
  return width_meter::now();
}

__attribute__((visibility("default"))) int adaptive_width_start() {
  if (width_meter::active) return -1;
  width_meter::count = 0;
  width_meter::active = true;
  return 0;
}

__attribute__((visibility("default"))) int adaptive_width_finish(void *out, size_t bytes) {
  using namespace width_meter;
  if (!active || !out || bytes != sizeof(events)) return -1;
  active = false;
  if (count > events.size()) return -1;
  std::memcpy(out, events.data(), count * sizeof(Event));
  return static_cast<int>(count);
}
}
