#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>

namespace decode_ct2 {
using Clock = std::chrono::steady_clock;
using Record = std::array<int64_t, 7>;

inline std::mutex mutex;
inline std::atomic<bool> armed{false};
inline std::array<Record, 1024> results;
inline size_t count = 0;

class Scope {
  inline static thread_local Scope* current = nullptr;
  Scope* parent;
  Record record;
  Clock::time_point start;
  int64_t children = 0;

public:
  explicit Scope(int kind, int64_t m = 0, int64_t n = 0, int64_t k = 0, int64_t flags = 0)
    : parent(current), record{kind, 0, 0, m, n, k, flags} {
    if (parent || (kind == 0 && armed.load())) {
      current = this;
      start = Clock::now();
    }
  }

  ~Scope() {
    if (current != this)
      return;
    const auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    current = parent;
    if (parent)
      parent->children += duration;
    record[1] = duration;
    record[2] = duration - children;
    std::lock_guard<std::mutex> guard(mutex);
    if (count < results.size())
      results[count] = record;
    ++count;
  }
};

#ifdef DECODE_CT2_EXPORT
extern "C" __attribute__((visibility("default"))) int decode_ct2_begin() {
  std::lock_guard<std::mutex> guard(mutex);
  if (armed.exchange(true))
    return -1;
  count = 0;
  return 0;
}

extern "C" __attribute__((visibility("default"))) int decode_ct2_end(int64_t* data, size_t elements) {
  std::lock_guard<std::mutex> guard(mutex);
  if (!armed.exchange(false) || !data || count > results.size() || elements < count * Record{}.size())
    return -1;
  for (size_t i = 0; i < count; ++i)
    data = std::copy(results[i].begin(), results[i].end(), data);
  return static_cast<int>(count);
}
#endif
}
