#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace d51 {
constexpr size_t hop = 512;
constexpr size_t tick = 1280;
constexpr size_t group = 4 * tick;
constexpr size_t limit = 160000;

template <class State> class Frontend {
  enum class Phase { empty, armed, listening, stopped, released, rejected };
  Phase phase = Phase::empty;
  const void *owner = nullptr;
  const void *stream = nullptr;
  State ahead{};
  std::vector<float> samples;
  std::vector<uint64_t> events;
  size_t computed = 0;
  size_t committed = 0;
  size_t boundary = 0;
  size_t refreshes = 0;
  bool exchanged = false;
  bool staging = false;

  void check(bool condition) {
    if (!condition) {
      phase = Phase::rejected;
      throw std::runtime_error("D51 frontier mismatch");
    }
  }

  void event(uint64_t tag, uint64_t detail = 0) {
    events.insert(events.end(), {tag, samples.size(), committed, computed, detail});
  }

  void exchange(State &state) {
    using std::swap;
    swap(ahead.sample_buffer, state.sample_buffer);
    swap(ahead.sample_len, state.sample_len);
    swap(ahead.conv1_buffer, state.conv1_buffer);
    swap(ahead.conv2_buffer, state.conv2_buffer);
    swap(ahead.frame_count, state.frame_count);
    swap(ahead.accumulated_features, state.accumulated_features);
    swap(ahead.accumulated_feature_count, state.accumulated_feature_count);
    exchanged = !exchanged;
  }

 public:
  bool arm(int mode) {
    if (phase != Phase::empty || (mode != 1 && mode != 2)) return false;
    staging = mode == 2;
    phase = Phase::armed;
    return true;
  }

  template <class Config>
  void start(const void *instance, const void *source, bool valid, const Config &config) {
    check(phase == Phase::armed && instance && source && valid);
    owner = instance;
    stream = source;
    if (staging) ahead.reset(config);
    samples.reserve(limit);
    events.reserve(320);
    phase = Phase::listening;
    event(1, staging ? 2 : 1);
  }

  template <class Process>
  void add(const void *instance, const void *source, const float *data,
           size_t length, int rate, Process process) {
    check(phase == Phase::listening && owner == instance && source == stream &&
          data && rate == 16000 && length && length <= tick && !exchanged &&
          samples.size() % tick == 0 && length <= limit - samples.size());
    samples.insert(samples.end(), data, data + length);
    const size_t available = samples.size() / hop * hop;
    if (!staging || computed + group > available) return;
    auto begin = std::chrono::steady_clock::now();
    for (size_t i = 0; i < 4; ++i) {
      check(process(&ahead, samples.data() + computed, tick) == 0);
      computed += tick;
    }
    auto elapsed = std::chrono::steady_clock::now() - begin;
    event(2, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
  }

  void stop(const void *instance, const void *source) {
    check(phase == Phase::listening && owner == instance && stream == source && !exchanged);
    phase = Phase::stopped;
    event(3);
  }

  void segment(const void *instance, const void *source, size_t index, float origin) {
    check(owner == instance && stream == source && index == 0 && origin == 0.0f);
  }

  size_t ready(const void *instance, const float *data, size_t length, bool first,
               bool final, size_t processed, State &state) {
    check((phase == Phase::listening || phase == Phase::stopped) && owner == instance &&
          final == (phase == Phase::stopped) && !exchanged && first == (refreshes == 0) &&
          processed == committed && computed >= committed && data && length &&
          length == samples.size() / hop * hop && computed <= length &&
          std::memcmp(samples.data(), data, length * sizeof(float)) == 0);
    boundary = length / tick * tick;
    event(4, final);
    ++refreshes;
    if (staging) exchange(state);
    return (computed - committed) / tick;
  }

  void advanced(size_t offset, size_t size) {
    check(offset == computed && size == tick && computed + tick <= boundary);
    computed += tick;
  }

  void commit(size_t processed, State &state) {
    check(computed == boundary && processed == computed && exchanged == staging);
    if (staging) exchange(state);
    committed = processed;
    event(5);
  }

  void release(const void *instance, const void *source) {
    const bool accepted = phase == Phase::stopped && !exchanged && refreshes &&
                          committed == samples.size() / hop * hop / tick * tick &&
                          committed == computed;
    const bool known = owner == instance && stream == source;
    phase = Phase::released;
    event(6, accepted && known);
    owner = stream = nullptr;
    ahead = State{};
    std::vector<float>().swap(samples);
  }

  size_t report(uint64_t *target, size_t room) {
    if (phase != Phase::released || !target || events.size() > room) return 0;
    const auto count = events.size();
    std::copy(events.begin(), events.end(), target);
    *this = Frontend{};
    return count;
  }
};
}
