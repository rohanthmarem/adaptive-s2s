#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>

namespace width_session {
using Count = std::uint64_t;

struct State {
  std::atomic<Count> configured{0}, created{0}, started{0}, live{0}, exited{0}, joined{0};
};

inline std::array<State, 2> sessions;
inline std::atomic<int> mode{-1};

struct Worker {
  State &state;
  std::thread thread;

  Worker(State &s, OrtThreadWorkerFn fn, void *context)
      : state(s), thread([&s, fn, context] {
          s.started++;
          s.live++;
          fn(context);
          s.live--;
          s.exited++;
        }) {}
};

inline OrtCustomThreadHandle spawn(void *options, OrtThreadWorkerFn fn, void *context) noexcept {
  if (!options || !fn) return nullptr;
  auto &state = *static_cast<State *>(options);
  try {
    auto worker = new Worker(state, fn, context);
    state.created++;
    return reinterpret_cast<OrtCustomThreadHandle>(worker);
  } catch (...) {
    return nullptr;
  }
}

inline void join(OrtCustomThreadHandle handle) noexcept {
  auto pointer = reinterpret_cast<const Worker *>(handle);
  std::unique_ptr<Worker> worker(const_cast<Worker *>(pointer));
  worker->thread.join();
  worker->state.joined++;
}

inline int width() {
  const char *setting = std::getenv("ADAPTIVE_ORT_WIDTH");
  if (setting && !std::strcmp(setting, "zero")) return 0;
  if (setting && !std::strcmp(setting, "eight")) return 8;
  throw std::runtime_error("Unspecified target width");
}

inline void check(const OrtApi *api, OrtStatus *status) {
  if (!status) return;
  api->ReleaseStatus(status);
  throw std::runtime_error("Failed to configure an isolated ORT session");
}

struct Release {
  const OrtApi *api;
  void operator()(OrtSessionOptions *options) const { api->ReleaseSessionOptions(options); }
};

using Options = std::unique_ptr<OrtSessionOptions, Release>;

inline Options configure(const OrtApi *api, const OrtSessionOptions *base, size_t stage) {
  const int requested = width();
  auto &state = sessions.at(stage);
  if (state.configured || (mode != -1 && mode != requested)) {
    throw std::runtime_error("Unexpected additional session");
  }
  OrtSessionOptions *copy = nullptr;
  check(api, api->CloneSessionOptions(base, &copy));
  Options options(copy, Release{api});
  check(api, api->SetIntraOpNumThreads(copy, requested));
  check(api, api->SessionOptionsSetCustomThreadCreationOptions(copy, &state));
  check(api, api->SessionOptionsSetCustomCreateThreadFn(copy, spawn));
  check(api, api->SessionOptionsSetCustomJoinThreadFn(copy, join));
  mode.store(requested);
  state.configured++;
  return options;
}
}

extern "C" {
__attribute__((visibility("default"))) int adaptive_width_mode() {
  return width_session::mode.load();
}

__attribute__((visibility("default"))) int adaptive_width_counts(void *out, size_t bytes) {
  std::array<width_session::Count, 12> values{};
  if (!out || bytes != sizeof(values)) return -1;
  size_t i = 0;
  for (const auto &s : width_session::sessions) {
    for (auto value : {s.configured.load(), s.created.load(), s.started.load(),
                       s.live.load(), s.exited.load(), s.joined.load()}) values[i++] = value;
  }
  std::memcpy(out, values.data(), sizeof(values));
  return 0;
}
}
