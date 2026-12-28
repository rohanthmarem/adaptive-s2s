#include <array>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

struct OrtStatus {};
struct OrtCustomHandleType {};
using OrtCustomThreadHandle = const OrtCustomHandleType *;
using OrtThreadWorkerFn = void (*)(void *);
using Create = OrtCustomThreadHandle (*)(void *, OrtThreadWorkerFn, void *);
using Join = void (*)(OrtCustomThreadHandle);

struct OrtSessionOptions {
  int width = -1;
  int sentinel = 57;
  void *state = nullptr;
  Create spawn = nullptr;
  Join join = nullptr;
};

struct OrtApi {
  int fail = 0;
  mutable OrtStatus error;
  mutable int released = 0, errors = 0;
  OrtStatus *CloneSessionOptions(const OrtSessionOptions *base, OrtSessionOptions **out) const {
    if (fail == 1) return &error;
    *out = new OrtSessionOptions(*base);
    return nullptr;
  }
  OrtStatus *SetIntraOpNumThreads(OrtSessionOptions *copy, int width) const {
    copy->width = width;
    return fail == 2 ? &error : nullptr;
  }
  OrtStatus *SessionOptionsSetCustomThreadCreationOptions(OrtSessionOptions *copy, void *state) const {
    copy->state = state;
    return fail == 3 ? &error : nullptr;
  }
  OrtStatus *SessionOptionsSetCustomCreateThreadFn(OrtSessionOptions *copy, Create fn) const {
    copy->spawn = fn;
    return fail == 4 ? &error : nullptr;
  }
  OrtStatus *SessionOptionsSetCustomJoinThreadFn(OrtSessionOptions *copy, Join fn) const {
    copy->join = fn;
    return fail == 5 ? &error : nullptr;
  }
  void ReleaseSessionOptions(OrtSessionOptions *copy) const { ++released; delete copy; }
  void ReleaseStatus(OrtStatus *status) const { assert(status == &error); ++errors; }
};

#include "meter.hpp"
#include "session.hpp"

struct Dispatch {
  std::mutex mutex;
  std::condition_variable change;
  int started = 0;
  bool done = false;
};

void worker(void *param) {
  auto &gate = *static_cast<Dispatch *>(param);
  std::unique_lock lock(gate.mutex);
  gate.started++;
  gate.change.notify_all();
  gate.change.wait(lock, [&] { return gate.done; });
}

void test_sessions(int n) {
  OrtSessionOptions base;
  OrtApi api{};
  assert(adaptive_width_mode() == -1);
  for (int failure = 1; failure <= 5; ++failure) {
    api.fail = failure;
    bool caught = false;
    try {
      width_session::configure(&api, &base, 0);
    } catch (const std::runtime_error &) {
      caught = true;
    }
    assert(caught && api.released == failure - 1 && api.errors == failure);
    assert(adaptive_width_mode() == -1);
  }
  api.fail = 0;
  auto first = width_session::configure(&api, &base, 0);
  auto second = width_session::configure(&api, &base, 1);
  assert(base.width == -1 && !base.state && !base.spawn && !base.join);
  assert(first->width == n && second->width == n && adaptive_width_mode() == n);
  assert(first->state != second->state && first->sentinel == 57 && second->sentinel == 57);
  std::array<std::uint64_t, 12> counts{};
  assert(adaptive_width_counts(nullptr, sizeof counts) < 0);
  assert(adaptive_width_counts(counts.data(), sizeof counts - 1) < 0);
  Dispatch dispatch;
  std::vector<OrtCustomThreadHandle> pool;
  for (auto *options : {first.get(), second.get(), second.get()}) {
    auto handle = options->spawn(options->state, worker, &dispatch);
    assert(handle);
    pool.push_back(handle);
  }
  {
    std::unique_lock lock(dispatch.mutex);
    assert(dispatch.change.wait_for(lock, std::chrono::seconds(2), [&] { return dispatch.started == 3; }));
    assert(!adaptive_width_counts(counts.data(), sizeof counts));
    assert((counts == std::array<std::uint64_t, 12>{1,1,1,1,0,0,1,2,2,2,0,0}));
    dispatch.done = true;
    dispatch.change.notify_all();
  }
  for (auto handle : pool) first->join(handle);
  assert(!adaptive_width_counts(counts.data(), sizeof counts));
  assert((counts == std::array<std::uint64_t, 12>{1,1,1,0,1,1,1,2,2,0,2,2}));
}

int main(int argc, char **argv) {
  assert(argc == 2 && !setenv("ADAPTIVE_ORT_WIDTH", argv[1], 1));
  if (!std::strcmp(argv[1], "invalid")) {
    bool caught = false;
    try {
      width_session::width();
    } catch (const std::runtime_error &) {
      caught = true;
    }
    assert(caught);
    return 0;
  }
  test_sessions(!std::strcmp(argv[1], "zero") ? 0 : 8);
  std::array<width_meter::Event, 2048> records{};
  int error = 0;
  auto fn = [&] { return &error; };
  assert(!adaptive_width_start());
  assert(adaptive_width_start() < 0);
  auto first = adaptive_width_time();
  assert(width_meter::measure(1, fn) == &error);
  auto last = adaptive_width_time();
  assert(adaptive_width_finish(records.data(), sizeof records - 1) < 0);
  assert(adaptive_width_finish(records.data(), sizeof records) == 1);
  assert(records[0].stage == 1 && records[0].error == 1);
  assert(records[0].begin >= first && records[0].end <= last && records[0].cpu_begin <= records[0].cpu_end);
  assert(adaptive_width_finish(records.data(), sizeof records) < 0);
  assert(!adaptive_width_start());
  for (int i = 0; i < 2049; ++i) width_meter::measure(2, fn);
  assert(adaptive_width_finish(records.data(), sizeof records) < 0);
}
