#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>

struct OrtStatus {};
struct OrtThreadingOptions {};
struct OrtSessionOptions {};
struct OrtEnv {};
enum OrtLoggingLevel { Warning };

struct OrtApi {
  mutable std::array<int, 8> calls{};
  mutable int fail = -1;
  mutable OrtStatus problem;

  OrtStatus *record(int action) const {
    calls[action]++;
    return fail == action ? &problem : nullptr;
  }

  OrtStatus *CreateThreadingOptions(OrtThreadingOptions **out) const {
    if (auto status = record(0)) return status;
    *out = new OrtThreadingOptions;
    return nullptr;
  }

  OrtStatus *SetGlobalIntraOpNumThreads(OrtThreadingOptions *, int count) const {
    assert(count == 0);
    return record(1);
  }

  OrtStatus *SetGlobalInterOpNumThreads(OrtThreadingOptions *, int count) const {
    assert(count == 1);
    return record(2);
  }

  OrtStatus *SetGlobalSpinControl(OrtThreadingOptions *, int spin) const {
    assert(spin == 1);
    return record(3);
  }

  OrtStatus *CreateEnvWithGlobalThreadPools(OrtLoggingLevel, const char *, OrtThreadingOptions *, OrtEnv **) const {
    return record(4);
  }

  void ReleaseThreadingOptions(OrtThreadingOptions *options) const {
    record(5);
    delete options;
  }

  OrtStatus *DisablePerSessionThreads(OrtSessionOptions *) const {
    return record(6);
  }

  void ReleaseStatus(OrtStatus *status) const {
    assert(status == &problem);
    record(7);
  }
};

int stock_calls = 0;

OrtStatus *ort_create_env(const OrtApi *, OrtLoggingLevel, const char *, OrtEnv **) {
  stock_calls++;
  return nullptr;
}

#include "session.hpp"

int main(int argc, char **argv) {
  assert(argc == 2);
  assert(!setenv("ADAPTIVE_ORT_POOL", argv[1], 1));
  OrtEnv *environment = nullptr;
  OrtSessionOptions options{};
  auto setup = [&](const OrtApi &api) {
    assert(pool_session::create(&api, Warning, "test", &environment) == nullptr);
    pool_session::configure(&api, &options);
  };
  const bool shared = !std::strcmp(argv[1], "shared");
  const bool native = !std::strcmp(argv[1], "native");
  assert(adaptive_pool_mode() == 0);
  if (!shared && !native) {
    bool caught = false;
    try {
      setup(OrtApi{});
    } catch (const std::runtime_error &) {
      caught = true;
    }
    assert(caught && stock_calls == 0 && adaptive_pool_mode() == 0);
    return 0;
  }
  if (shared) {
    for (int failure : {0, 1, 2, 3, 4, 6}) {
      OrtApi api{};
      api.fail = failure;
      bool caught = false;
      try {
        setup(api);
      } catch (const std::runtime_error &) {
        caught = true;
      }
      assert(caught && api.calls[7] == 1 && adaptive_pool_mode() == 0);
      assert(api.calls[5] == (failure != 0));
      assert(api.calls[6] == (failure == 6));
    }
  }
  OrtApi api{};
  setup(api);
  assert(adaptive_pool_mode() == (shared ? 2 : 1));
  assert(stock_calls == int(native));
  for (int stage = 0; stage < 7; ++stage) assert(api.calls[stage] == int(shared));
  assert(api.calls[7] == 0);
}
