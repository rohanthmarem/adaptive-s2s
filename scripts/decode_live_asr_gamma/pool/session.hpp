#pragma once

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace pool_session {
inline std::atomic<int> mode{0};

inline bool shared() {
  static const int selected = [] {
    auto setting = std::getenv("ADAPTIVE_ORT_POOL");
    if (setting && !std::strcmp(setting, "native")) return 1;
    if (setting && !std::strcmp(setting, "shared")) return 2;
    throw std::runtime_error("Expected an explicit pool arm");
  }();
  return selected == 2;
}

inline void check(const OrtApi *api, OrtStatus *status) {
  if (!status) return;
  api->ReleaseStatus(status);
  throw std::runtime_error("ORT pool configuration failed");
}

inline OrtStatus *create(const OrtApi *api, OrtLoggingLevel level, const char *name, OrtEnv **out) {
  if (!shared()) return ort_create_env(api, level, name, out);
  OrtThreadingOptions *options = nullptr;
  check(api, api->CreateThreadingOptions(&options));
  OrtStatus *status = api->SetGlobalIntraOpNumThreads(options, 0);
  if (!status) status = api->SetGlobalInterOpNumThreads(options, 1);
  if (!status) status = api->SetGlobalSpinControl(options, 1);
  if (!status) status = api->CreateEnvWithGlobalThreadPools(level, name, options, out);
  api->ReleaseThreadingOptions(options);
  check(api, status);
  return nullptr;
}

inline void configure(const OrtApi *api, OrtSessionOptions *options) {
  if (shared()) check(api, api->DisablePerSessionThreads(options));
  mode.store(shared() ? 2 : 1);
}
}

extern "C" __attribute__((visibility("default"))) int adaptive_pool_mode() {
  return pool_session::mode.load();
}
