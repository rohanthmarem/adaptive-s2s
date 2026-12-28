#pragma once

#include "prefix.hpp"
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <string_view>

namespace prefix_probe {
enum Mode { disabled = 0, shadow = 1, native = 2, compact = 3 };

inline Mode mode() {
  static const auto selected = []() {
    const char *v = std::getenv("ADAPTIVE_PREFIX_PROBE");
    std::string_view key = v ? v : "";
    if (key == "shadow") return shadow;
    if (key == "native") return native;
    if (key == "compact") return compact;
    return disabled;
  }();
  return selected;
}

struct Time {
  Count wall;
  Count cpu;
};

inline Time now() {
  using namespace std::chrono;
  timespec ts{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return {Count(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()),
          Count(ts.tv_sec) * 1000000000 + Count(ts.tv_nsec)};
}

struct Timer {
  Time &destination;
  Time start = now();
  explicit Timer(Time &output) : destination(output) {}
  ~Timer() {
    const auto end = now();
    destination = {end.wall - start.wall, end.cpu - start.cpu};
  }
};

struct Row {
  Count epoch, reset, final, before, frames, emitted, invalidated, stale;
  Count decoded, full, draft, accepted, replayed, cropped, unsupported, bad_shape;
  Count identified, compared, key_exact, value_exact, prediction_exact, logits_exact;
  Count token_count, decode_errors;
  double key_error, value_error, logit_error;
  Time decode, verification, replay, shadow_copy, shadow_compare;
  Mismatches mismatch;
  Count token_ids[1024];
};

struct State {
  std::vector<Row> rows;
  Count epoch = 0;
  bool armed = false;
};

inline State &local() {
  static thread_local State data;
  return data;
}

inline Row &begin(bool reset, bool final, int old_length) {
  auto &ctx = local();
  ctx.rows.emplace_back(Row{});
  auto &r = ctx.rows.back();
  r.reset = reset;
  r.final = final;
  r.before = reset ? 0 : old_length;
  if (reset) ++ctx.epoch;
  r.epoch = ctx.epoch;
  return r;
}

template <typename ModelState>
void encoded(Row &r, const ModelState &state) {
  r.frames = state.memory_len;
  if (r.frames < r.before) r.stale = 1;
  if (r.frames > r.before) {
    r.emitted = r.frames - r.before;
    r.epoch = ++local().epoch;
  }
  if (r.reset || r.emitted) {
    r.invalidated = !state.cross_kv_valid;
    if (!r.invalidated) r.stale = 1;
  }
}

template <typename Tokens>
void record_tokens(Row &r, const Tokens &tokens) {
  r.token_count = tokens.size();
  if (r.token_count > 1024) {
    r.bad_shape = 1;
    return;
  }
  std::copy(tokens.begin(), tokens.end(), r.token_ids);
}

template <typename StateType>
bool eligible(Row &r, const StateType &state, const Identity &id, Shape shape, bool supported) {
  r.identified = id.valid(state, local().epoch) && r.epoch == local().epoch;
  if (!r.identified) r.stale = 1;
  const Shape cross{shape.planes, size_t(state.cross_len), size_t(state.cross_len), shape.width};
  if (shape.rows != size_t(state.cache_seq_len) || !shape.fits(state.k_self.size()) ||
      !shape.fits(state.v_self.size()) || !cross.fits(state.k_cross.size()) ||
      !cross.fits(state.v_cross.size())) r.bad_shape = 1;
  r.unsupported = !supported;
  return !r.stale && !r.bad_shape && supported;
}

template <typename ModelState>
void compare_replay(Row &r, const Prefix &crop, const ModelState &state,
                    const float *a, const float *b, size_t width, bool prediction) {
  const auto k = compare(crop.k_self, state.k_self);
  const auto v = compare(crop.v_self, state.v_self);
  const auto logits = compare(a, b, width);
  r.compared = 1;
  r.key_exact = k.exact;
  r.value_exact = v.exact;
  r.logits_exact = logits.exact;
  r.prediction_exact = prediction;
  r.key_error = k.maximum;
  r.value_error = v.maximum;
  r.logit_error = logits.maximum;
  if (state.cache_seq_len != crop.cache_seq_len) r.bad_shape = 1;
}
}

#ifdef ADAPTIVE_PREFIX_EXPORTS
extern "C" __attribute__((visibility("default"))) int adaptive_prefix_mode() {
  return prefix_probe::mode();
}

extern "C" __attribute__((visibility("default"))) size_t adaptive_prefix_size() {
  return sizeof(prefix_probe::Row);
}

extern "C" __attribute__((visibility("default"))) int adaptive_prefix_start() {
  auto &ctx = prefix_probe::local();
  if (ctx.armed) return -1;
  ctx.rows.clear();
  ctx.armed = true;
  return 0;
}

extern "C" __attribute__((visibility("default"))) int adaptive_prefix_finish(void *output, size_t bytes) {
  auto &ctx = prefix_probe::local();
  if (!ctx.armed || !output || ctx.rows.size() > bytes / sizeof(prefix_probe::Row)) return -1;
  ctx.armed = false;
  if (!ctx.rows.empty()) std::memcpy(output, ctx.rows.data(), ctx.rows.size() * sizeof(prefix_probe::Row));
  return static_cast<int>(ctx.rows.size());
}
#endif
