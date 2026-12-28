#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace prefix_probe {
using Count = std::uint64_t;

struct Shape {
  size_t planes;
  size_t rows;
  size_t keep;
  size_t width;

  bool fits(size_t size) const {
    return planes && rows && keep && keep <= rows && width && size % planes == 0 &&
           (size / planes) % rows == 0 && size / planes / rows == width;
  }

  void pack(std::vector<float> &tensor) const {
    const size_t stride = keep * width;
    for (size_t plane = 1; plane < planes; ++plane) {
      std::memmove(tensor.data() + plane * stride, tensor.data() + plane * rows * width, stride * sizeof(float));
    }
    tensor.resize(planes * stride);
  }
};

template <typename State>
bool crop(State &state, Shape shape) {
  if (&state.k_self == &state.v_self || state.cache_seq_len <= 0 ||
      size_t(state.cache_seq_len) != shape.rows || !shape.fits(state.k_self.size()) ||
      !shape.fits(state.v_self.size())) return false;
  shape.pack(state.k_self);
  shape.pack(state.v_self);
  state.cache_seq_len = static_cast<int>(shape.keep);
  return true;
}

struct Identity {
  const void *state;
  const void *memory;
  const void *keys;
  const void *values;
  Count epoch;
  int length;

  template <typename State>
  bool valid(const State &current, Count now) const {
    return state == &current && epoch == now && current.memory.data() == memory &&
           keys && values && keys == current.k_cross.data() && values == current.v_cross.data() &&
           length > 0 && length == current.memory_len && current.cross_kv_valid &&
           current.cross_len == length;
  }
};

template <typename State>
Identity identity(const State &state, Count epoch) {
  return {&state, state.memory.data(), state.k_cross.data(), state.v_cross.data(), epoch, state.memory_len};
}

struct Prefix {
  std::vector<float> k_self;
  std::vector<float> v_self;
  int cache_seq_len;
};

struct Check {
  Count exact;
  double maximum;
};

inline Check compare(const float *left, const float *right, size_t size) {
  double largest = 0;
  for (size_t i = 0; i < size; ++i) {
    if (!std::isfinite(left[i]) || !std::isfinite(right[i])) return {0, -1};
    largest = std::max(largest, std::abs(double(left[i]) - double(right[i])));
  }
  return {std::memcmp(left, right, size * sizeof(float)) == 0, largest};
}

inline Check compare(const std::vector<float> &left, const std::vector<float> &right) {
  if (left.empty() || left.size() != right.size()) return {0, -1};
  return compare(left.data(), right.data(), left.size());
}

struct Mismatches {
  Count bits[16]{};
  Count count = 0;
  Count first = 0;

  bool measure(const int *draft, const std::vector<int> &predicted, size_t length) {
    if (!draft || length > 1024 || predicted.size() != length + 1) return false;
    first = length;
    for (size_t i = 0; i < length; ++i) {
      if (predicted[i] == draft[i]) continue;
      bits[i / 64] |= Count(1) << (i % 64);
      first = std::min(first, Count(i));
      ++count;
    }
    return true;
  }
};
}
