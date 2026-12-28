#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace k1 {
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Integers = std::vector<int32_t>;

inline void require(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

struct Shape {
    size_t m, k, n;
    bool dynamic, channels, bias;
};

struct Random {
    uint32_t value;
    uint32_t next() {
        value ^= value << 13;
        value ^= value >> 17;
        value ^= value << 5;
        return value;
    }
};

struct Quantized {
    Bytes q;
    float scale = 0;
    uint8_t zero = 0;

    explicit Quantized(size_t count) : q(count) {}
};

inline uint8_t even(float x) {
    return static_cast<uint8_t>(std::nearbyint(std::clamp(x, 0.f, 255.f)));
}

inline void quantize(const Floats& x, Quantized& dst) {
    float lo = 0.f, hi = 0.f;
    for (float v : x) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    dst.scale = hi == lo ? 1.f : (hi - lo) / 255.f;
    dst.zero = even(-lo / dst.scale);
    for (size_t i = 0; i < x.size(); ++i) {
        float q = std::nearbyint(x[i] / dst.scale) + static_cast<float>(dst.zero);
        dst.q[i] = static_cast<uint8_t>(std::clamp(q, 0.f, 255.f));
    }
}

struct Weights {
    Shape s;
    Bytes q, zero;
    Floats scale, bias;

    Weights(Shape shape, uint32_t seed, int kind = 0) :
            s(shape), q(s.k * s.n), zero(s.channels ? s.n : 1),
            scale(zero.size()), bias(s.bias ? s.n : 0) {
        require(s.k > 0 && s.k <= 32768 && s.n && s.m, "shape_bounds");
        Random rng{seed};
        for (auto& v : q) v = static_cast<uint8_t>(rng.next() >> 24);
        bool high = kind == 5 || kind == 8;
        bool low = kind == 6 || kind == 7;
        if (high || low) std::fill(q.begin(), q.end(), high ? 255 : 0);
        for (size_t j = 0; j < zero.size(); ++j) {
            zero[j] = high ? 0 : low ? 255 : (s.channels && j == 0) ? 0 :
                      (s.channels && j == 1) ? 255 : 7 + (rng.next() % 235);
            scale[j] = (5.f + static_cast<float>(rng.next() % 129)) / 19001.f;
        }
        for (float& value : bias) value = static_cast<float>(static_cast<int>(rng.next() % 511) - 255) / 197.f;
    }
};

struct Input {
    Floats x;
    Quantized a;

    Input(Shape s, uint32_t seed, int kind, bool suffix) : x(s.m * s.k), a(x.size()) {
        Random rng{seed};
        for (float& v : x) {
            int r = static_cast<int>(rng.next() % 999);
            v = static_cast<float>(r - 370) / 227.f;
            if (kind == 1) v = 0.f;
            if (kind == 2) v = (r % 254) + 0.5f;
            if (kind == 3) v = -(r % 254) - 0.5f;
            if (kind == 4 || kind == 9) v = (r % 254) - 93.5f;
            if (kind == 5 || kind == 7) v = 255.f;
            if (kind == 6 || kind == 8) v = -255.f;
        }
        if (kind == 2) x.back() = 255.f;
        if (kind == 3) x.back() = -255.f;
        if (kind == 4) {
            x.front() = -94.f;
            x.back() = 161.f;
        }
        if (kind == 9) {
            x.front() = -93.5f;
            x.back() = 161.5f;
        }
        if (suffix) x.back() = -15.625f;
        quantize(x, a);
    }
};

struct Answer {
    Integers sums;
    Floats value;

    explicit Answer(Shape s) : sums(s.m * s.n), value(sums.size()) {}
};

inline Answer oracle(const Weights& w, const Quantized& a) {
    const auto s = w.s;
    Answer answer(s);
    for (size_t i = 0; i < s.m; ++i) {
        std::vector<int64_t> row(s.n);
        for (size_t t = 0; t < s.k; ++t) {
            int64_t lhs = int(a.q[i * s.k + t]) - int(a.zero);
            for (size_t j = 0; j < s.n; ++j) {
                int rhs = int(w.q[t * s.n + j]) - int(w.zero[s.channels ? j : 0]);
                row[j] += lhs * rhs;
            }
        }
        for (size_t j = 0; j < s.n; ++j) {
            require(row[j] >= INT32_MIN && row[j] <= INT32_MAX, "int32_range");
            size_t index = i * s.n + j;
            answer.sums[index] = static_cast<int32_t>(row[j]);
            float scale = a.scale * w.scale[s.channels ? j : 0];
            float scaled = static_cast<float>(row[j]) * scale;
            answer.value[index] = s.bias ? scaled + w.bias[j] : scaled;
        }
    }
    return answer;
}

template<typename T>
inline void exact(const std::vector<T>& got, const std::vector<T>& expected, const std::string& label) {
    require(got.size() == expected.size(), label + "_shape");
    if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(T)) == 0) return;
    size_t errors = 0, first = got.size();
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &expected[i], sizeof(T)) != 0) {
            ++errors;
            first = std::min(first, i);
        }
    }
    throw std::runtime_error(label + "_mismatch_" + std::to_string(errors) + "_first_" + std::to_string(first));
}

inline void exact_input(const Quantized& got, const Quantized& expected) {
    require(got.zero == expected.zero, "activation_zero");
    require(std::bit_cast<uint32_t>(got.scale) == std::bit_cast<uint32_t>(expected.scale), "activation_scale");
    exact(got.q, expected.q, "activation_bytes");
}
}
