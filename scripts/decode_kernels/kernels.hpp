#pragma once

#include "fixtures.hpp"
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

size_t streaming_bytes();
void outer_product(const uint8_t*, const uint8_t*, uint32_t*, size_t, size_t, size_t);

namespace k1 {
inline void quantize_neon(const Floats& x, Quantized& out) {
    auto vmin = vdupq_n_f32(0);
    auto vmax = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 4 <= x.size(); i += 4) {
        auto v = vld1q_f32(x.data() + i);
        vmin = vminq_f32(vmin, v);
        vmax = vmaxq_f32(vmax, v);
    }
    float lo = vminvq_f32(vmin);
    float hi = vmaxvq_f32(vmax);
    for (; i < x.size(); ++i) {
        lo = std::min(x[i], lo);
        hi = std::max(x[i], hi);
    }
    out.scale = hi == lo ? 1.f : (hi - lo) / 255.f;
    out.zero = even(-lo / out.scale);
    const auto scale = vdupq_n_f32(out.scale);
    const auto zero = vdupq_n_s32(out.zero);
    auto four = [&](size_t offset) {
        auto q = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x.data() + offset), scale));
        return vqmovun_s32(vaddq_s32(q, zero));
    };
    for (i = 0; i + 8 <= x.size(); i += 8)
        vst1_u8(out.q.data() + i, vqmovn_u16(vcombine_u16(four(i), four(i + 4))));
    for (; i < x.size(); ++i) {
        float shifted = std::nearbyint(x[i] / out.scale) + static_cast<float>(out.zero);
        out.q[i] = static_cast<uint8_t>(std::clamp(shifted, 0.f, 255.f));
    }
}

inline size_t round_up(size_t value, size_t block) {
    return (value + block - 1) / block * block;
}

struct Corrections {
    Shape s;
    Integers shift, zeros;
    Floats factors;
    const Floats& bias;
    Quantized scratch;
    Answer answer;

    explicit Corrections(const Weights& w) :
            s(w.s), shift(s.n), zeros(s.n), factors(s.n), bias(w.bias),
            scratch(s.dynamic ? s.m * s.k : 0), answer(s) {
        for (size_t j = 0; j < s.n; ++j) {
            zeros[j] = w.zero[s.channels ? j : 0];
            factors[j] = w.scale[s.channels ? j : 0];
            shift[j] = static_cast<int>(s.k) * zeros[j];
        }
        for (size_t t = 0; t < s.k; ++t) {
            for (size_t j = 0; j < s.n; ++j)
                shift[j] -= w.q[t * s.n + j];
        }
    }

    size_t metadata_bytes() const {
        return s.n * (sizeof(float) + 2 * sizeof(int32_t));
    }

    const Quantized& activation(const Input& in) {
        if (!s.dynamic) return in.a;
        quantize_neon(in.x, scratch);
        return scratch;
    }

    void finish(const Quantized& a, const uint32_t* raw, size_t stride, bool record) {
        for (size_t i = 0; i < s.m; ++i) {
            int sum = 0;
            for (size_t t = 0; t < s.k; ++t) sum += a.q[i * s.k + t];
            size_t j = 0;
            for (; j + 4 <= s.n; j += 4) {
                auto dot = vreinterpretq_s32_u32(vld1q_u32(raw + i * stride + j));
                dot = vmlsq_n_s32(dot, vld1q_s32(zeros.data() + j), sum);
                dot = vmlaq_n_s32(dot, vld1q_s32(shift.data() + j), a.zero);
                if (record) vst1q_s32(answer.sums.data() + i * s.n + j, dot);
                auto scale = vmulq_n_f32(vld1q_f32(factors.data() + j), a.scale);
                auto value = vmulq_f32(vcvtq_f32_s32(dot), scale);
                if (s.bias) value = vaddq_f32(value, vld1q_f32(bias.data() + j));
                vst1q_f32(answer.value.data() + i * s.n + j, value);
            }
            for (; j < s.n; ++j) {
                int32_t dot = static_cast<int32_t>(raw[i * stride + j]) - sum * zeros[j] + a.zero * shift[j];
                if (record) answer.sums[i * s.n + j] = dot;
                float scale = a.scale * factors[j];
                float value = static_cast<float>(dot) * scale;
                answer.value[i * s.n + j] = s.bias ? value + bias[j] : value;
            }
        }
    }
};

struct BytePanels : Corrections {
    const size_t rows, cols, depth;
    Bytes left, right;
    std::vector<uint32_t> accum;

    explicit BytePanels(const Weights& w) :
            Corrections(w), rows(round_up(s.m, 16)), cols(round_up(s.n, 64)), depth(round_up(s.k, 4)),
            left(rows * depth), right(cols * depth), accum(rows * cols) {
        for (size_t j = 0; j < s.n; j += 64) {
            for (size_t t = 0; t < s.k; t += 4) {
                auto* to = right.data() + j * depth + t * 64;
                if (t + 4 <= s.k && j + 64 <= s.n) {
                    for (size_t c = 0; c < 64; c += 16) {
                        auto* from = w.q.data() + t * s.n + j + c;
                        uint8x16x4_t panel = {{
                            vld1q_u8(from), vld1q_u8(from + s.n),
                            vld1q_u8(from + 2 * s.n), vld1q_u8(from + 3 * s.n)
                        }};
                        vst4q_u8(to + c * 4, panel);
                    }
                } else {
                    for (size_t c = 0; c < std::min<size_t>(64, s.n - j); ++c)
                        for (size_t d = 0; d < std::min<size_t>(4, s.k - t); ++d)
                            to[c * 4 + d] = w.q[(t + d) * s.n + j + c];
                }
            }
        }
    }

    size_t packed_bytes() const { return metadata_bytes() + right.size(); }

    void pack_left(const Quantized& a) {
        for (size_t i = 0; i < s.m; ++i) {
            const auto* src = a.q.data() + i * s.k;
            auto* to = left.data() + (i / 16 * 16) * depth + (i % 16) * 4;
            size_t t = 0;
            for (; t + 4 <= s.k; t += 4) std::memcpy(to + t * 16, src + t, 4);
            if (t < s.k) std::memcpy(to + t * 16, src + t, s.k - t);
        }
    }

    void dot_products(const Quantized& a) {
        for (size_t i = 0; i < s.m; ++i) {
            const auto* src = a.q.data() + i * s.k;
            for (size_t j = 0; j < cols; j += 64) {
                const auto* panel = right.data() + j * depth;
                uint32x4_t sums[16] = {};
                auto accumulate = [&](uint32_t word) {
                    const auto lhs = vreinterpretq_u8_u32(vdupq_n_u32(word));
                    #pragma clang loop unroll(full)
                    for (size_t r = 0; r < 16; ++r)
                        sums[r] = vdotq_u32(sums[r], vld1q_u8(panel + r * 16), lhs);
                    panel += 256;
                };
                size_t t = 0;
                for (; t + 4 <= s.k; t += 4) {
                    uint32_t word;
                    std::memcpy(&word, src + t, 4);
                    accumulate(word);
                }
                if (t < s.k) {
                    uint32_t word = 0;
                    for (size_t k = t; k < s.k; ++k)
                        word |= static_cast<uint32_t>(src[k]) << ((k - t) * 8);
                    accumulate(word);
                }
                #pragma clang loop unroll(full)
                for (size_t r = 0; r < 16; ++r)
                    vst1q_u32(accum.data() + i * cols + j + 4 * r, sums[r]);
            }
        }
    }

    void run(const Input& input, bool record, bool neon_only = false) {
        const auto& a = activation(input);
        if (neon_only || s.m == 1) {
            dot_products(a);
        } else {
            pack_left(a);
            outer_product(left.data(), right.data(), accum.data(), rows, cols, depth);
        }
        finish(a, accum.data(), cols, record);
    }
};

struct BlasPanels : Corrections {
    Floats left, right, partial;
    Integers column_sums;
    std::vector<uint32_t> accum;

    explicit BlasPanels(const Weights& w) :
            Corrections(w), left(s.m * s.k), right(s.k * s.n), partial(s.m * s.n),
            column_sums(s.n), accum(s.m * s.n) {
        for (size_t k = 0; k < w.q.size(); ++k) right[k] = static_cast<float>(w.q[k]) - 128.f;
        for (size_t j = 0; j < s.n; ++j)
            column_sums[j] = static_cast<int>(s.k) * zeros[j] - shift[j];
    }

    size_t packed_bytes() const {
        return metadata_bytes() + right.size() * sizeof(float) + column_sums.size() * sizeof(int32_t);
    }

    void run(const Input& input, bool record) {
        const auto& a = activation(input);
        for (size_t i = 0; i < left.size(); ++i) left[i] = static_cast<float>(a.q[i]) - 128.f;
        for (size_t t = 0; t < s.k; t += 1024) {
            const size_t count = std::min<size_t>(s.k - t, 1024);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s.m, s.n, count, 1.f,
                        left.data() + t, s.k, right.data() + t * s.n, s.n, 0.f, partial.data(), s.n);
            for (size_t ij = 0; ij < partial.size(); ++ij) {
                uint32_t block = static_cast<uint32_t>(static_cast<int32_t>(partial[ij]));
                accum[ij] = t ? accum[ij] + block : block;
            }
        }
        for (size_t i = 0; i < s.m; ++i) {
            int32_t sum = -static_cast<int32_t>(s.k) * 128;
            for (size_t t = 0; t < s.k; ++t) sum += a.q[i * s.k + t];
            for (size_t j = 0; j < s.n; ++j)
                accum[i * s.n + j] += static_cast<uint32_t>(128 * (sum + column_sums[j]));
        }
        finish(a, accum.data(), s.n, record);
    }
};
}
