#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <sys/types.h>
#include <sys/sysctl.h>

extern "C" size_t d16_vector_bytes();
extern "C" void d16_outer(const float*, const float*, float*, float*, size_t, size_t);

namespace {
bool enabled(const char* key) {
    int value = 0;
    size_t length = sizeof(value);
    return sysctlbyname(key, &value, &length, nullptr, 0) == 0 && length == sizeof(value) && value == 1;
}

bool normal_rounding() {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr & 0x04C81F03ULL) == 0;
}

bool geometry(size_t k, size_t n) {
    return (k == 1024 && (n == 512 || n == 2048 || n == 3584 || n == 4096 || n == 6144))
        || ((k == 2048 || k == 3584) && n == 1024);
}

inline void columns(uint32x4_t v, float* to, size_t step) {
    auto half = vreinterpretq_f16_u32(v);
    vst1q_f32(to, vcvt_f32_f16(vget_low_f16(half)));
    vst1q_f32(to + 4 * step, vcvt_high_f32_f16(half));
}

bool pack(const uint16_t* raw, float* out, size_t rows, size_t k) {
    const size_t step = 2 * k;
    auto peak = vdupq_n_u16(0);
    for (size_t base = 0; base < rows; base += 16) {
        for (size_t t = 0; t < 16; t += 4) {
            const size_t row = base + t;
            for (size_t j = 0; j < k; j += 8) {
                const auto a = row < rows ? vld1q_u16(raw + row * k + j) : vdupq_n_u16(0);
                const auto b = row + 1 < rows ? vld1q_u16(raw + (row + 1) * k + j) : vdupq_n_u16(0);
                const auto c = row + 2 < rows ? vld1q_u16(raw + (row + 2) * k + j) : vdupq_n_u16(0);
                const auto d = row + 3 < rows ? vld1q_u16(raw + (row + 3) * k + j) : vdupq_n_u16(0);
                auto ab = vmaxq_u16(vshlq_n_u16(a, 1), vshlq_n_u16(b, 1));
                auto cd = vmaxq_u16(vshlq_n_u16(c, 1), vshlq_n_u16(d, 1));
                peak = vmaxq_u16(peak, vmaxq_u16(ab, cd));
                auto ab0 = vreinterpretq_u32_u16(vtrn1q_u16(a, b));
                auto ab1 = vreinterpretq_u32_u16(vtrn2q_u16(a, b));
                auto cd0 = vreinterpretq_u32_u16(vtrn1q_u16(c, d));
                auto cd1 = vreinterpretq_u32_u16(vtrn2q_u16(c, d));
                float* to = out + base * k + j * 2 + t;
                columns(vtrn1q_u32(ab0, cd0), to, step);
                columns(vtrn1q_u32(ab1, cd1), to + step, step);
                columns(vtrn2q_u32(ab0, cd0), to + 2 * step, step);
                columns(vtrn2q_u32(ab1, cd1), to + 3 * step, step);
            }
        }
    }
    return vmaxvq_u16(peak) < 0xF800;
}
}

extern "C" int d16_support() {
    if (!enabled("hw.optional.arm.FEAT_SME") || !enabled("hw.optional.arm.FEAT_SME2"))
        return 0;
    if (!normal_rounding())
        return 0;
    return static_cast<int>(d16_vector_bytes());
}

extern "C" int d16_linear(const uint16_t* x, const uint16_t* w, uint16_t* y, float* work,
                         size_t count, size_t m, size_t k, size_t n) {
    if (!x || !w || !y || !work || m < 2 || m > 224 || !geometry(k, n))
        return 1;
    const size_t rows = (m + 15) & ~size_t(15);
    if (count < (rows + 128) * k + rows * 128 + 2048 || !normal_rounding())
        return 2;
    auto weights = work + rows * k;
    auto block = weights + 128 * k;
    auto partial = block + rows * 128;
    if (!pack(x, work, m, k))
        return 3;
    for (size_t base = 0; base < n; base += 128) {
        if (!pack(w + base * k, weights, 128, k))
            return 3;
        d16_outer(work, weights, block, partial, rows, k);
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < 128; j += 8) {
                const auto* from = block + i * 128 + j;
                auto lo = vcvt_f16_f32(vld1q_f32(from));
                auto both = vcvt_high_f16_f32(lo, vld1q_f32(from + 4));
                vst1q_u16(y + i * n + base + j, vreinterpretq_u16_f16(both));
            }
        }
    }
    return 0;
}
