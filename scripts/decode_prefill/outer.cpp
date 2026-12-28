#include <arm_sme.h>
#include <cstddef>
#include <cstdint>

extern "C" {
size_t d16_vector_bytes() {
    return svcntsb();
}

__arm_new("za") __arm_locally_streaming
void d16_outer(const float* inputs, const float* weights, float* output, float* partial,
               size_t rows, size_t depth) {
    const auto all = svptrue_b32();
    const auto zero = svdup_n_f32(0);
    for (size_t n = 0; n < 128; n += 16) {
        for (size_t m = 0; m < rows; m += 16) {
            for (size_t r = 0; r < 8; ++r) {
                const float* x = inputs + (m + 2 * r) * depth;
                const float* w = weights + (n + 2 * r) * depth;
                svzero_za();
                for (size_t i = 0; i < depth / 32; ++i) {
                    svmopa_za32_f32_m(0, all, all, svld1_f32(all, x), svld1_f32(all, w));
                    svmopa_za32_f32_m(1, all, all, svld1_f32(all, x + 16), svld1_f32(all, w + 16));
                    svmopa_za32_f32_m(2, all, all, svld1_f32(all, x + 32), svld1_f32(all, w + 32));
                    svmopa_za32_f32_m(3, all, all, svld1_f32(all, x + 48), svld1_f32(all, w + 48));
                    x += 64;
                    w += 64;
                }
                for (uint32_t i = 0; i < 16; ++i) {
                    auto a = svread_hor_za32_f32_m(zero, all, 0, i);
                    auto b = svread_hor_za32_f32_m(zero, all, 1, i);
                    auto c = svread_hor_za32_f32_m(zero, all, 2, i);
                    auto d = svread_hor_za32_f32_m(zero, all, 3, i);
                    auto first = svadd_f32_x(all, a, c);
                    auto second = svadd_f32_x(all, b, d);
                    svst1_f32(all, partial + r * 256 + i * 16, svadd_f32_x(all, first, second));
                }
            }
            for (size_t i = 0; i < 16; ++i) {
                const float* p = partial + i * 16;
                auto a = svadd_f32_x(all, svld1_f32(all, p), svld1_f32(all, p + 1024));
                auto b = svadd_f32_x(all, svld1_f32(all, p + 256), svld1_f32(all, p + 1280));
                auto c = svadd_f32_x(all, svld1_f32(all, p + 512), svld1_f32(all, p + 1536));
                auto d = svadd_f32_x(all, svld1_f32(all, p + 768), svld1_f32(all, p + 1792));
                auto left = svadd_f32_x(all, a, b);
                auto right = svadd_f32_x(all, c, d);
                auto value = svadd_f32_x(all, svadd_f32_x(all, left, right), zero);
                svst1_f32(all, output + (m + i) * 128 + n, value);
            }
        }
    }
}
}
