#include <arm_sme.h>
#include <cstddef>
#include <cstdint>

size_t streaming_bytes() {
    return svcntsb();
}

__arm_new("za") __arm_locally_streaming
void outer_product(const uint8_t* a, const uint8_t* b, uint32_t* result,
                   size_t rows, size_t cols, size_t depth) {
    const auto bytes = svptrue_b8();
    const auto words = svptrue_b32();
    const auto none = svdup_n_u32(0);
    for (size_t i = 0; i < rows; i += 16) {
        for (size_t j = 0; j < cols; j += 64) {
            const auto* left = a + i * depth;
            const auto* right = b + j * depth;
            svzero_za();
            for (size_t t = 0; t < depth; t += 4) {
                const auto lhs = svld1_u8(bytes, left);
                svmopa_za32_u8_m(0, bytes, bytes, lhs, svld1_u8(bytes, right));
                svmopa_za32_u8_m(1, bytes, bytes, lhs, svld1_u8(bytes, right + 64));
                svmopa_za32_u8_m(2, bytes, bytes, lhs, svld1_u8(bytes, right + 128));
                svmopa_za32_u8_m(3, bytes, bytes, lhs, svld1_u8(bytes, right + 192));
                left += 64;
                right += 256;
            }
            for (uint32_t row = 0; row < 16; ++row) {
                auto* target = result + (i + row) * cols + j;
                svst1_u32(words, target, svread_hor_za32_u32_m(none, words, 0, row));
                svst1_u32(words, target + 16, svread_hor_za32_u32_m(none, words, 1, row));
                svst1_u32(words, target + 32, svread_hor_za32_u32_m(none, words, 2, row));
                svst1_u32(words, target + 48, svread_hor_za32_u32_m(none, words, 3, row));
            }
        }
    }
}
