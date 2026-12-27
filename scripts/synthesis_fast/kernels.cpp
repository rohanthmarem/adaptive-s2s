#define RegisterCustomOps RegisterReferenceSynthesisOps
#include "../synthesis_cpu.cpp"
#undef RegisterCustomOps
#include <arm_neon.h>
#include <cstddef>
#include <vector>

namespace {

struct AffineRows {
    int channels;
    int frames;
    int tasks;
    const float* source;
    const float* scale;
    const float* shift;
    const float* alpha;
    const float* inverse;
    float* output;
    float* scratch;

    static void run(void* data, size_t task) noexcept {
        auto& work = *static_cast<AffineRows*>(data);
        const int frames = work.frames;
        const int first = static_cast<int>(task) * work.channels / work.tasks;
        const int last = static_cast<int>(task + 1) * work.channels / work.tasks;
        auto* wave = work.scratch + task * frames;
        for (int c = first; c < last; ++c) {
            const auto* src = work.source + c * frames;
            auto* dest = work.output + c * frames;
            const float scale = work.scale[c];
            const float shift = work.shift[c];
            const float alpha = work.alpha[c];
            const float inverse = work.inverse[c];
            for (int j = 0; j < frames; ++j) {
                dest[j] = scale * src[j] + shift;
                wave[j] = alpha * dest[j];
            }
            vvsinf(wave, wave, &frames);
            for (int j = 0; j < frames; ++j) {
                dest[j] = dest[j] + wave[j] * wave[j] * inverse;
            }
        }
    }
};

Ort::Status affine_snake(OrtKernelContext* context, const Tensor& x, const Tensor& scale, const Tensor& shift,
                         const Tensor& alpha, const Tensor& inverse, Tensor* out) {
    if (!valid_audio(x)) {
        return {"Invalid normalized features", ORT_INVALID_ARGUMENT};
    }
    const auto& shape = x.Shape();
    const auto channels = static_cast<int>(shape[1]);
    const auto frames = static_cast<int>(shape[2]);
    for (const auto* coefficient : {&scale, &shift, &alpha, &inverse}) {
        const auto& dims = coefficient->Shape();
        if (dims.size() != 3 || dims[0] != 1 || dims[1] != channels || dims[2] != 1) {
            return {"Expected one affine or Snake coefficient per channel", ORT_INVALID_ARGUMENT};
        }
    }
    const int tasks = channels * frames >= 131072 ? std::min(channels, 4) : 1;
    auto scratch = std::make_unique_for_overwrite<float[]>(tasks * frames);
    AffineRows rows{channels, frames, tasks, x.Data(), scale.Data(), shift.Data(), alpha.Data(), inverse.Data(),
                    out->Allocate(shape), scratch.get()};
    if (tasks == 1) {
        AffineRows::run(&rows, 0);
    } else {
        Ort::KernelContext(context).ParallelFor(AffineRows::run, tasks, 0, &rows);
    }
    return {};
}

constexpr int tile = 256;

void input_transform(const float* src, int stride, float* dst, int plane) {
    auto current = vld4q_f32(src);
    for (int j = 0; j < stride; j += 4) {
        auto next = vld4q_f32(src + 4 * j + 16);
        const auto x0 = current.val[0];
        const auto x1 = current.val[1];
        const auto x2 = current.val[2];
        const auto x3 = current.val[3];
        const auto x4 = vextq_f32(x0, next.val[0], 1);
        const auto x5 = vextq_f32(x1, next.val[1], 1);
        const auto a = x4 - x2 * 4.0f;
        const auto b = x3 - x1 * 4.0f;
        const auto c = x4 - x2;
        const auto d = (x3 - x1) * 2.0f;
        vst1q_f32(dst + j, (x0 - x2) * 4.0f + c);
        vst1q_f32(dst + j + plane, a + b);
        vst1q_f32(dst + j + plane * 2, a - b);
        vst1q_f32(dst + j + plane * 3, c + d);
        vst1q_f32(dst + j + plane * 4, c - d);
        vst1q_f32(dst + j + plane * 5, (x5 - x3) - d * 2.0f);
        current = next;
    }
}

void output_transform(const float* src, int plane, float* dst, int count, float bias) {
    const auto offset = vdupq_n_f32(bias);
    for (int j = 0; 4 * j < count; j += 4) {
        const auto p0 = vld1q_f32(src + j);
        const auto p1 = vld1q_f32(src + j + plane);
        const auto p2 = vld1q_f32(src + j + plane * 2);
        const auto p3 = vld1q_f32(src + j + plane * 3);
        const auto p4 = vld1q_f32(src + j + plane * 4);
        const auto p5 = vld1q_f32(src + j + plane * 5);
        const auto sum12 = p1 + p2;
        const auto sum34 = p3 + p4;
        const auto diff12 = p1 - p2;
        const auto diff34 = p3 - p4;
        float32x4x4_t out;
        out.val[0] = ((sum12 + sum34) + p0) + offset;
        out.val[1] = (diff12 + diff34 * 2.0f) + offset;
        out.val[2] = (sum12 + sum34 * 4.0f) + offset;
        out.val[3] = ((diff12 + diff34 * 8.0f) + p5) + offset;
        if (4 * j + 16 <= count) {
            vst4q_f32(dst + 4 * j, out);
        } else {
            alignas(64) float tail[16];
            vst4q_f32(tail, out);
            std::copy_n(tail, count - 4 * j, dst + 4 * j);
        }
    }
}

struct StaticConv {
    int taps = 0;

    StaticConv(const OrtApi*, const OrtKernelInfo* info) {
        const Ort::ConstKernelInfo attributes(info);
        const auto shape = attributes.GetAttributes<int64_t>("kernel_shape");
        if (shape.size() != 1 || (shape[0] != 3 && shape[0] != 7 && shape[0] != 11)) {
            return;
        }
        const std::vector<int64_t> padding(2, shape[0] / 2);
        const std::vector<int64_t> unit{1};
        if (attributes.GetAttributes<int64_t>("dilations") == unit &&
            attributes.GetAttributes<int64_t>("strides") == unit &&
            attributes.GetAttributes<int64_t>("pads") == padding && attributes.GetAttribute<int64_t>("group") == 1) {
            taps = static_cast<int>(shape[0]);
        }
    }

    Ort::Status Compute(const Tensor& x, const Tensor& weights, const Tensor& bias, Tensor* out) {
        if (!valid_audio(x) || taps == 0) {
            return {"Unsupported static convolution", ORT_INVALID_ARGUMENT};
        }
        const auto& shape = x.Shape();
        const auto& kernel = weights.Shape();
        const int groups = (taps + 2) / 3;
        const int channels = static_cast<int>(shape[1]);
        const int frames = static_cast<int>(shape[2]);
        if (kernel.size() != 4 || kernel[0] != 6 || kernel[1] != channels || kernel[2] != channels ||
            kernel[3] != groups || bias.NumberOfElement() != channels) {
            return {"Invalid static filter layout", ORT_INVALID_ARGUMENT};
        }
        SingleThreadBlas thread;
        if (!thread.active) {
            return {"Could not limit Accelerate to one thread", ORT_FAIL};
        }
        const int features = channels * groups;
        const int pad = taps / 2;
        const int max_stride = std::min(tile, (frames + 15) / 16 * 4);
        auto storage = std::make_unique_for_overwrite<float[]>(6 * (features + channels) * max_stride);
        auto* window = storage.get();
        auto* products = window + 6 * features * max_stride;
        const auto* data = x.Data();
        const auto* matrix = weights.Data();
        const auto* offsets = bias.Data();
        auto* output = out->Allocate(shape);
        alignas(64) float row[4 * tile + 32];
        for (int start = 0; start < frames; start += 4 * tile) {
            const int count = std::min(frames - start, 4 * tile);
            const int stride = (count + 15) / 16 * 4;
            const int span = 4 * stride + 32;
            const int origin = start - pad;
            const int first = std::clamp(-origin, 0, span);
            const int last = std::clamp(frames - origin, first, span);
            for (int i = 0; i < channels; ++i) {
                std::fill_n(row, first, 0.0f);
                std::copy_n(data + i * frames + (origin + first), last - first, row + first);
                std::fill(row + last, row + span, 0.0f);
                for (int g = 0; g < groups; ++g) {
                    input_transform(row + 3 * g, stride, window + (i * groups + g) * stride, features * stride);
                }
            }
            for (int t = 0; t < 6; ++t) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, channels, stride, features, 1.0f,
                            matrix + t * channels * features, features, window + t * features * stride, stride,
                            0.0f, products + t * channels * stride, stride);
            }
            for (int i = 0; i < channels; ++i) {
                output_transform(products + i * stride, channels * stride, output + i * frames + start, count, offsets[i]);
            }
        }
        return {};
    }
};

struct FastOps {
    Operation activation{Ort::Custom::CreateLiteCustomOp("SpeechAffineSnake", "CPUExecutionProvider", affine_snake)};
    Operation convolution{Ort::Custom::CreateLiteCustomOp<StaticConv>("SpeechStaticConv", "CPUExecutionProvider")};
    Ort::CustomOpDomain domain{"adaptive.fast"};

    FastOps() {
        domain.Add(activation.get());
        domain.Add(convolution.get());
    }
};

}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    if (auto* status = RegisterReferenceSynthesisOps(options, base)) {
        return status;
    }
    try {
        static FastOps fast;
        return Ort::GetApi().AddCustomOpDomain(options, fast.domain);
    } catch (const std::exception& error) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, error.what());
    }
}
