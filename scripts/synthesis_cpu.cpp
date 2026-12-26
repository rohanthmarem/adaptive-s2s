#define ORT_API_MANUAL_INIT
#define ACCELERATE_NEW_LAPACK
#include "onnxruntime_lite_custom_op.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <memory>

namespace {
using Tensor = Ort::Custom::Tensor<float>;
using Operation = std::unique_ptr<Ort::Custom::OrtLiteCustomOp>;

bool valid_audio(const Tensor& x) {
    const auto& shape = x.Shape();
    return shape.size() == 3 && shape[0] == 1 && shape[1] > 0 && shape[1] <= 256 &&
           shape[2] > 0 && shape[2] <= 1'000'000;
}

struct SingleThreadBlas {
    BLAS_THREADING previous = BLASGetThreading();
    bool active = BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
    ~SingleThreadBlas() { BLASSetThreading(previous); }
};

struct SpeechConv {
    int64_t dilation;

    SpeechConv(const OrtApi*, const OrtKernelInfo* info)
        : dilation(Ort::ConstKernelInfo(info).GetAttributes<int64_t>("dilations").at(0)) {}

    Ort::Status Compute(const Tensor& x, const Tensor& weights, const Tensor& bias, Tensor* result) {
        const auto& shape = x.Shape();
        const auto& kernel = weights.Shape();
        if (!valid_audio(x) || kernel.size() != 3 || kernel[0] != shape[1] || kernel[1] != shape[1] ||
            kernel[2] < 1 || kernel[2] > 11 || kernel[2] % 2 != 1 || bias.NumberOfElement() != shape[1] ||
            dilation < 1 || dilation > 5) {
            return {"Invalid speech convolution dimensions", ORT_INVALID_ARGUMENT};
        }
        SingleThreadBlas thread;
        if (!thread.active) {
            return {"Could not limit Accelerate to one thread", ORT_FAIL};
        }
        constexpr int tile = 384;
        const int channels = static_cast<int>(shape[1]);
        const int frames = static_cast<int>(shape[2]);
        const int taps = static_cast<int>(kernel[2]);
        const int tap_spacing = static_cast<int>(dilation);
        const int features = taps * channels;
        const auto capacity = static_cast<size_t>(features * std::min(frames, tile));
        auto window = std::make_unique_for_overwrite<float[]>(capacity);
        const auto source = x.Data();
        const auto offsets = bias.Data();
        const auto matrix = weights.Data();
        auto output = result->Allocate(shape);
        for (int start = 0; start < frames; start += tile) {
            const int count = std::min(frames - start, tile);
            for (int i = 0; i < channels; ++i) {
                for (int tap = 0; tap < taps; ++tap) {
                    const int src = start + (tap - taps / 2) * tap_spacing;
                    const int first = std::clamp(-src, 0, count);
                    const int last = std::clamp(frames - src, first, count);
                    auto dest = window.get() + (i * taps + tap) * count;
                    std::fill_n(dest, first, 0.0f);
                    if (last > first) {
                        std::copy_n(source + i * frames + (src + first), last - first, dest + first);
                    }
                    std::fill(dest + last, dest + count, 0.0f);
                }
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, channels, count, features, 1.0f,
                        matrix, features, window.get(), count, 0.0f, output + start, frames);
        }
        for (int i = 0; i < channels; ++i) {
            auto row = output + i * frames;
            const float offset = offsets[i];
            for (int j = 0; j < frames; ++j) {
                row[j] += offset;
            }
        }
        return {};
    }
};

Ort::Status snake(const Tensor& x, const Tensor& alpha, const Tensor& inverse, Tensor* result) {
    const auto& shape = x.Shape();
    if (!valid_audio(x) || alpha.NumberOfElement() != shape[1] || inverse.NumberOfElement() != shape[1]) {
        return {"Invalid Snake activation dimensions", ORT_INVALID_ARGUMENT};
    }
    const int frames = static_cast<int>(shape[2]);
    auto output = result->Allocate(shape);
    const auto source = x.Data();
    const auto scales = alpha.Data();
    const auto reciprocals = inverse.Data();
    for (int i = 0; i < shape[1]; ++i) {
        auto src = source + i * frames;
        auto row = output + i * frames;
        const float scale = scales[i];
        const float reciprocal = reciprocals[i];
        for (int j = 0; j < frames; ++j) {
            row[j] = src[j] * scale;
        }
        vvsinf(row, row, &frames);
        for (int j = 0; j < frames; ++j) {
            row[j] = src[j] + row[j] * row[j] * reciprocal;
        }
    }
    return {};
}

struct SynthesisOps {
    Operation convolution{Ort::Custom::CreateLiteCustomOp<SpeechConv>("SpeechConv", "CPUExecutionProvider")};
    Operation activation{Ort::Custom::CreateLiteCustomOp("SpeechSnake", "CPUExecutionProvider", snake)};
    Ort::CustomOpDomain domain{"adaptive.speech"};

    SynthesisOps() {
        domain.Add(convolution.get());
        domain.Add(activation.get());
    }
};
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    static const OrtApi* api = [base] {
        auto current = base->GetApi(ORT_API_VERSION);
        if (current) {
            Ort::InitApi(current);
        }
        return current;
    }();
    if (!api) {
        return base->GetApi(1)->CreateStatus(ORT_FAIL, "Rebuild synthesis operators for this ONNX Runtime");
    }
    try {
        static SynthesisOps ops;
        return api->AddCustomOpDomain(options, ops.domain);
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}
