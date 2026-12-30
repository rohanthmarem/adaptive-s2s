#include "d50_frozen.h"

namespace {
Ort::Status affine(const Tensor& x, const Tensor& scale, const Tensor& shift,
                   const Tensor& alpha, const Tensor& inverse, Tensor* result) {
    if (!valid_audio(x)) return {"Invalid normalized features", ORT_INVALID_ARGUMENT};
    const auto& shape = x.Shape();
    const int channels = static_cast<int>(shape[1]);
    const int frames = static_cast<int>(shape[2]);
    for (const auto* value : {&scale, &shift, &alpha, &inverse}) {
        const auto& dims = value->Shape();
        if (dims.size() != 3 || dims[0] != 1 || dims[1] != channels || dims[2] != 1) {
            return {"Invalid per-channel shape", ORT_INVALID_ARGUMENT};
        }
    }
    const auto input = x.Data();
    const auto factors = scale.Data();
    const auto bias = shift.Data();
    const auto frequencies = alpha.Data();
    const auto reciprocals = inverse.Data();
    auto output = result->Allocate(shape);
    auto scratch = std::make_unique_for_overwrite<float[]>(2 * frames);
    return distribute(channels, frames, 0, 0, channels, [&](int role, int i) noexcept {
        const int offset = i * frames;
        AffineRows row{1, frames, 1, input + offset, factors + i, bias + i, frequencies + i,
                       reciprocals + i, output + offset, scratch.get() + role * frames};
        AffineRows::run(&row, 0);
        return frames;
    });
}

struct AffineOps {
    Operation convolution{Ort::Custom::CreateLiteCustomOp<TiledConv>("SpeechConv", "CPUExecutionProvider")};
    Operation activation{Ort::Custom::CreateLiteCustomOp("SpeechAffineSnake", "CPUExecutionProvider", affine)};
    Ort::CustomOpDomain speech{"adaptive.speech"};
    Ort::CustomOpDomain fast{"adaptive.fast"};

    AffineOps() {
        speech.Add(convolution.get());
        fast.Add(activation.get());
    }
};
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    static const OrtApi* api = [base] {
        auto current = base->GetApi(ORT_API_VERSION);
        if (current) Ort::InitApi(current);
        return current;
    }();
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "Rebuild D50 for this ONNX Runtime");
    try {
        static AffineOps ops;
        if (auto error = api->AddCustomOpDomain(options, ops.speech)) return error;
        return api->AddCustomOpDomain(options, ops.fast);
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}
