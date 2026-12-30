#define RegisterCustomOps D56RegisterSerial
#define valid_audio valid_serial_audio
#include "../synthesis_cpu.cpp"
#undef valid_audio
#undef RegisterCustomOps
#define RegisterCustomOps D56RegisterTiled
#include "../decode_d49_tiles.cpp"
#undef RegisterCustomOps

namespace {
struct CallScope {
    bool active;
    int tiled;
    int convolution;
    int activation;
};

thread_local CallScope scope{};

struct DispatchConv {
    SpeechConv serial;
    TiledConv parallel;

    DispatchConv(const OrtApi* api, const OrtKernelInfo* info)
        : serial(api, info), parallel(api, info) {}

    Ort::Status Compute(const Tensor& x, const Tensor& weights, const Tensor& bias, Tensor* result) {
        if (!scope.active || ++scope.convolution > 48) return {"Unexpected D56 convolution", ORT_FAIL};
        if (scope.tiled) return parallel.Compute(x, weights, bias, result);
        return serial.Compute(x, weights, bias, result);
    }
};

Ort::Status dispatch_snake(const Tensor& x, const Tensor& alpha, const Tensor& inverse, Tensor* result) {
    if (!scope.active || ++scope.activation > 48) return {"Unexpected D56 activation", ORT_FAIL};
    if (scope.tiled) return rows(x, alpha, inverse, result);
    return snake(x, alpha, inverse, result);
}

struct DispatchOps {
    Operation convolution{Ort::Custom::CreateLiteCustomOp<DispatchConv>("SpeechConv", "CPUExecutionProvider")};
    Operation activation{Ort::Custom::CreateLiteCustomOp("SpeechSnake", "CPUExecutionProvider", dispatch_snake)};
    Ort::CustomOpDomain domain{"adaptive.speech"};

    DispatchOps() {
        domain.Add(convolution.get());
        domain.Add(activation.get());
    }
};
}

extern "C" ORT_EXPORT int D56Begin(int tiled) {
    if (scope.active || (tiled != 0 && tiled != 1)) return -1;
    scope = {true, tiled, 0, 0};
    return 0;
}

extern "C" ORT_EXPORT int D56End(int* destination) {
    if (!scope.active || !destination) return -1;
    destination[0] = scope.tiled;
    destination[1] = scope.convolution;
    destination[2] = scope.activation;
    scope = {};
    return 0;
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    static const OrtApi* api = [base] {
        auto current = base->GetApi(ORT_API_VERSION);
        if (current) Ort::InitApi(current);
        return current;
    }();
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "Rebuild D56 for this ONNX Runtime");
    try {
        static DispatchOps ops;
        return api->AddCustomOpDomain(options, ops.domain);
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}
