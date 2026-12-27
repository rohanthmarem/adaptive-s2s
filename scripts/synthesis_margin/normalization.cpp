#define RegisterCustomOps RegisterControlOps
#include "../synthesis_cpu.cpp"
#undef RegisterCustomOps
#include <cmath>

namespace {
using Margins = Ort::Custom::Tensor<int64_t>;

struct Context {
    int channels;
    int length;
    int factor;
    int tasks;
    int left;
    int right;
    float epsilon;
    const float* input;
    const float* gamma;
    const float* beta;
    const float* alpha;
    const float* reciprocal;
    float* output;
    float* scratch;

    template<bool squared>
    static float reduce(const float* samples, int size) {
        float sum;
        if constexpr (squared) {
            vDSP_svesq(samples, 1, &sum, size);
        } else {
            vDSP_sve(samples, 1, &sum, size);
        }
        return sum;
    }

    template<bool squared>
    float moment(const float* samples) const {
        double sum = reduce<squared>(samples, length);
        if (left) {
            sum += 0.5 * left * reduce<squared>(samples + factor, 2 * factor);
        }
        if (right) {
            sum += 0.5 * right * reduce<squared>(samples + length - 3 * factor, 2 * factor);
        }
        return static_cast<float>(sum / (length + factor * (left + right)));
    }

    static void compute(void* state, size_t job) noexcept {
        auto& data = *static_cast<Context*>(state);
        const int n = data.length;
        const int first = static_cast<int>(job) * data.channels / data.tasks;
        const int last = static_cast<int>(job + 1) * data.channels / data.tasks;
        float* wave = data.scratch + job * n;
        for (int c = first; c < last; ++c) {
            const float* src = data.input + c * n;
            float* out = data.output + c * n;
            const float mean = data.moment<false>(src);
            for (int i = 0; i < n; ++i) {
                out[i] = src[i] - mean;
            }
            const float stddev = std::sqrt(data.moment<true>(out) + data.epsilon);
            const float gamma = data.gamma[c];
            const float beta = data.beta[c];
            const float scale = data.alpha[c];
            const float reciprocal = data.reciprocal[c];
            for (int i = 0; i < n; ++i) {
                out[i] = gamma * (out[i] / stddev) + beta;
                wave[i] = scale * out[i];
            }
            vvsinf(wave, wave, &n);
            for (int i = 0; i < n; ++i) {
                out[i] = out[i] + wave[i] * wave[i] * reciprocal;
            }
        }
    }
};

Ort::Status context_snake(OrtKernelContext* ctx, const Tensor& x, const Tensor& gamma, const Tensor& beta,
                      const Tensor& alpha, const Tensor& reciprocal, const Tensor& epsilon,
                      const Margins& margins, Tensor* out) {
    if (!valid_audio(x) || margins.NumberOfElement() != 2 || epsilon.NumberOfElement() != 1 ||
        !std::isfinite(epsilon.Data()[0]) || epsilon.Data()[0] <= 0.0f) {
        return {"Invalid normalization inputs", ORT_INVALID_ARGUMENT};
    }
    const auto& shape = x.Shape();
    const int channels = static_cast<int>(shape[1]);
    const int length = static_cast<int>(shape[2]);
    const int factor = channels == 128 ? 60 : 10;
    const auto* sides = margins.Data();
    if ((channels != 128 && channels != 256) || length % factor != (channels == 128 ? 1 : 0) ||
        sides[0] < 0 || sides[0] > 22 || sides[1] < 0 || sides[1] > 16 ||
        ((sides[0] || sides[1]) && length < 6 * factor)) {
        return {"Invalid generator stage or omitted context", ORT_INVALID_ARGUMENT};
    }
    for (auto* parameter : {&gamma, &beta, &alpha, &reciprocal}) {
        const auto& dims = parameter->Shape();
        if (dims.size() != 3 || dims[0] != 1 || dims[1] != channels || dims[2] != 1) {
            return {"Invalid per-channel coefficient", ORT_INVALID_ARGUMENT};
        }
    }
    const int tasks = length * channels >= 131072 ? 4 : 1;
    auto scratch = std::make_unique_for_overwrite<float[]>(tasks * length);
    Context context{channels, length, factor, tasks, static_cast<int>(sides[0]), static_cast<int>(sides[1]),
                    epsilon.Data()[0], x.Data(), gamma.Data(), beta.Data(), alpha.Data(), reciprocal.Data(),
                    out->Allocate(shape), scratch.get()};
    if (tasks == 1) {
        Context::compute(&context, 0);
    } else {
        Ort::KernelContext(ctx).ParallelFor(Context::compute, tasks, 0, &context);
    }
    return {};
}

struct MarginOps {
    Operation norm{Ort::Custom::CreateLiteCustomOp("SpeechContext", "CPUExecutionProvider", context_snake)};
    Ort::CustomOpDomain domain{"adaptive.margin"};
    MarginOps() { domain.Add(norm.get()); }
};
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    if (auto* status = RegisterControlOps(options, base)) {
        return status;
    }
    try {
        static MarginOps ops;
        return Ort::GetApi().AddCustomOpDomain(options, ops.domain);
    } catch (const std::exception& error) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, error.what());
    }
}
