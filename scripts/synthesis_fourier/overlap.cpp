#include "uncropped.inc"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <numbers>
#include <time.h>
#include <vector>

namespace {
constexpr int input_width = 32;
constexpr int valid_width = 22;
constexpr int taps = 11;
constexpr int channels = 128;
constexpr int plane = channels * channels;
constexpr int bins = 62;
constexpr int panel = 256;

enum Phase { Preparation, Operator, Direct, Window, Forward, Mix, Inverse, Write, Stages };

struct Stat {
    uint64_t calls{};
    uint64_t transformed{};
    uint64_t samples{};
    uint64_t dilation{};
    uint64_t bytes{};
    uint64_t elapsed[Stages][2]{};
};

Stat stats[12];

struct Timer {
    Stat* record;
    Phase stage;
    uint64_t wall;
    uint64_t cpu;

    Timer(Stat* s, Phase phase) : record(s), stage(phase) {
        if (record) {
            wall = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
        }
    }

    ~Timer() {
        if (record) {
            record->elapsed[stage][1] += clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpu;
            record->elapsed[stage][0] += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - wall;
        }
    }
};

struct Basis {
    float forward[input_width * input_width];
    float inverse[input_width * valid_width];
    double weights[input_width * taps];

    Basis() {
        for (int row = 0; row < input_width; ++row) {
            const bool sine = row > 1 && row % 2;
            const int frequency = row == 1 ? input_width / 2 : row / 2;
            for (int j = 0; j < input_width; ++j) {
                const double angle = 2 * std::numbers::pi * frequency * j / input_width;
                const double value = sine ? -std::sin(angle) : std::cos(angle);
                forward[row * input_width + j] = static_cast<float>(value);
                if (j < valid_width) {
                    inverse[row * valid_width + j] = static_cast<float>(value * (row < 2 ? 1 : 2) / input_width);
                }
                if (j < taps) {
                    weights[row * taps + j] = sine ? -value : value;
                }
            }
        }
    }
};

const Basis& basis() {
    static const Basis matrices;
    return matrices;
}

void pack_weights(const float* source, float* destination) {
    std::vector<double> data(source, source + plane * taps);
    auto transformed = std::make_unique_for_overwrite<double[]>(input_width * plane);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, input_width, plane, taps, 1,
                basis().weights, taps, data.data(), taps, 0, transformed.get(), plane);
    std::copy_n(transformed.get(), 2 * plane, destination);
    for (int k = 2; k < input_width; k += 2) {
        auto block = destination + (2 * k - 2) * plane;
        const auto real = transformed.get() + k * plane;
        const auto imag = real + plane;
        for (int out = 0; out < channels; ++out) {
            auto upper = block + out * (2 * channels);
            auto lower = upper + 2 * plane;
            for (int in = 0; in < channels; ++in) {
                const int j = out * channels + in;
                const float a = static_cast<float>(real[j]);
                const float b = static_cast<float>(imag[j]);
                upper[in] = a;
                upper[channels + in] = -b;
                lower[in] = b;
                lower[channels + in] = a;
            }
        }
    }
}

struct Span {
    int start;
    int count;
};

template<int stride>
void pack_signal(const float* input, int length, const Span* spans, int count, float* rows) {
    for (int c = 0; c < channels; ++c) {
        const auto source = input + c * length;
        for (int q = 0; q < count; ++q) {
            auto row = rows + (c * count + q) * input_width;
            const int first = spans[q].start - stride * (taps / 2);
            if (first >= 0 && first + (input_width - 1) * stride < length) {
                for (int i = 0; i < input_width; ++i) {
                    row[i] = source[first + i * stride];
                }
            } else {
                for (int i = 0; i < input_width; ++i) {
                    const int pos = first + i * stride;
                    row[i] = pos < 0 || pos >= length ? 0.0f : source[pos];
                }
            }
        }
    }
}

template<int stride>
void restore(const float* values, const float* bias, int length, const Span* spans, int count, float* output) {
    for (int c = 0; c < channels; ++c) {
        const auto offset = bias[c];
        auto target = output + c * length;
        for (int q = 0; q < count; ++q) {
            const auto row = values + (c * count + q) * valid_width;
            const int first = spans[q].start;
            if (spans[q].count == valid_width) {
                for (int i = 0; i < valid_width; ++i) {
                    target[first + i * stride] = row[i] + offset;
                }
            } else {
                for (int i = 0; i < spans[q].count; ++i) {
                    target[first + i * stride] = row[i] + offset;
                }
            }
        }
    }
}

void multiply(const float* weights, const float* signal, int count, float* result) {
    for (int k = 0; k < input_width; k += (k < 2 ? 1 : 2)) {
        const int dim = k < 2 ? channels : 2 * channels;
        const int start = k * count * channels;
        const int offset = (k < 2 ? k : 2 * k - 2) * plane;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, count, dim, 1,
                    weights + offset, dim, signal + start, count, 0, result + start, count);
    }
}

template<int stride>
void correlate(const float* x, const float* w, const float* bias, int length, float* result, Stat* record) {
    const int blocks = (length + stride * valid_width - 1) / (stride * valid_width);
    const int total = blocks * std::min(stride, length);
    const int batches = (total + panel - 1) / panel;
    const int capacity = (total + batches - 1) / batches;
    auto memory = std::make_unique_for_overwrite<float[]>(2 * input_width * channels * capacity);
    float* a = memory.get();
    float* b = a + input_width * channels * capacity;
    std::array<Span, panel> spans;
    for (int base = 0; base < total; base += capacity) {
        const int count = std::min(capacity, total - base);
        const int rows = count * channels;
        {
            Timer timer(record, Window);
            for (int i = 0; i < count; ++i) {
                const int index = base + i;
                const int start = index / blocks + (index % blocks) * valid_width * stride;
                spans[i] = {start, std::clamp((length - start + stride - 1) / stride, 0, valid_width)};
            }
            pack_signal<stride>(x, length, spans.data(), count, a);
        }
        {
            Timer timer(record, Forward);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, input_width, rows, input_width, 1,
                        basis().forward, input_width, a, input_width, 0, b, rows);
        }
        {
            Timer timer(record, Mix);
            multiply(w, b, count, a);
        }
        {
            Timer timer(record, Inverse);
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, rows, valid_width, input_width, 1,
                        a, rows, basis().inverse, valid_width, 0, b, valid_width);
        }
        {
            Timer timer(record, Write);
            restore<stride>(b, bias, length, spans.data(), count, result);
        }
    }
}

struct Fourier {
    SpeechConv direct;
    int minimum;
    std::unique_ptr<float[]> spectrum;
    Stat* record = nullptr;
    bool valid = false;

    Fourier(const OrtApi* api, const OrtKernelInfo* info) : direct(api, info) {
        const Ort::ConstKernelInfo attributes(info);
        const int64_t layer = attributes.GetAttribute<int64_t>("fourier_layer");
        if (layer < 0 || layer >= 12) {
            return;
        }
        auto& counts = stats[layer];
        counts = Stat{};
        Timer timer(&counts, Preparation);
        const char* instrument = std::getenv("S2S_FOURIER_PROFILE");
        if (instrument && instrument[0] == '1') {
            record = &counts;
        }
        minimum = static_cast<int>(attributes.GetAttribute<int64_t>("fourier_minimum"));
        counts.dilation = direct.dilation;
        if (minimum < 0 || (direct.dilation != 1 && direct.dilation != 3 && direct.dilation != 5)) {
            return;
        }
        int constant = 0;
        const auto filters = attributes.GetTensorConstantInput(1, &constant);
        if (!constant || !filters || !filters.IsTensor()) {
            return;
        }
        const auto shape = filters.GetTensorTypeAndShapeInfo();
        if (shape.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.GetShape() != std::vector<int64_t>{channels, channels, taps}) {
            return;
        }
        if (minimum > 0) {
            SingleThreadBlas limit;
            if (!limit.active) {
                return;
            }
            spectrum = std::make_unique_for_overwrite<float[]>(bins * plane);
            pack_weights(filters.GetTensorData<float>(), spectrum.get());
            counts.bytes = sizeof(float) * bins * plane;
        }
        valid = true;
    }

    Ort::Status Compute(const Tensor& x, const Tensor& w, const Tensor& bias, Tensor* output) {
        Timer timer(record, Operator);
        if (!valid || !valid_audio(x) || x.Shape()[1] != channels || bias.NumberOfElement() != channels) {
            return {"Invalid fixed overlap-save kernel", ORT_INVALID_ARGUMENT};
        }
        const int length = static_cast<int>(x.Shape()[2]);
        if (record) {
            ++record->calls;
            record->samples += length;
        }
        if (!minimum || length < minimum) {
            Timer inner(record, Direct);
            return direct.Compute(x, w, bias, output);
        }
        SingleThreadBlas limit;
        if (!limit.active) {
            return {"Could not set single-threaded BLAS", ORT_FAIL};
        }
        if (record) {
            ++record->transformed;
        }
        auto result = output->Allocate(x.Shape());
        switch (direct.dilation) {
            case 1: correlate<1>(x.Data(), spectrum.get(), bias.Data(), length, result, record); break;
            case 3: correlate<3>(x.Data(), spectrum.get(), bias.Data(), length, result, record); break;
            case 5: correlate<5>(x.Data(), spectrum.get(), bias.Data(), length, result, record); break;
        }
        return {};
    }
};

struct SpectralOps {
    Operation convolution{Ort::Custom::CreateLiteCustomOp<Fourier>("SpeechFourier", "CPUExecutionProvider")};
    Ort::CustomOpDomain domain{"adaptive.fourier"};
    SpectralOps() { domain.Add(convolution.get()); }
};
}

extern "C" ORT_EXPORT const void* SynthesisFourierStats() {
    return stats;
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    if (auto* status = RegisterUncroppedOps(options, base)) {
        return status;
    }
    try {
        static SpectralOps ops;
        return Ort::GetApi().AddCustomOpDomain(options, ops.domain);
    } catch (const std::exception& error) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, error.what());
    }
}
