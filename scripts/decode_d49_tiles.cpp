#define ORT_API_MANUAL_INIT
#define ACCELERATE_NEW_LAPACK
#include "onnxruntime_lite_custom_op.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <ctime>
#include <memory>
#include <mutex>
#include <thread>

namespace {
using Tensor = Ort::Custom::Tensor<float>;
using Operation = std::unique_ptr<Ort::Custom::OrtLiteCustomOp>;
using Record = std::array<uint64_t, 12>;
constexpr int tile = 384;
std::mutex admission;
std::array<Record, 96> records;
size_t used = 0;

uint64_t nanos(clockid_t clock) noexcept {
    timespec stamp{};
    if (clock_gettime(clock, &stamp)) return UINT64_MAX;
    return uint64_t(stamp.tv_sec) * 1'000'000'000 + stamp.tv_nsec;
}

bool valid_audio(const Tensor& x) {
    const auto& shape = x.Shape();
    return shape.size() == 3 && shape[0] == 1 && shape[1] > 0 && shape[1] <= 256 &&
           shape[2] > 0 && shape[2] <= 1'000'000;
}

struct Lane {
    uint64_t pieces = 0;
    uint64_t cells = 0;
    uint64_t cpu_ns = 0;
    uint64_t begin_ns = 0;
    uint64_t span_ns = 0;
    bool ok = false;
};

template<class Process>
Ort::Status distribute(int channels, int frames, int taps, int dilation, int pieces, Process process) {
    std::unique_lock lock(admission, std::try_to_lock);
    if (!lock || used == records.size()) return {"Overlapping or excessive D49 ops", ORT_FAIL};
    const auto begin = nanos(CLOCK_MONOTONIC_RAW);
    std::atomic<int> next{2};
    Lane caller, helper;
    auto execute = [&](Lane& lane, int role) noexcept {
        const auto start = nanos(CLOCK_MONOTONIC_RAW);
        const auto cpu = nanos(CLOCK_THREAD_CPUTIME_ID);
        const auto previous = BLASGetThreading();
        if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) != 0) return;
        for (int piece = role; piece < pieces; piece = next.fetch_add(1, std::memory_order_relaxed)) {
            lane.cells += process(role, piece);
            ++lane.pieces;
        }
        const bool restored = BLASSetThreading(previous) == 0;
        const auto cpu_end = nanos(CLOCK_THREAD_CPUTIME_ID);
        const auto end = nanos(CLOCK_MONOTONIC_RAW);
        lane.ok = restored && end != UINT64_MAX && end > start && cpu_end != UINT64_MAX && cpu_end >= cpu;
        lane.cpu_ns = cpu_end - cpu;
        lane.begin_ns = start;
        lane.span_ns = end - start;
    };
    if (pieces > 1) {
        try {
            std::thread thread([&] { execute(helper, 1); });
            execute(caller, 0);
            thread.join();
        } catch (const std::exception& error) {
            return {error.what(), ORT_FAIL};
        }
    } else {
        execute(caller, 0);
    }
    const auto end = nanos(CLOCK_MONOTONIC_RAW);
    if (!caller.ok || (pieces > 1 && !helper.ok) || end == UINT64_MAX || end <= begin ||
        caller.pieces + helper.pieces != uint64_t(pieces) || caller.cells + helper.cells != uint64_t(channels) * frames) {
        return {"Incomplete D49 work", ORT_FAIL};
    }
    const auto both = std::max(caller.begin_ns, helper.begin_ns);
    const auto either = std::min(caller.begin_ns + caller.span_ns, helper.begin_ns + helper.span_ns);
    records[used++] = {uint64_t(channels), uint64_t(frames), uint64_t(taps), uint64_t(dilation),
                       caller.pieces + helper.pieces, helper.pieces, helper.cells,
                       helper.cpu_ns, helper.span_ns, end - begin, caller.span_ns, either > both ? either - both : 0};
    return {};
}

struct TiledConv {
    int64_t dilation;

    TiledConv(const OrtApi*, const OrtKernelInfo* info)
        : dilation(Ort::ConstKernelInfo(info).GetAttributes<int64_t>("dilations").at(0)) {}

    Ort::Status Compute(const Tensor& x, const Tensor& weights, const Tensor& bias, Tensor* result) {
        const auto& shape = x.Shape();
        const auto& kernel = weights.Shape();
        if (!valid_audio(x) || kernel.size() != 3 || kernel[0] != shape[1] || kernel[1] != shape[1] ||
            kernel[2] < 1 || kernel[2] > 11 || kernel[2] % 2 != 1 || bias.NumberOfElement() != shape[1] ||
            dilation < 1 || dilation > 5) {
            return {"Invalid speech convolution dimensions", ORT_INVALID_ARGUMENT};
        }
        const int channels = static_cast<int>(shape[1]);
        const int frames = static_cast<int>(shape[2]);
        const int taps = static_cast<int>(kernel[2]);
        const int tap_spacing = static_cast<int>(dilation);
        const int features = taps * channels;
        const int pieces = (frames + tile - 1) / tile;
        const size_t capacity = features * std::min(frames, tile);
        auto scratch = std::make_unique_for_overwrite<float[]>(capacity * std::min(2, pieces));
        const auto source = x.Data();
        const auto offsets = bias.Data();
        const auto matrix = weights.Data();
        auto output = result->Allocate(shape);
        return distribute(channels, frames, taps, tap_spacing, pieces, [&](int role, int piece) noexcept {
            auto window = scratch.get() + role * capacity;
            const int start = piece * tile;
            const int count = std::min(frames - start, tile);
            for (int i = 0; i < channels; ++i) {
                for (int tap = 0; tap < taps; ++tap) {
                    const int src = start + (tap - taps / 2) * tap_spacing;
                    const int first = std::clamp(-src, 0, count);
                    const int last = std::clamp(frames - src, first, count);
                    auto dest = window + (i * taps + tap) * count;
                    std::fill_n(dest, first, 0.0f);
                    if (last > first) {
                        std::copy_n(source + i * frames + (src + first), last - first, dest + first);
                    }
                    std::fill(dest + last, dest + count, 0.0f);
                }
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, channels, count, features, 1.0f,
                        matrix, features, window, count, 0.0f, output + start, frames);
            for (int i = 0; i < channels; ++i) {
                auto row = output + i * frames + start;
                const float offset = offsets[i];
                for (int j = 0; j < count; ++j) row[j] += offset;
            }
            return count * channels;
        });
    }
};

Ort::Status rows(const Tensor& x, const Tensor& alpha, const Tensor& inverse, Tensor* result) {
    const auto& shape = x.Shape();
    if (!valid_audio(x) || alpha.NumberOfElement() != shape[1] || inverse.NumberOfElement() != shape[1]) {
        return {"Invalid Snake activation dimensions", ORT_INVALID_ARGUMENT};
    }
    const int channels = static_cast<int>(shape[1]);
    const int frames = static_cast<int>(shape[2]);
    auto output = result->Allocate(shape);
    const auto source = x.Data();
    const auto scales = alpha.Data();
    const auto reciprocals = inverse.Data();
    return distribute(channels, frames, 0, 0, channels, [&](int, int i) noexcept {
        auto src = source + i * frames;
        auto row = output + i * frames;
        const float scale = scales[i];
        const float reciprocal = reciprocals[i];
        for (int j = 0; j < frames; ++j) row[j] = src[j] * scale;
        vvsinf(row, row, &frames);
        for (int j = 0; j < frames; ++j) row[j] = src[j] + row[j] * row[j] * reciprocal;
        return frames;
    });
}

struct TileOps {
    Operation convolution{Ort::Custom::CreateLiteCustomOp<TiledConv>("SpeechConv", "CPUExecutionProvider")};
    Operation activation{Ort::Custom::CreateLiteCustomOp("SpeechSnake", "CPUExecutionProvider", rows)};
    Ort::CustomOpDomain domain{"adaptive.speech"};

    TileOps() {
        domain.Add(convolution.get());
        domain.Add(activation.get());
    }
};
}

extern "C" ORT_EXPORT int D49Drain(uint64_t* output, size_t capacity) {
    std::unique_lock lock(admission, std::try_to_lock);
    if (!lock || !output || capacity != records.size() * Record{}.size()) return -1;
    for (size_t i = 0; i < used; ++i) output = std::copy(records[i].begin(), records[i].end(), output);
    const int count = static_cast<int>(used);
    used = 0;
    return count;
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    static const OrtApi* api = [base] {
        auto current = base->GetApi(ORT_API_VERSION);
        if (current) Ort::InitApi(current);
        return current;
    }();
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "Rebuild D49 for this ONNX Runtime");
    try {
        static TileOps ops;
        return api->AddCustomOpDomain(options, ops.domain);
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}
