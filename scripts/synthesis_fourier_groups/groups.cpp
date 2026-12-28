#include "fourier.inc"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string_view>

namespace {
struct GroupStat {
    uint64_t calls{};
    uint64_t elapsed_ns{};
    uint64_t peak{};
    uint64_t transformed{};
    uint64_t pooled{};
};

std::array<GroupStat, 12> group_stats;
std::mutex event_lock;
std::condition_variable event_ready;
uint64_t epoch = 0;

struct Probe {
    bool watch;

    explicit Probe(bool enabled) : watch(enabled) {
        if (watch) {
            std::lock_guard lock(event_lock);
            ++epoch;
            event_ready.notify_one();
        }
    }

    ~Probe() {
        if (watch) {
            std::lock_guard lock(event_lock);
            ++epoch;
        }
    }
};

struct Input {
    const Tensor& x;
    const Tensor& weights;
    const Tensor& bias;
    Tensor* output;
};

struct Dispatch {
    Fourier& kernel;
    const Input* inputs;
    bool trace;
    std::array<Ort::Status, 4> status{};
    std::array<bool, 4> completed{};
    std::array<unsigned, 4> simultaneous{};
    std::atomic<unsigned> active{0};

    static void run(void* state, size_t i) noexcept {
        auto& work = *static_cast<Dispatch*>(state);
        if (work.trace) {
            work.simultaneous[i] = 1 + work.active.fetch_add(1);
        }
        try {
            const auto& item = work.inputs[i];
            work.status[i] = i == 0
                ? work.kernel.Compute(item.x, item.weights, item.bias, item.output)
                : work.kernel.direct.Compute(item.x, item.weights, item.bias, item.output);
            work.completed[i] = true;
        } catch (...) {
            work.completed[i] = false;
        }
        if (work.trace) {
            --work.active;
        }
    }
};

bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::string_view(value) == "1";
}

struct Siblings {
    Fourier kernel;
    int64_t index;
    bool pooled = enabled("S2S_GROUP_POOLED");
    bool trace = enabled("S2S_GROUP_TRACE");
    bool observe = enabled("S2S_GROUP_OBSERVE");

    Siblings(const OrtApi* api, const OrtKernelInfo* info)
        : kernel(api, info), index(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("group_index")) {}

    Ort::Status compute(OrtKernelContext* ctx, std::initializer_list<Input> inputs) {
        const bool lower = inputs.size() == 4;
        const auto& spectral = inputs.begin()->x;
        if (!kernel.valid || kernel.minimum != 1921 || kernel.record || index < 0 || index >= 12 ||
            (index < 6) != lower || !valid_audio(spectral) || spectral.Shape()[1] != 128 ||
            spectral.Shape()[2] % 60 != 1) {
            return {"Invalid Fourier group", ORT_INVALID_ARGUMENT};
        }
        const int64_t width = spectral.Shape()[2];
        constexpr int64_t taps_by_lane[] = {11, 3, 7, 11};
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& lane = inputs.begin()[i];
            const bool narrow = lower && i > 0;
            const int64_t count = narrow ? 256 : 128;
            if (!valid_audio(lane.x) || lane.x.Shape()[1] != count ||
                lane.x.Shape()[2] != (narrow ? (width - 1) / 6 : width) ||
                lane.weights.Shape() != std::vector<int64_t>{count, count, taps_by_lane[i]} ||
                lane.bias.NumberOfElement() != count) {
                return {"Inconsistent sibling inputs", ORT_INVALID_ARGUMENT};
            }
        }
        for (const auto& lane : inputs) {
            lane.output->Allocate(lane.x.Shape());
        }
        Dispatch work{kernel, inputs.begin(), trace};
        Probe probe(observe);
        const auto begin = trace ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        if (pooled) {
            Ort::KernelContext(ctx).ParallelFor(Dispatch::run, inputs.size(), 0, &work);
        } else {
            for (size_t i = 0; i < inputs.size(); ++i) {
                Dispatch::run(&work, i);
            }
        }
        if (trace) {
            const auto end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto& stat = group_stats[index];
            stat.calls++;
            stat.elapsed_ns += end - begin;
            const auto peak = *std::max_element(work.simultaneous.begin(), work.simultaneous.end());
            stat.peak = std::max<uint64_t>(stat.peak, peak);
            stat.transformed += width >= kernel.minimum;
            stat.pooled += pooled;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (!work.completed[i]) {
                return {"Sibling convolution failed to finish", ORT_FAIL};
            }
            if (!work.status[i].IsOK()) {
                return std::move(work.status[i]);
            }
        }
        return {};
    }
};

struct Lower : Siblings {
    using Siblings::Siblings;

    Ort::Status Compute(OrtKernelContext* ctx, const Tensor& x0, const Tensor& w0, const Tensor& b0,
                        const Tensor& x1, const Tensor& w1, const Tensor& b1,
                        const Tensor& x2, const Tensor& w2, const Tensor& b2,
                        const Tensor& x3, const Tensor& w3, const Tensor& b3,
                        Tensor* y0, Tensor* y1, Tensor* y2, Tensor* y3) {
        return compute(ctx, {{x0, w0, b0, y0}, {x1, w1, b1, y1}, {x2, w2, b2, y2}, {x3, w3, b3, y3}});
    }
};

struct Upper : Siblings {
    using Siblings::Siblings;

    Ort::Status Compute(OrtKernelContext* ctx, const Tensor& x0, const Tensor& w0, const Tensor& b0,
                        const Tensor& x1, const Tensor& w1, const Tensor& b1,
                        const Tensor& x2, const Tensor& w2, const Tensor& b2,
                        Tensor* y0, Tensor* y1, Tensor* y2) {
        return compute(ctx, {{x0, w0, b0, y0}, {x1, w1, b1, y1}, {x2, w2, b2, y2}});
    }
};

struct GroupOps {
    Operation lower{Ort::Custom::CreateLiteCustomOp<Lower>("Lower", "CPUExecutionProvider")};
    Operation upper{Ort::Custom::CreateLiteCustomOp<Upper>("Upper", "CPUExecutionProvider")};
    Ort::CustomOpDomain domain{"adaptive.siblings"};

    GroupOps() {
        domain.Add(lower.get());
        domain.Add(upper.get());
    }
};
}

extern "C" ORT_EXPORT const void* SynthesisGroupStats() {
    return group_stats.data();
}

extern "C" ORT_EXPORT uint64_t SynthesisGroupEpoch(int wait) {
    std::unique_lock lock(event_lock);
    if (wait && !event_ready.wait_for(lock, std::chrono::seconds(3), [] { return epoch % 2 == 1; })) {
        return 0;
    }
    return epoch;
}

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    if (auto* status = RegisterFourierOps(options, base)) {
        return status;
    }
    try {
        static GroupOps ops;
        return Ort::GetApi().AddCustomOpDomain(options, ops.domain);
    } catch (const std::exception& error) {
        return Ort::GetApi().CreateStatus(ORT_FAIL, error.what());
    }
}
