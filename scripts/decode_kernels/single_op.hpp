#pragma once

#include "fixtures.hpp"
#include <dlfcn.h>
#include <filesystem>
#include <initializer_list>
#include <onnxruntime_c_api.h>
#include <string_view>

namespace k1 {
using Dims = std::vector<int64_t>;
constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
constexpr auto u8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;

struct Message {
    std::string bytes;

    void varint(uint64_t value) {
        while (value > 127) {
            bytes.push_back(static_cast<char>((value & 127) | 128));
            value >>= 7;
        }
        bytes.push_back(static_cast<char>(value));
    }

    Message& number(uint32_t field, uint64_t value) {
        varint(field << 3);
        varint(value);
        return *this;
    }

    Message& put(uint32_t field, std::string_view value) {
        varint((field << 3) | 2);
        varint(value.size());
        bytes.append(value);
        return *this;
    }

    Message& embed(uint32_t field, const Message& other) {
        return put(field, other.bytes);
    }

    void type(uint32_t field, const char* name, int element, const Dims& dims) {
        Message shape;
        for (auto dim : dims) shape.embed(1, Message().number(1, dim));
        Message tensor;
        tensor.number(1, element).embed(2, shape);
        embed(field, Message().put(1, name).embed(2, Message().embed(1, tensor)));
    }

    template<typename T>
    void constant(const char* name, int kind, const Dims& dims, const std::vector<T>& values) {
        Message tensor;
        for (auto dim : dims) tensor.number(1, dim);
        auto data = std::string_view(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
        tensor.number(2, kind).put(8, name).put(9, data);
        embed(5, tensor);
    }
};

inline Message fixture(const Weights& w, bool dql) {
    auto s = w.s;
    int64_t m = s.m, k = s.k, n = s.n, channels = w.zero.size();
    Message node, graph, model;
    node.put(1, "a").put(2, "y").put(3, "fixture");
    graph.put(2, "k1");
    graph.type(11, "a", dql || s.dynamic ? fp : u8, {m, k});
    model.number(1, 8).embed(8, Message().put(1, "").number(2, 17));
    if (dql) {
        node.put(2, "ys").put(2, "yz").put(4, "DynamicQuantizeLinear");
        graph.type(12, "y", u8, {m, k});
        graph.type(12, "ys", fp, {});
        graph.type(12, "yz", u8, {});
    } else {
        node.put(1, "b").put(4, s.dynamic ? "DynamicQuantizeMatMul" : "MatMulIntegerToFloat");
        node.put(7, "com.microsoft");
        model.embed(8, Message().put(1, "com.microsoft").number(2, 1));
        if (!s.dynamic) {
            node.put(1, "as");
            graph.type(11, "as", fp, {1});
            graph.type(11, "az", u8, {1});
        }
        node.put(1, "bs");
        if (!s.dynamic) node.put(1, "az");
        node.put(1, "bz");
        graph.constant("b", u8, {k, n}, w.q);
        graph.constant("bs", fp, {channels}, w.scale);
        graph.constant("bz", u8, {channels}, w.zero);
        if (s.bias) {
            node.put(1, "bias");
            graph.constant("bias", fp, {n}, w.bias);
        }
        graph.type(12, "y", fp, {m, n});
    }
    graph.embed(1, node);
    model.embed(7, graph);
    return model;
}

struct Runtime {
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* memory = nullptr;
    std::string version;

    explicit Runtime(const char* path) {
        auto* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        require(lib != nullptr, "open_ort");
        auto* symbol = dlsym(lib, "OrtGetApiBase");
        Dl_info info{};
        require(symbol && dladdr(symbol, &info) && std::filesystem::equivalent(path, info.dli_fname), "ort_identity");
        auto base = reinterpret_cast<decltype(&OrtGetApiBase)>(symbol)();
        version = base->GetVersionString();
        require(version == "1.23.2" && ORT_API_VERSION == 23, "ort_version");
        api = base->GetApi(ORT_API_VERSION);
        require(api != nullptr, "ort_api");
        check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "k1", &env));
        check(api->DisableTelemetryEvents(env));
        check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    }

    void check(OrtStatus* status) const {
        if (status) {
            std::string error = api->GetErrorMessage(status);
            api->ReleaseStatus(status);
            throw std::runtime_error("ort_" + error.substr(0, 350));
        }
    }

    ~Runtime() {
        api->ReleaseMemoryInfo(memory);
        api->ReleaseEnv(env);
    }
};

struct Session {
    const Runtime& rt;
    OrtSession* handle = nullptr;
    std::array<const char*, 3> in_names{"a", "as", "az"};
    std::array<const char*, 3> out_names{"y", "ys", "yz"};
    std::array<std::array<OrtValue*, 3>, 2> feeds{};
    std::array<OrtValue*, 3> outputs{};
    size_t inputs_n, outputs_n;
    Floats value;
    Quantized dql;

    Session(const Runtime& rt, const Message& graph, Shape s, std::array<Input, 2>& inputs,
            bool pack, bool quantizer = false) :
            rt(rt), inputs_n(quantizer || s.dynamic ? 1 : 3), outputs_n(quantizer ? 3 : 1),
            value(quantizer ? 0 : s.m * s.n), dql(quantizer ? s.m * s.k : 0) {
        auto* api = rt.api;
        OrtSessionOptions* opts = nullptr;
        rt.check(api->CreateSessionOptions(&opts));
        rt.check(api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_EXTENDED));
        rt.check(api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL));
        rt.check(api->SetIntraOpNumThreads(opts, 1));
        rt.check(api->SetInterOpNumThreads(opts, 1));
        rt.check(api->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0"));
        rt.check(api->DisableCpuMemArena(opts));
        rt.check(api->AddSessionConfigEntry(opts, "session.use_env_allocators", "1"));
        auto* key = "session.disable_prepacking";
        auto* setting = pack ? "0" : "1";
        rt.check(api->AddSessionConfigEntry(opts, key, setting));
        char observed[8]{};
        size_t capacity = sizeof(observed);
        rt.check(api->GetSessionConfigEntry(opts, key, observed, &capacity));
        require(std::strcmp(observed, setting) == 0, "packing_config");
        rt.check(api->CreateSessionFromArray(rt.env, graph.bytes.data(), graph.bytes.size(), opts, &handle));
        api->ReleaseSessionOptions(opts);
        int64_t m = s.m, k = s.k, n = s.n;
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto& in = inputs[i];
            if (quantizer || s.dynamic) {
                feeds[i][0] = tensor(in.x.data(), in.x.size(), {m, k}, fp);
            } else {
                feeds[i][0] = tensor(in.a.q.data(), in.a.q.size(), {m, k}, u8);
                feeds[i][1] = tensor(&in.a.scale, 1, {1}, fp);
                feeds[i][2] = tensor(&in.a.zero, 1, {1}, u8);
            }
        }
        if (quantizer) {
            outputs[0] = tensor(dql.q.data(), dql.q.size(), {m, k}, u8);
            outputs[1] = tensor(&dql.scale, 1, {}, fp);
            outputs[2] = tensor(&dql.zero, 1, {}, u8);
        } else {
            outputs[0] = tensor(value.data(), value.size(), {m, n}, fp);
        }
    }

    template<typename T>
    OrtValue* tensor(T* data, size_t count, const Dims& dims, ONNXTensorElementDataType kind) {
        OrtValue* result = nullptr;
        int64_t empty = 0;
        rt.check(rt.api->CreateTensorWithDataAsOrtValue(rt.memory, data, count * sizeof(T),
                 dims.empty() ? &empty : dims.data(), dims.size(), kind, &result));
        return result;
    }

    void run(size_t i) {
        rt.check(rt.api->Run(handle, nullptr, in_names.data(), feeds[i].data(), inputs_n,
                             out_names.data(), outputs_n, outputs.data()));
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    ~Session() {
        for (auto& feed : feeds)
            for (auto* v : feed)
                if (v) rt.api->ReleaseValue(v);
        for (auto* v : outputs)
            if (v) rt.api->ReleaseValue(v);
        rt.api->ReleaseSession(handle);
    }
};
}
