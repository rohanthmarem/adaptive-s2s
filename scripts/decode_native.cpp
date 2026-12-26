#include "decode_native_gate.hpp"
#include "ggml-cpu.h"
#include "llama.h"

#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;

namespace {

constexpr int budget = 192;
constexpr int context_size = 1024;
constexpr int batch_size = 256;
constexpr int vocab_size = 200058;

void require(bool valid, int code) {
    if (!valid) {
        std::_Exit(code);
    }
}

void quiet(ggml_log_level, const char *, void *) {}

struct Placement {
    std::atomic_bool direct_io{false};
    std::atomic_bool moe{false};
    std::atomic_bool adapter{false};
    std::atomic_bool gpu{false};

    static void observe(ggml_log_level, const char * message, void * data) {
        auto & state = *static_cast<Placement *>(data);
        if (std::strstr(message, "reading the uploaded experts with direct I/O")) {
            state.direct_io = true;
        }
        if (std::strstr(message, "346.82 MiB for 1984.50 MiB of host experts, 0%")) {
            state.moe = true;
        }
        if (std::strstr(message, "loaded 288 tensors from lora file")) {
            state.adapter = true;
        }
        if (std::strstr(message, "offloaded 49/49 layers to GPU")) {
            state.gpu = true;
        }
    }
};

struct Request {
    int index = 0;
    int direct = 0;
    int prefix = 0;
    std::vector<llama_token> prompt;

    void read(std::istream & input) {
        int count = 0;
        input >> index >> direct >> prefix >> count;
        require(input && index >= 0 && (direct == 0 || direct == 1) && prefix > 1 &&
                count >= prefix + 3 && count <= batch_size && count + budget <= context_size, 11);
        prompt.resize(count);
        for (auto & token : prompt) {
            input >> token;
            require(input && token >= 0 && token < vocab_size, 12);
        }
        require(prompt[prefix - 2] == 200000 && prompt[prefix - 1] == inkling::text, 13);
        require(prompt[count - 1 - direct * 2] == inkling::end, 14);
        if (direct) {
            require(prompt[count - 2] == inkling::model && prompt.back() == inkling::text, 15);
        }
    }
};

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string escape(const std::string & value) {
    std::string result;
    for (char c : value) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\r': result += "\\r"; break;
            case '\n': result += "\\n"; break;
            case '\t': result += "\\t"; break;
            default: result += c;
        }
    }
    return result;
}

class Decoder {
    Placement placement;
    llama_model_tensor_buft_override overrides[2] = {
        {R"(blk\.(0|1|2|3|4|21|22|23)\.ffn_.*_exps\.weight)", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}
    };
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab * vocab;

    void evaluate(const llama_token * tokens, int n, llama_pos position) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            auto idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            auto pos = position + i;
            require(idx == i && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                    llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == n), 31);
        }
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, 32);
    }

    llama_token greedy(bool direct) {
        auto logits = llama_get_logits_ith(ctx.get(), -1);
        require(logits != nullptr, 33);
        auto best = -std::numeric_limits<float>::infinity();
        llama_token choice = -1;
        for (llama_token id = 0; id < vocab_size; ++id) {
            require(!std::isnan(logits[id]), 34);
            if (logits[id] > best && !(direct && id == inkling::thinking)) {
                best = logits[id];
                choice = id;
            }
        }
        require(choice >= 0 && std::isfinite(best), 35);
        return choice;
    }

    std::string spoken_text(const llama_token * ids, int n) const {
        std::string value(32768, '\0');
        auto size = llama_detokenize(vocab, ids, n, value.data(), value.size(), false, false);
        if (size <= 0) {
            return {};
        }
        value.resize(size);
        return value;
    }

public:
    Decoder(const char * path, const char * adapter) {
        llama_log_set(Placement::observe, &placement);
        auto params = llama_model_default_params();
        params.n_gpu_layers = 999;
        params.load_mode = LLAMA_LOAD_MODE_MMAP;
        params.use_extra_bufts = false;
        params.tensor_buft_overrides = overrides;
        model.reset(llama_model_load_from_file(path, params));
        require(model && llama_model_n_layer(model.get()) == 48, 21);
        vocab = llama_model_get_vocab(model.get());
        require(vocab && llama_vocab_n_tokens(vocab) == vocab_size, 22);
        auto lora = llama_adapter_lora_init(model.get(), adapter);
        require(lora != nullptr, 23);
        auto options = llama_context_default_params();
        options.n_ctx = context_size;
        options.n_batch = options.n_ubatch = batch_size;
        options.n_threads = options.n_threads_batch = 4;
        options.n_seq_max = 1;
        options.n_rs_seq = 0;
        options.n_outputs_max = options.n_outputs_max_per_seq = 1;
        options.kv_unified = false;
        options.moe_cache_size = 349ULL << 20;
        options.moe_cache_cpu_share = 0;
        ctx.reset(llama_init_from_model(model.get(), options));
        require(ctx && llama_n_ctx_seq(ctx.get()) == context_size, 24);
        float scale = 1.0f;
        require(llama_set_adapters_lora(ctx.get(), &lora, 1, &scale) == 0, 25);
        llama_log_set(quiet, nullptr);
        ggml_log_set(quiet, nullptr);
        require(placement.gpu, 26);
        require(placement.direct_io, 27);
        require(placement.moe, 28);
        require(placement.adapter, 29);
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(batch != nullptr, 30);
    }

    void run(const Request & request, std::ostream & output) {
        auto start = Clock::now();
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        const auto n = static_cast<int>(request.prompt.size());
        evaluate(request.prompt.data(), request.prefix, 0);
        llama_synchronize(ctx.get());
        const double prime = seconds(start);
        evaluate(request.prompt.data() + request.prefix, n - request.prefix, request.prefix);
        llama_synchronize(ctx.get());
        const double prefill = seconds(start) - prime;
        inkling::Gate gate(request.direct, budget);
        while (gate.pending()) {
            auto token = greedy(request.direct);
            gate.accept(token);
            if (gate.pending()) {
                evaluate(&token, 1, n + gate.total() - 1);
            }
        }
        auto reply = gate.release([this](const llama_token * ids, int count) { return spoken_text(ids, count); });
        const double elapsed = seconds(start);
        const char * status = reply.empty() && std::strcmp(gate.status(), "ok") == 0 ? "invalid_text" : gate.status();
        output << "{\"index\":" << request.index << ",\"status\":\"" << status
               << "\",\"generated\":" << gate.total() << ",\"private_count\":" << gate.private_count()
               << ",\"private_blocks\":" << gate.private_blocks() << ",\"speech_count\":" << gate.speech_count()
               << ",\"prime_s\":" << prime << ",\"prefill_s\":" << prefill << ",\"total_s\":" << elapsed
               << ",\"text\":\"" << escape(reply) << "\"}" << std::endl;
        require(output.good(), 41);
    }
};

}

int main(int argc, char ** argv) {
    const rlimit disabled{0, 0};
    require(argc == 5 && setrlimit(RLIMIT_CORE, &disabled) == 0, 1);
    require(std::freopen("/dev/null", "w", stderr) && std::freopen("/dev/null", "w", stdout), 2);
    require(std::setlocale(LC_CTYPE, "en_US.UTF-8") != nullptr, 3);
    for (const auto * variable : {
        "LLAMA_BATCH_DEBUG", "LLAMA_TRACE", "LLAMA_MOE_CACHE_TRACE", "LLAMA_MOE_RANDOM_ROUTING",
        "LLAMA_GRAPH_INPUT_DEBUG", "LLAMA_GRAPH_RESULT_DEBUG", "LLAMA_KV_CACHE_DEBUG",
        "GGML_METAL_CAPTURE_COMPUTE", "GGML_METAL_GRAPH_DEBUG", "GGML_SCHED_DEBUG"
    }) {
        require(unsetenv(variable) == 0, 4);
    }
    require(setenv("GGML_NO_BACKTRACE", "1", 1) == 0 && setenv("LLAMA_MOE_CACHE_DIRECT_IO", "1", 1) == 0 &&
            setenv("LLAMA_MOE_CACHE_WARMUP", "0", 1) == 0, 4);
    llama_log_set(quiet, nullptr);
    ggml_log_set(quiet, nullptr);
    std::ifstream input(argv[3]);
    std::ofstream output(argv[4], std::ios::app);
    require(input && output, 5);
    output.precision(9);
    llama_backend_init();
    {
        Decoder decoder(argv[1], argv[2]);
        while ((input >> std::ws).peek() != std::char_traits<char>::eof()) {
            Request request;
            request.read(input);
            decoder.run(request, output);
        }
        require(input.eof(), 6);
    }
    llama_backend_free();
}
