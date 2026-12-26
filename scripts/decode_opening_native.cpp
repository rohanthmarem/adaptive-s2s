#include "decode_opening_verified.hpp"
#include "llama.h"

#include <CommonCrypto/CommonDigest.h>
#include <atomic>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sys/resource.h>

namespace opening {

constexpr int ctx_size = 1024;
constexpr int batch_size = 256;
constexpr int vocab_size = 200058;

static std::string sha(const std::string & data) {
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    check(data.size() < (1U << 30) && CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), bytes), 11);
    std::string result;
    for (unsigned char byte : bytes) {
        result.push_back("0123456789abcdef"[byte >> 4]);
        result.push_back("0123456789abcdef"[byte & 15]);
    }
    return result;
}

static std::string unhex(const std::string & data) {
    check(data.size() % 2 == 0 && data.size() < 32768, 12);
    auto digit = [](char ch) {
        if (ch >= '0' && ch <= '9') {
            return ch - '0';
        }
        check(ch >= 'a' && ch <= 'f', 13);
        return ch - 'a' + 10;
    };
    std::string out;
    for (size_t i = 0; i < data.size(); i += 2) {
        out.push_back(static_cast<char>(16 * digit(data[i]) + digit(data[i + 1])));
    }
    return out;
}

struct Job {
    int index;
    Mode mode;
    int prefix;
    int tail;
    std::string head;
    std::string suffix;
    std::string text_digest;
    std::string pieces_digest;
    int drafted;
    int accepted;

    static Job read(std::istream & input, int next) {
        int index, kind, prefix, tail, drafted, accepted;
        std::string a, b, text, pieces;
        input >> index >> kind >> prefix >> tail >> a >> b >> text >> pieces >> drafted >> accepted;
        check(input && index == next && kind >= plain && kind <= reject3, 14);
        check(prefix > 1 && prefix <= batch_size && tail >= 4 && tail <= batch_size, 15);
        check(text.size() == 64 && pieces.size() == 64 && drafted >= 0 && drafted <= slots &&
              accepted >= 0 && accepted <= drafted, 16);
        return {index, static_cast<Mode>(kind), prefix, tail, unhex(a), unhex(b), text, pieces, drafted, accepted};
    }
};

static void quiet(ggml_log_level, const char *, void *) {}

struct Placement {
    std::atomic_bool layers{false};
    std::atomic_bool lora{false};

    static void watch(ggml_log_level, const char * message, void * raw) {
        auto & seen = *static_cast<Placement *>(raw);
        if (std::strstr(message, "offloaded 49/49 layers to GPU")) {
            seen.layers = true;
        }
        if (std::strstr(message, "loaded 288 tensors from lora file")) {
            seen.lora = true;
        }
    }
};

class Target {
    Placement seen;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab * vocab;
    llama_adapter_lora * adapter;
    Pieces pieces{};

    Tokens tokenize(const std::string & value, bool special) const {
        Tokens ids(ctx_size);
        const int count = llama_tokenize(vocab, value.data(), static_cast<int>(value.size()), ids.data(), ctx_size,
                                         false, special);
        check(count > 0 && count <= ctx_size, 20);
        ids.resize(count);
        return ids;
    }

    std::string decode_piece(Id token) const {
        std::array<char, 4096> buf;
        const int n = llama_token_to_piece(vocab, token, buf.data(), buf.size(), 0, false);
        check(n > 0 && static_cast<size_t>(n) <= buf.size(), 21);
        return {buf.data(), static_cast<size_t>(n)};
    }

    Id single(const std::string & value) const {
        auto ids = tokenize(value, false);
        check(ids.size() == 1 && ids.front() < inkling::first_special && decode_piece(ids.front()) == value, 22);
        return ids.front();
    }

    void reset(bool accelerated) {
        const uint32_t snapshots = accelerated ? slots : 0;
        if (!ctx || llama_n_rs_seq(ctx.get()) != snapshots) {
            batch.reset();
            ctx.reset();
            auto options = llama_context_default_params();
            options.n_ctx = ctx_size;
            options.n_batch = options.n_ubatch = batch_size;
            options.n_threads = options.n_threads_batch = 4;
            options.n_seq_max = 1;
            options.kv_unified = false;
            options.n_rs_seq = snapshots;
            options.n_outputs_max = options.n_outputs_max_per_seq = snapshots + 1;
            options.moe_cache_size = 0;
            options.moe_cache_cpu_share = 0;
            ctx.reset(llama_init_from_model(model.get(), options));
            check(ctx && llama_n_ctx_seq(ctx.get()) == ctx_size && llama_n_seq_max(ctx.get()) == 1, 23);
            check(llama_n_rs_seq(ctx.get()) == snapshots && llama_n_ubatch(ctx.get()) == batch_size, 24);
            check(llama_get_causal_attn(ctx.get()), 25);
            float scale = 1.0f;
            check(llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale) == 0, 26);
            batch.reset(llama_batch_ext_init(ctx.get()));
            check(batch != nullptr, 28);
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        check(position() == -1, 29);
    }

public:
    Target(const char * weights, const char * file) {
        llama_log_set(Placement::watch, &seen);
        auto params = llama_model_default_params();
        params.n_gpu_layers = 999;
        params.load_mode = LLAMA_LOAD_MODE_MMAP;
        params.use_extra_bufts = false;
        model.reset(llama_model_load_from_file(weights, params));
        check(model && seen.layers && llama_model_n_layer(model.get()) == 48, 31);
        vocab = llama_model_get_vocab(model.get());
        check(vocab && llama_vocab_n_tokens(vocab) == vocab_size, 32);
        adapter = llama_adapter_lora_init(model.get(), file);
        check(adapter && seen.lora, 33);
        pieces = {single("Oh"), {single(","), single(" that"), single("'"), single("s")}};
        llama_log_set(quiet, nullptr);
        ggml_log_set(quiet, nullptr);
    }

    int position() const {
        return llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0);
    }

    bool remove(int start) {
        return llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, start, -1);
    }

    void decode(const Id * ids, int n, int start, bool each) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            const int ix = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            llama_pos pos = start + i;
            check(ix == i && llama_batch_ext_set_pos(batch.get(), ix, &pos) &&
                  llama_batch_ext_set_output_logits(batch.get(), ix, each || i + 1 == n), 34);
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, 35);
    }

    Id greedy(int index) {
        const float * logits = llama_get_logits_ith(ctx.get(), index);
        check(logits != nullptr, 36);
        float best = -std::numeric_limits<float>::infinity();
        Id selected = -1;
        for (Id i = 0; i < vocab_size; ++i) {
            check(!std::isnan(logits[i]), 37);
            if (i != inkling::thinking && logits[i] > best) {
                selected = i;
                best = logits[i];
            }
        }
        check(selected >= 0 && std::isfinite(best), 38);
        return selected;
    }

    void run(const Job & job, std::ostream & output) {
        const auto prompt = tokenize(job.head + job.suffix, true);
        const auto lead = tokenize(job.head, true);
        const int total = job.prefix + job.tail;
        check(static_cast<int>(prompt.size()) == total && static_cast<int>(lead.size()) == job.prefix, 41);
        check(std::equal(lead.begin(), lead.end(), prompt.begin()) && total + limit <= ctx_size, 42);
        check(lead[job.prefix - 2] == 200000 && lead.back() == inkling::text &&
              prompt[total - 3] == inkling::end && prompt[total - 2] == inkling::model &&
              prompt.back() == inkling::text, 43);
        const auto setup_at = Clock::now();
        reset(job.mode != plain);
        const double setup = seconds(setup_at);
        const auto prime_at = Clock::now();
        decode(lead.data(), job.prefix, 0, false);
        llama_synchronize(ctx.get());
        check(position() == job.prefix - 1, 44);
        const double prime = seconds(prime_at);
        const auto started = Clock::now();
        decode(prompt.data() + job.prefix, job.tail, job.prefix, false);
        inkling::Gate gate(true, limit);
        const auto stats = generate(*this, total, job.mode, pieces, started, gate);
        const double wall = seconds(started);
        check(gate.private_blocks() == 0 && gate.private_count() == 0, 45);
        std::string boundaries;
        const auto text = gate.release([this, &boundaries](const Id * ids, int count) {
            std::string result;
            for (int i = 0; i < count; ++i) {
                const auto word = decode_piece(ids[i]);
                result += word;
                boundaries += word;
                boundaries += '\0';
            }
            return result;
        });
        const bool valid = !text.empty();
        const bool text_equal = valid && sha(text) == job.text_digest;
        const bool pieces_equal = valid && sha(boundaries) == job.pieces_digest;
        const bool verified = text_equal && pieces_equal && stats.drafted == job.drafted &&
                              stats.accepted == job.accepted;
        output << "{\"index\":" << job.index << ",\"mode\":" << job.mode << ",\"setup_s\":" << setup
               << ",\"prime_s\":" << prime << ",\"total_s\":" << wall << ",\"drafted\":" << stats.drafted
               << ",\"accepted\":" << stats.accepted << ",\"removed\":" << stats.removed
               << ",\"steps\":" << stats.batches << ",\"verification_s\":" << stats.verification
               << ",\"rollback_s\":" << stats.rollback << ",\"generated\":" << gate.total()
               << ",\"valid\":" << (valid ? "true" : "false")
               << ",\"text_equal\":" << (text_equal ? "true" : "false")
               << ",\"pieces_equal\":" << (pieces_equal ? "true" : "false") << ",\"times\":[";
        if (verified) {
            for (size_t i = 0; i < stats.times.size(); ++i) {
                output << (i ? "," : "") << stats.times[i];
            }
        }
        output << "]}" << std::endl;
        check(valid && output.good(), 46);
        check(verified, 47);
        check(position() == total + gate.total() - 2, 48);
    }
};

}

int main(int argc, char ** argv) {
    using namespace opening;
    const rlimit no_core{0, 0};
    if (argc != 5 || setrlimit(RLIMIT_CORE, &no_core) || !std::freopen("/dev/null", "w", stdout) ||
        !std::freopen("/dev/null", "w", stderr) || !std::setlocale(LC_CTYPE, "en_US.UTF-8")) {
        return 1;
    }
    try {
        for (const auto * key : {"LLAMA_BATCH_DEBUG", "LLAMA_TRACE", "LLAMA_MOE_CACHE_TRACE",
                                "LLAMA_GRAPH_INPUT_DEBUG", "LLAMA_GRAPH_RESULT_DEBUG", "LLAMA_KV_CACHE_DEBUG",
                                "GGML_METAL_CAPTURE_COMPUTE", "GGML_METAL_GRAPH_DEBUG"}) {
            check(unsetenv(key) == 0, 3);
        }
        check(setenv("GGML_NO_BACKTRACE", "1", 1) == 0, 4);
        llama_log_set(quiet, nullptr);
        ggml_log_set(quiet, nullptr);
        std::ifstream input(argv[3]);
        std::ofstream output(argv[4], std::ios::app);
        check(input && output, 5);
        output.precision(12);
        llama_backend_init();
        {
            Target target(argv[1], argv[2]);
            int next = 0;
            while ((input >> std::ws).peek() != std::char_traits<char>::eof()) {
                target.run(Job::read(input, next++), output);
            }
            check(input.eof() && next > 0, 6);
        }
        llama_backend_free();
        return 0;
    } catch (const Error & e) {
        llama_log_set(quiet, nullptr);
        ggml_log_set(quiet, nullptr);
        return e.code;
    } catch (...) {
        return 99;
    }
}
