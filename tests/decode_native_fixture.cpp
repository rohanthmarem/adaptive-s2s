#include "llama.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct llama_model {};
struct llama_vocab {};
struct llama_context {};
struct llama_adapter_lora {};
struct llama_batch_ext {
    int count = 0;
    int selected = -1;
    llama_token token = -1;
};

static llama_vocab vocab;
static llama_model model;
static llama_context ctx;
static llama_adapter_lora adapter;
static llama_batch_ext batch;
static ggml_log_callback logger;
static void * logger_state;
static int query = -1;
static int draw = 0;
static int processed = 0;
static int releases = 0;
static std::array<float, 200058> logits;
static std::vector<std::vector<int>> planned{
    {14, 15, 200010, 200006},
    {200001, 200004, 14, 15, 200010, 200006},
    {200001, 200008, 77, 45, 200010, 200001, 200004, 14, 15, 200010, 200006},
    {200001, 200008},
    {200001, 200008, 22, 200010, 200001, 200004, 14, 15, 200010, 200003},
    {200001, 200008, 22, 200010, 200001, 200008, 19, 43, 200010, 200001, 200004, 14, 15, 200010, 200006},
    {200001, 200004, 14, 15, 200010, 200006}
};

static void check(bool ok) {
    if (!ok) {
        std::_Exit(98);
    }
}

void llama_backend_init() {
    check(!std::getenv("LLAMA_BATCH_DEBUG") && !std::getenv("LLAMA_MOE_CACHE_TRACE"));
    check(!std::getenv("GGML_METAL_CAPTURE_COMPUTE") && !std::getenv("LLAMA_TRACE"));
    planned[3].resize(192, 44);
}
void llama_backend_free() { check(releases == 5 && query == 6); }
void ggml_log_set(ggml_log_callback, void *) {}
ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type() { return nullptr; }
llama_model_params llama_model_default_params() { return {}; }
llama_context_params llama_context_default_params() { return {}; }
void llama_model_free(llama_model *) {}
int32_t llama_model_n_layer(const llama_model *) { return 48; }
const llama_vocab * llama_model_get_vocab(const llama_model *) { return &vocab; }
int32_t llama_vocab_n_tokens(const llama_vocab *) { return 200058; }
void llama_free(llama_context *) {}
uint32_t llama_n_ctx_seq(const llama_context *) { return 1024; }
llama_batch_ext * llama_batch_ext_init(llama_context *) { return &batch; }
void llama_batch_ext_clear(llama_batch_ext * b) { *b = {}; }
void llama_batch_ext_free(llama_batch_ext *) {}
llama_memory_t llama_get_memory(const llama_context *) { return nullptr; }
void llama_synchronize(llama_context *) {}

void llama_log_set(ggml_log_callback cb, void * data) {
    logger = cb;
    logger_state = data;
}

llama_model * llama_model_load_from_file(const char *, llama_model_params p) {
    check(p.n_gpu_layers == 999 && p.load_mode == LLAMA_LOAD_MODE_MMAP && !p.use_extra_bufts);
    logger(GGML_LOG_LEVEL_INFO, "offloaded 49/49 layers to GPU", logger_state);
    return &model;
}

llama_adapter_lora * llama_adapter_lora_init(llama_model *, const char *) {
    logger(GGML_LOG_LEVEL_INFO, "loaded 288 tensors from lora file", logger_state);
    return &adapter;
}

llama_context * llama_init_from_model(llama_model *, llama_context_params p) {
    check(p.n_ctx == 1024 && p.n_batch == 256 && p.n_ubatch == 256 && p.moe_cache_size == (349ULL << 20));
    check(p.n_outputs_max == 1 && p.n_outputs_max_per_seq == 1 && p.n_rs_seq == 0 && p.n_seq_max == 1);
    logger(GGML_LOG_LEVEL_INFO, "reading the uploaded experts with direct I/O", logger_state);
    logger(GGML_LOG_LEVEL_INFO, "346.82 MiB for 1984.50 MiB of host experts, 0%", logger_state);
    return &ctx;
}

int32_t llama_set_adapters_lora(llama_context *, llama_adapter_lora ** adapters, size_t n, float * scales) {
    check(n == 1 && *adapters == &adapter && *scales == 1);
    return 0;
}

int32_t llama_batch_ext_add_token(llama_batch_ext * b, llama_seq_id seq, llama_token token) {
    check(seq == 0);
    b->token = token;
    return b->count++;
}

bool llama_batch_ext_set_output_logits(llama_batch_ext * b, int32_t i, bool output) {
    if (output) {
        b->selected = i;
    }
    return true;
}

bool llama_batch_ext_set_pos(llama_batch_ext *, int32_t i, const llama_pos * pos) {
    return *pos == processed + i;
}

void llama_memory_clear(llama_memory_t, bool clear) {
    check(clear);
    ++query;
    draw = 0;
    processed = 0;
}

int32_t llama_process(llama_context *, llama_process_type type, llama_batch_ext * b) {
    check(type == LLAMA_PROCESS_TYPE_DECODE && b->selected == b->count - 1);
    if (processed == 0) {
        check(b->count == 2);
    } else if (processed == 2) {
        check(b->count == (query == 0 ? 5 : 3));
    } else {
        check(b->count == 1 && b->token == planned.at(query).at(draw - 1));
    }
    logits.fill(-10);
    processed += b->count;
    return 0;
}

float * llama_get_logits_ith(llama_context *, int32_t index) {
    check(index == -1 && logger_state == nullptr);
    std::fputs("unexpected stdout", stdout);
    std::fputs("unexpected stderr", stderr);
    logits.at(planned.at(query).at(draw++)) = 1;
    if (query == 0) {
        logits[200008] = 2;
    }
    return logits.data();
}

int32_t llama_detokenize(const llama_vocab *, const llama_token * tokens, int32_t n,
                         char * out, int32_t limit, bool remove, bool unparse) {
    check(n == 2 && tokens[0] == 14 && tokens[1] == 15 && limit >= 7 && !remove && !unparse);
    check(query != 3 && query != 4);
    ++releases;
    const char * value = query == 6 ? "\xc1" : "Yes.";
    std::strcpy(out, value);
    return std::strlen(value);
}
