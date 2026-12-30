#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace d53 {
constexpr size_t tick = 1280;
constexpr size_t hop = 512;
using Clock = std::chrono::steady_clock;
using Event = std::array<uint64_t, 24>;

inline bool enabled() {
    const char *mode = std::getenv("D53_EARLY");
    if (!mode || (std::strcmp(mode, "1") && std::strcmp(mode, "0")))
        throw std::runtime_error("D53 mode");
    return mode[0] == '1';
}

template <class State> class Preview {
    const void *owner = nullptr;
    const void *stream = nullptr;
    bool active = false, halted = false, failed = false, released = false, accepted = false;
    uint64_t generation = 0, segment = UINT64_MAX, sequence = 0, epoch = 0;
    size_t received = 0;
    std::vector<Event> events;
    std::vector<float> memory;
    Event key{};

    void check(bool valid) {
        if (!valid) {
            invalidate();
            throw std::runtime_error("D53 state mismatch");
        }
    }

    bool matches(const void *instance, const void *source) const {
        return !failed && !released && owner && owner == instance && stream == source;
    }

    void discard() {
        if (key[0]) {
            key[0] = 4;
            events.push_back(key);
            key = {};
            memory.clear();
        }
    }

    template <class Model>
    Event before(const Model &model, const State &state, size_t processed, size_t vad, bool first, bool final) {
        const auto &cfg = model.config;
        check(cfg.depth > 0 && cfg.total_lookahead >= 0 && cfg.encoder_dim > 0 && cfg.decoder_dim > 0 &&
              state.frame_count >= 0 && state.accumulated_feature_count >= 0 &&
              state.encoder_frames_emitted >= 0 && state.memory_len == state.encoder_frames_emitted &&
              state.adapter_pos_offset == state.memory_len &&
              state.memory.size() == size_t(state.memory_len) * cfg.decoder_dim &&
              state.accumulated_features.size() == size_t(state.accumulated_feature_count) * cfg.encoder_dim);
        return {0, sequence + 1, received, vad, processed, vad / tick * tick, uint64_t(final), uint64_t(first),
                uint64_t(state.frame_count), uint64_t(state.accumulated_feature_count),
                uint64_t(state.encoder_frames_emitted), uint64_t(state.adapter_pos_offset), uint64_t(state.memory_len),
                uint64_t(cfg.depth), uint64_t(cfg.total_lookahead),
                uint64_t(std::max(0, state.encoder_frames_emitted - 16 * cfg.depth)),
                0, 0, 0, 0, 0, 0, generation, epoch + uint64_t(first)};
    }

    template <class Model>
    void encode_once(Model &model, State &state, Event &row, uint64_t site) {
        int count = -1;
        check(model.encode(&state, row[6] != 0, &count) == 0);
        const int stable = row[6] ? state.accumulated_feature_count :
            std::max(0, state.accumulated_feature_count - model.config.total_lookahead);
        check(count >= 0 && row[10] + uint64_t(count) == uint64_t(stable) &&
              state.encoder_frames_emitted == stable && state.adapter_pos_offset == stable &&
              state.memory_len == stable && state.memory.size() == size_t(stable) * model.config.decoder_dim &&
              (!count || !state.cross_kv_valid));
        row[0] = site;
        row[16] = uint64_t(count);
        row[17] = uint64_t(state.encoder_frames_emitted);
        row[18] = uint64_t(state.adapter_pos_offset);
        row[19] = uint64_t(state.memory_len);
        row[20] = !state.cross_kv_valid;
    }

    void save(Event &row, Clock::time_point start) {
        row[21] = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        events.push_back(row);
    }

 public:
    void invalidate() {
        failed = true;
        key = {};
        memory.clear();
    }

    void begin(const void *instance, const void *source, bool early) {
        check(!owner && !released && !failed && instance && source);
        ++generation;
        owner = instance;
        stream = source;
        active = early;
        events.reserve(32);
    }

    void admit(const void *instance, const void *source, size_t n, int rate) {
        check(matches(instance, source) && !halted && rate == 16000 && n && n <= tick &&
              received % tick == 0 && received + n <= 160000);
        if (key[0] && (n != tick || key[2] != received)) discard();
        received += n;
    }

    bool due() const {
        return active && received % (26 * tick) == 12 * tick;
    }

    template <class Model>
    void prepare(const void *instance, Model &model, State &ahead, const State &live,
                 size_t computed, size_t processed, uint64_t id) {
        check(matches(instance, stream) && due() && !halted && !key[0] && id == segment);
        if (computed != received || processed + 12 * tick != computed) return;
        const auto start = Clock::now();
        if (sequence == 0) {
            check(!processed && !ahead.encoder_frames_emitted && !ahead.adapter_pos_offset &&
                  !ahead.memory_len && ahead.memory.empty());
        } else {
            ahead.encoder_frames_emitted = live.encoder_frames_emitted;
            ahead.adapter_pos_offset = live.adapter_pos_offset;
            ahead.memory_len = live.memory_len;
            ahead.memory = live.memory;
        }
        ahead.cross_kv_valid = false;
        Event prepared = before(model, ahead, processed, received, !sequence, false);
        if (prepared[9] <= prepared[10] + prepared[14]) return;
        encode_once(model, ahead, prepared, 1);
        memory.swap(ahead.memory);
        save(prepared, start);
        key = prepared;
    }

    template <class Model>
    void encode(const void *instance, Model &model, State &state, size_t processed, size_t vad,
                uint64_t id, bool first, bool final, size_t ready) {
        const auto start = Clock::now();
        check(matches(instance, stream) && halted == final && first == !sequence &&
              (first ? id != UINT64_MAX : id == segment) && processed % tick == 0 &&
              processed < vad && vad == received / hop * hop);
        Event row = before(model, state, processed, vad, first, final);
        if (key[0] && (final || key[2] + tick != received)) discard();
        if (key[0]) {
            check(key[1] == row[1] && key[2] == row[5] && vad == row[5] + 1024 &&
                  ready == (row[5] - processed) / tick && key[22] == generation && key[23] == row[23] &&
                  std::equal(key.begin() + 4, key.begin() + 16, row.begin() + 4) && key[16] > 0 &&
                  memory.size() == key[19] * model.config.decoder_dim && memory.size() >= state.memory.size() &&
                  (state.memory.empty() || !std::memcmp(memory.data(), state.memory.data(),
                                                        state.memory.size() * sizeof(float))));
            row[0] = 3;
            std::copy(key.begin() + 16, key.begin() + 21, row.begin() + 16);
            key = {};
            state.memory.swap(memory);
            memory.clear();
            state.encoder_frames_emitted = int(row[17]);
            state.adapter_pos_offset = int64_t(row[18]);
            state.memory_len = int(row[19]);
            state.cross_kv_valid = false;
        } else {
            encode_once(model, state, row, 2);
        }
        save(row, start);
        segment = id;
        epoch = row[23];
        ++sequence;
    }

    void stop(const void *instance, const void *source) {
        check(matches(instance, source) && !halted);
        discard();
        halted = true;
    }

    void release(const void *instance, const void *source) {
        discard();
        accepted = matches(instance, source) && halted && sequence;
        released = true;
        stream = owner = nullptr;
        std::vector<float>().swap(memory);
    }

    size_t read(uint64_t *out, size_t room) {
        const size_t n = 6 + 24 * events.size();
        if (!released || !out || room < n) return 0;
        std::array<uint64_t, 6> header{53, uint64_t(active), generation, uint64_t(accepted), received, epoch};
        auto cursor = std::copy(header.begin(), header.end(), out);
        for (const auto &row : events) cursor = std::copy(row.begin(), row.end(), cursor);
        const auto last = generation;
        *this = Preview{};
        generation = last;
        return n;
    }
};

template <class State> Preview<State> &current() {
    static thread_local Preview<State> controller;
    return controller;
}
}
