#include "d51.hpp"

#include <array>
#include <cassert>
#include <numeric>

struct Config {
    int encoder_dim = 2, decoder_dim = 3, total_lookahead = 5, depth = 1;
};

struct State {
    std::vector<float> sample_buffer, conv1_buffer, conv2_buffer, accumulated_features, memory;
    int64_t sample_len = 0, frame_count = 0, adapter_pos_offset = 0;
    int accumulated_feature_count = 0, encoder_frames_emitted = 0, memory_len = 0;
    bool cross_kv_valid = false;
    int decoder_marker = 123;

    void reset(const Config &) { *this = State{}; }
};

struct Model {
    Config config;
    int calls = 0;
    bool fail = false;

    int encode(State *s, bool final, int *produced) {
        ++calls;
        if (fail) return 1;
        assert(s->accumulated_feature_count * 4 == s->frame_count);
        assert(s->adapter_pos_offset == s->encoder_frames_emitted);
        assert(s->memory.size() == size_t(s->memory_len * config.decoder_dim));
        int end = std::max(0, s->accumulated_feature_count - (final ? 0 : config.total_lookahead));
        *produced = std::max(0, end - s->encoder_frames_emitted);
        for (int i = s->encoder_frames_emitted; i < end; ++i) {
            s->memory.push_back(s->accumulated_features.at(2 * i));
            s->memory.push_back(s->accumulated_features.at(2 * i + 1));
            s->memory.push_back(float(s->adapter_pos_offset + i - s->encoder_frames_emitted));
        }
        s->memory_len += *produced;
        s->adapter_pos_offset += *produced;
        s->encoder_frames_emitted += *produced;
        if (*produced) s->cross_kv_valid = false;
        return 0;
    }
};

struct Replay {
    Model model;
    State live;
    d51::Frontend<State> stage;
    d53::Preview<State> &preview = d53::current<State>();
    std::vector<float> samples;
    std::vector<std::vector<float>> outputs;
    size_t processed = 0;
    uint64_t segment = UINT64_MAX;
    bool stopped = false;

    explicit Replay(bool early, int mode = 2) {
        assert(stage.arm(mode));
        stage.start(this, &live, true, model.config);
        preview.begin(this, &live, early);
    }

    static int frontend(State *state, const float *p, size_t n) {
        assert(n == 1280);
        for (size_t i = 0; i < 4; ++i) {
            state->accumulated_features.push_back(p[320 * i]);
            state->accumulated_features.push_back(p[320 * i + 319]);
        }
        state->accumulated_feature_count += 4;
        state->frame_count += 16;
        return 0;
    }

    void add(size_t length = 1280, float shift = 0) {
        size_t old = samples.size();
        auto before = live.memory;
        preview.admit(this, &live, length, 16000);
        samples.resize(old + length);
        std::iota(samples.begin() + old, samples.end(), float(old) + shift);
        stage.add(this, &live, samples.data() + old, length, 16000, frontend);
        if (preview.due())
            preview.prepare(this, model, stage.ahead_state(), live, stage.frontier_samples(), processed, segment);
        assert(live.memory == before && live.decoder_marker == 123);
    }

    void until(size_t k) {
        while (samples.size() < k * 1280) add();
    }

    void stop() {
        preview.stop(this, &live);
        stage.stop(this, &live);
        stopped = true;
    }

    void refresh(uint64_t id = 42) {
        const size_t length = samples.size() / 512 * 512;
        const bool first = segment != id;
        if (first) {
            segment = id;
            live.reset(model.config);
            processed = 0;
        }
        stage.segment(this, &live, 0, 0.0f);
        size_t ready = stage.ready(this, samples.data(), length, first, stopped, processed, live);
        size_t count = (length - processed) / 1280;
        for (size_t i = ready; i < count; ++i) {
            size_t at = processed + i * 1280;
            stage.advanced(at, 1280);
            frontend(&live, samples.data() + at, 1280);
        }
        if (processed < length) {
            preview.encode(this, model, live, processed, length, segment, first, stopped, ready);
            processed += count * 1280;
        }
        stage.commit(processed, live);
        assert(live.memory_len == live.adapter_pos_offset && live.decoder_marker == 123);
        outputs.push_back(live.memory);
        live.cross_kv_valid = true;
    }

    std::vector<uint64_t> close(bool accepted = true) {
        preview.release(this, &live);
        stage.release(this, &live);
        std::array<uint64_t, 1024> words{};
        auto n = preview.read(words.data(), words.size());
        assert(n >= 6 && (n - 6) % 24 == 0 && words[0] == 53 && words[3] == uint64_t(accepted));
        assert(!preview.read(words.data(), words.size()));
        return {words.begin(), words.begin() + n};
    }
};

auto complete(bool early, size_t length, int mode = 2) {
    Replay stream(early, mode);
    size_t previous = 0;
    while (stream.samples.size() < length) {
        stream.add(std::min<size_t>(1280, length - stream.samples.size()));
        if (stream.samples.size() - previous >= 16000) {
            stream.refresh();
            previous = stream.samples.size();
        }
    }
    stream.stop();
    if (previous < length) stream.refresh();
    auto records = stream.close();
    int private_calls = 0, uses = 0, discards = 0, ordinary = 0;
    for (size_t i = 6; i < records.size(); i += 24) {
        const auto site = records[i], tick = records[i + 2] / 1280;
        if (site == 1) {
            ++private_calls;
            assert(tick % 26 == 12 && records[i + 3] == records[i + 5]);
            assert(records[i + 8] == tick * 16 && records[i + 9] == tick * 4);
        } else if (site == 3) {
            ++uses;
            assert(tick % 26 == 13 && records[i + 3] == records[i + 5] + 1024);
            assert(records[i + 5] == (tick - 1) * 1280 && records[i + 6] == 0);
        } else if (site == 2) {
            ++ordinary;
        } else {
            assert(site == 4);
            ++discards;
        }
    }
    assert(private_calls == uses + discards && stream.model.calls == ordinary + private_calls);
    if (!early) assert(private_calls == 0);
    if (early && length == 126560) assert(uses == 4 && discards == 0 && ordinary == 4);
    return stream.outputs;
}

template <class Change>
void fault(Change change) {
    Replay stream(true);
    stream.until(12);
    assert(stream.model.calls == 1 && stream.live.memory.empty());
    try {
        change(stream);
        assert(false);
    } catch (const std::runtime_error &) {
        stream.close(false);
    }
}

int main() {
    for (size_t n : {12 * 1280, 12 * 1280 + 301, 12 * 1280 + 800, 13 * 1280, 13 * 1280 + 128,
                     26 * 1280, 26 * 1280 + 100,
                     38 * 1280, 39 * 1280, 126560, 110560, 139200, 128480}) {
        auto control = complete(false, n, 1);
        assert(control == complete(false, n));
        assert(control == complete(true, n));
    }
    {
        Replay tail(true);
        tail.until(13);
        tail.refresh();
        tail.add(128);
        tail.stop();
        tail.refresh();
        assert(tail.model.calls == 2 && tail.processed == 12 * 1280 && tail.live.memory_len == 48);
        tail.close();
    }
    for (float shift : {0.0f, 700.0f}) {
        Replay stream(true);
        stream.until(12);
        assert(stream.model.calls == 1 && stream.live.memory.empty());
        stream.add(1280, shift);
        stream.refresh();
        assert(stream.model.calls == 1 && stream.live.memory_len == 43);
        assert(stream.live.memory[1] == 319.0f);
        stream.stop();
        stream.close();
    }
    {
        Replay late(true);
        late.until(14);
        late.refresh();
        assert(late.model.calls == 2 && late.live.memory_len == 51);
        late.stop();
        late.close();
    }
    {
        Replay cancelled(true);
        cancelled.until(12);
        auto log = cancelled.close(false);
        assert(log[6] == 1 && log[30] == 4);
        assert(complete(true, 13 * 1280) == complete(false, 13 * 1280));
    }
    fault([](auto &r) { r.preview.admit(&r, &r.live, 1280, 8000); });
    fault([](auto &r) { r.preview.admit(&r, &r.model, 1280, 16000); });
    fault([](auto &r) { r.preview.begin(&r, &r.live, true); });
    fault([](auto &r) { assert(!r.stage.arm(2)); r.add(); });
    fault([](auto &r) { r.stage.segment(&r, &r.live, 1, 0.0f); });
    fault([](auto &r) { r.add(); r.samples[0] += 1; r.refresh(); });
    fault([](auto &r) { r.add(); ++r.stage.ahead_state().frame_count; r.refresh(); });
    auto next = [](auto &r) {
        r.add();
        r.refresh();
        r.until(26);
        r.refresh();
        r.until(39);
        assert(r.model.calls == 3);
    };
    fault([&](auto &r) { next(r); r.refresh(43); });
    fault([&](auto &r) { next(r); r.live.memory[0] += 1; r.refresh(); });
    fault([&](auto &r) { next(r); ++r.live.adapter_pos_offset; r.refresh(); });
    fault([](auto &r) { r.model.fail = true; r.stop(); r.refresh(); });
}
