#pragma once

#include <cstdint>
#include <cwchar>
#include <cwctype>
#include <string>
#include <vector>

namespace inkling {

constexpr int first_special = 199998;
constexpr int model = 200001;
constexpr int text = 200004;
constexpr int stop = 200006;
constexpr int thinking = 200008;
constexpr int end = 200010;

inline bool valid_speech(const std::string & value) {
    if (value.find("<|") != std::string::npos || value.find("|>") != std::string::npos) {
        return false;
    }
    std::mbstate_t state{};
    bool nonempty = false;
    for (size_t i = 0; i < value.size();) {
        wchar_t letter;
        auto n = std::mbrtowc(&letter, value.data() + i, value.size() - i, &state);
        if (!n || n > value.size() - i) {
            return false;
        }
        if (std::iswcntrl(letter) && letter != '\t' && letter != '\n' && letter != '\r') {
            return false;
        }
        nonempty |= !std::iswspace(letter);
        i += n;
    }
    return nonempty;
}

class Gate {
    enum class State { header, kind, private_block, speech, terminator, done, invalid, capped };
    State state;
    const int limit;
    int generated = 0;
    int discarded = 0;
    int blocks = 0;
    std::vector<int32_t> speech;

public:
    Gate(bool direct, int cap) : state(direct ? State::speech : State::header), limit(cap) {
        if (cap <= 0) {
            state = State::capped;
        }
    }

    void accept(int32_t id) {
        if (!pending()) {
            state = State::invalid;
            return;
        }
        ++generated;
        if (id >= 0 && id < first_special) {
            if (state == State::private_block) {
                ++discarded;
            } else if (state == State::speech) {
                speech.push_back(id);
            } else {
                state = State::invalid;
            }
        } else if (state == State::header && id == model) {
            state = State::kind;
        } else if (state == State::kind && id == thinking) {
            ++blocks;
            state = State::private_block;
        } else if (state == State::kind && id == text) {
            state = State::speech;
        } else if (state == State::private_block && id == end) {
            state = State::header;
        } else if (state == State::speech && id == end && !speech.empty()) {
            state = State::terminator;
        } else if (state == State::terminator && id == stop) {
            state = State::done;
        } else {
            state = State::invalid;
        }
        if (pending() && generated == limit) {
            state = State::capped;
        }
    }

    bool pending() const {
        return state != State::invalid && state != State::capped && state != State::done;
    }

    const char * status() const {
        if (state == State::done) {
            return "ok";
        }
        return state == State::capped ? "capped" : "malformed";
    }

    int total() const { return generated; }
    int private_count() const { return discarded; }
    int private_blocks() const { return blocks; }
    int speech_count() const { return static_cast<int>(speech.size()); }

    template<class Decode>
    std::string release(Decode decode) const {
        if (state != State::done) {
            return {};
        }
        auto reply = decode(speech.data(), speech_count());
        return valid_speech(reply) ? reply : std::string{};
    }
};

}
