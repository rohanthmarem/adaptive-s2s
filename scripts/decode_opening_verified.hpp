#pragma once

#include "decode_native_gate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <vector>

namespace opening {

using Clock = std::chrono::steady_clock;
using Id = int32_t;
using Tokens = std::vector<Id>;
constexpr int limit = 56;
constexpr int slots = 4;

struct Error {
    int code;
};

inline void check(bool ok, int code) {
    if (!ok) {
        throw Error{code};
    }
}

enum Mode { plain, armed, comma, early, reject0, reject1, reject2, reject3 };

struct Pieces {
    Id oh;
    std::array<Id, slots> rest;

    Tokens guess(Mode mode, int total, Id first, Id last) const {
        if (first != oh || mode < comma) {
            return {};
        }
        if (mode == comma) {
            if (total != 2 || last != rest[0]) {
                return {};
            }
            return Tokens(rest.begin() + 1, rest.end());
        }
        if (total != 1) {
            return {};
        }
        Tokens result(rest.begin(), rest.end());
        if (mode >= reject0) {
            result.at(mode - reject0) = oh;
        }
        return result;
    }
};

inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Stats {
    int drafted = 0;
    int accepted = 0;
    int removed = 0;
    int batches = 0;
    double verification = 0;
    double rollback = 0;
    std::vector<double> times;
};

template<class Backend>
Tokens advance(Backend & target, int pos, Id last, const Tokens & draft, Stats & stats) {
    check(!draft.empty() && draft.size() <= slots && !stats.drafted, 51);
    stats.drafted = static_cast<int>(draft.size());
    const auto start = Clock::now();
    Tokens input{last};
    input.insert(input.end(), draft.begin(), draft.end());
    target.decode(input.data(), static_cast<int>(input.size()), pos, true);
    check(target.position() == pos + stats.drafted, 52);
    Tokens verified;
    for (int i = 0; i <= stats.drafted; ++i) {
        const auto token = target.greedy(i);
        check((token >= 0 && token < inkling::first_special) || token == inkling::end, 53);
        verified.push_back(token);
        if (i == stats.drafted || token != draft[i]) {
            break;
        }
        ++stats.accepted;
    }
    stats.removed = stats.drafted - stats.accepted;
    stats.verification = seconds(start);
    if (stats.removed) {
        const auto trim_start = Clock::now();
        check(target.remove(pos + 1 + stats.accepted), 54);
        check(target.position() == pos + stats.accepted, 55);
        stats.rollback = seconds(trim_start);
    }
    return verified;
}

template<class Backend>
Stats generate(Backend & target, int length, Mode mode, const Pieces & lexicon, Clock::time_point started,
               inkling::Gate & gate) {
    Stats stats;
    stats.times.reserve(limit);
    const Id first = target.greedy(-1);
    gate.accept(first);
    stats.times.push_back(seconds(started));
    Id last = first;
    while (gate.pending()) {
        const auto draft = lexicon.guess(mode, gate.total(), first, last);
        const int pos = length + gate.total() - 1;
        ++stats.batches;
        if (draft.empty()) {
            target.decode(&last, 1, pos, false);
            last = target.greedy(-1);
            gate.accept(last);
            stats.times.push_back(seconds(started));
            continue;
        }
        check(gate.total() + static_cast<int>(draft.size()) + 1 <= limit, 56);
        const auto verified = advance(target, pos, last, draft, stats);
        const double at = seconds(started);
        for (const auto token : verified) {
            gate.accept(token);
            stats.times.push_back(at);
            last = token;
        }
    }
    check(stats.batches + stats.accepted + 1 == gate.total(), 57);
    return stats;
}

}
