#include "decode_opening_verified.hpp"

#include <iostream>

namespace opening {

constexpr Pieces proposed{10, {11, 12, 13, 14}};
constexpr int prompt_size = 17;

struct Simulated {
    Tokens truth;
    Tokens history{};
    int start = -1;
    int pending = 0;
    int fault = 0;
    int guesses = 0;
    int read = 0;
    bool batched = false;

    void decode(const Id * values, int count, int pos, bool all) {
        const int offset = pos - prompt_size;
        check(offset == static_cast<int>(history.size()) && offset >= 0, 61);
        check(all == (count > 1) && count <= slots + 1 &&
              read == (batched && !pending ? offset - start : 1), 62);
        check(!pending || (!all && offset == pending), 63);
        check(values[0] == truth.at(offset), 64);
        pending = 0;
        read = 0;
        batched = all;
        if (batched) {
            check(++guesses == 1 && (offset == 0 || offset == 1), 65);
        }
        start = offset;
        history.insert(history.end(), values, values + count);
    }

    Id greedy(int index) {
        check((!batched && index == -1) || (batched && index == read), 66);
        const int count = start + ++read;
        check(!pending && count <= static_cast<int>(history.size()), 67);
        check(count >= 0 && count < static_cast<int>(truth.size()) &&
              std::equal(history.begin(), history.begin() + count, truth.begin(), truth.begin() + count), 68);
        return truth.at(count);
    }

    int position() const {
        const int drift = (fault == 1 && !pending) || (fault == 3 && pending) ? 1 : 0;
        return prompt_size + static_cast<int>(history.size()) - 1 + drift;
    }

    bool remove(int pos) {
        if (fault == 2) {
            return false;
        }
        check(batched && !pending && pos - prompt_size == start + read, 69);
        pending = pos - prompt_size;
        check(pending > 0 && pending < static_cast<int>(history.size()), 70);
        history.resize(pending);
        read = 1;
        return true;
    }
};

static int runs = 0;

static void run(const Tokens & truth, Mode mode, int drafted, int accepted, int fault = 0) {
    ++runs;
    Simulated sim{truth};
    sim.fault = fault;
    inkling::Gate gate(true, limit);
    try {
        const auto row = generate(sim, prompt_size, mode, proposed, Clock::now(), gate);
        check(!fault && row.drafted == drafted && row.accepted == accepted && row.removed == drafted - accepted, 71);
        check(row.times.size() == truth.size() && std::is_sorted(row.times.begin(), row.times.end()), 72);
        check(sim.guesses == (drafted > 0) && sim.history == Tokens(truth.begin(), truth.end() - 1), 73);
        check(gate.private_blocks() == 0 && gate.private_count() == 0, 74);
        const auto speech = gate.release([&truth](const Id * ids, int n) {
            check(std::equal(ids, ids + n, truth.begin(), truth.end() - 1), 75);
            return "public";
        });
        check(speech == "public", 76);
        for (int j = 0; j < accepted; ++j) {
            const int i = (mode == comma ? 2 : 1) + j;
            check(row.times.at(i) == row.times.at(i + 1), 77);
        }
    } catch (const Error & e) {
        check(fault && e.code == std::array<int, 5>{0, 52, 54, 55, 53}.at(fault), e.code);
        check(gate.total() == 1 && gate.release([](const Id *, int) { throw Error{78}; return ""; }).empty(), 79);
    }
}

static void cases() {
    const Tokens complete{10, 11, 12, 13, 14};
    for (int n = 0; n <= slots; ++n) {
        for (int tail = 0; tail < 22; ++tail) {
            Tokens truth(complete.begin(), complete.begin() + 1 + n);
            if (tail) {
                truth.insert(truth.end(), tail, 10);
                truth.insert(truth.end(), complete.begin(), complete.end());
            }
            truth.push_back(inkling::end);
            run(truth, plain, 0, 0);
            run(truth, armed, 0, 0);
            run(truth, early, 4, n);
            run(truth, comma, n ? 3 : 0, n ? n - 1 : 0);
            if (n == slots) {
                for (int i = 0; i < slots; ++i) {
                    run(truth, static_cast<Mode>(reject0 + i), 4, i);
                }
            }
        }
    }
    for (int fault = 1; fault < 4; ++fault) {
        run({10, 11, 12, 88, 23, inkling::end}, early, 4, 2, fault);
    }
    for (Id invalid : {inkling::thinking, inkling::model, inkling::text, inkling::stop, inkling::first_special, -1}) {
        run({10, 11, 12, invalid}, early, 4, 2, 4);
        Simulated sim{{invalid}};
        inkling::Gate gate(true, limit);
        generate(sim, prompt_size, early, proposed, Clock::now(), gate);
        check(gate.release([](const Id *, int) { throw Error{80}; return ""; }).empty(), 81);
    }
    run({20, 10, 11, 12, 13, 14, inkling::end}, early, 0, 0);
    run({20, 10, 11, 12, 13, 14, inkling::end}, comma, 0, 0);
    Simulated capped{Tokens(limit, 10)};
    inkling::Gate gate(true, limit);
    generate(capped, prompt_size, early, proposed, Clock::now(), gate);
    check(gate.total() == limit && gate.release([](const Id *, int) { throw Error{82}; return ""; }).empty(), 83);
}

}

int main() {
    try {
        opening::cases();
        std::cout << "Passed " << opening::runs << " decoder paths, special-token suppression and cap" << std::endl;
        return 0;
    } catch (const opening::Error & e) {
        std::cerr << "Case " << opening::runs << " code " << e.code << std::endl;
        return e.code;
    }
}
