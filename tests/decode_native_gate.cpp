#include "decode_native_gate.hpp"

#include <cassert>
#include <clocale>
#include <initializer_list>
#include <string>

using namespace inkling;

static void check(bool direct, int budget, std::initializer_list<int> input, const char * status, int hidden = 0) {
    Gate decoder(direct, budget);
    int calls = 0;
    auto detokenize = [&](const int32_t * ids, int n) {
        ++calls;
        assert(n == 2 && ids[0] == 3 && ids[1] == 4);
        return std::string("yes");
    };
    for (int token : input) {
        if (decoder.pending()) {
            assert(decoder.release(detokenize).empty());
        }
        decoder.accept(token);
    }
    assert(std::string(decoder.status()) == status);
    const bool complete = std::string(status) == "ok";
    assert(decoder.release(detokenize) == (complete ? "yes" : ""));
    assert(calls == (complete ? 1 : 0));
    if (complete) {
        assert(decoder.total() == static_cast<int>(input.size()));
        assert(decoder.private_count() == hidden);
        assert(decoder.speech_count() == 2);
    }
}

int main() {
    assert(std::setlocale(LC_CTYPE, "en_US.UTF-8") || std::setlocale(LC_CTYPE, "C.UTF-8"));
    assert(valid_speech("No, it’s 23 minutes.\n"));
    assert(!valid_speech("<|content_text|>no"));
    assert(!valid_speech(std::string("yes\0", 4)));
    assert(!valid_speech("  \r\n"));
    assert(!valid_speech("\xc1\x88"));
    assert(!valid_speech("\xe2"));
    assert(!valid_speech("\x1b"));
    check(true, 3, {3, 4, end}, "ok");
    check(false, 5, {model, text, 3, 4, end}, "ok");
    check(false, 10, {model, thinking, 11, 12, end, model, text, 3, 4, end}, "ok", 2);
    check(false, 14, {model, thinking, 11, end, model, thinking, 9, 10, end, model, text, 3, 4, end}, "ok", 3);
    check(false, 0, {}, "capped");
    check(false, 3, {model, thinking, 17}, "capped");
    check(false, 8, {model, thinking, 17, end, model, text, 3, 4}, "capped");
    check(false, 4, {model, thinking, 17, end}, "capped");
    check(false, 9, {model, thinking, 17, end, model, text, 3, 4, end}, "ok", 1);
    check(true, 2, {3, 4}, "capped");
    check(false, 16, {model, thinking, 17, end, stop}, "malformed");
    check(false, 16, {model, thinking, 17, text, 3, 4, end, stop}, "malformed");
    check(false, 16, {model, thinking, end, text, 3, 4, end, stop}, "malformed");
    check(false, 16, {model, text, 3, 4, thinking, 17, end, stop}, "malformed");
    check(false, 16, {model, text, 3, 4, end, model, thinking}, "malformed");
    check(false, 16, {model, text, end, stop}, "malformed");
    check(false, 16, {model, text, 3, 4, stop}, "malformed");
    check(false, 16, {model, thinking, 17}, "malformed");
    check(true, 16, {thinking, 17, end, model, text, 3, 4, end, stop}, "malformed");
    check(false, 16, {model, text, 3, 4, end, stop, 17}, "malformed");
    check(false, 16, {17}, "malformed");
    for (int unexpected : {-1, 199998, 199999, 200000, 200002, 200003, 200005, 200009, 200052, 200058}) {
        check(true, 16, {3, unexpected, 4, end, stop}, "malformed");
        check(false, 16, {model, thinking, unexpected, end, model, text, 3, 4, end, stop}, "malformed");
    }
    for (int token = first_special; token <= 200057; ++token) {
        if (token != end) {
            check(true, 8, {3, 4, token}, "malformed");
            check(false, 8, {model, thinking, 12, token}, "malformed");
        }
    }
    for (int stop_after = 0; stop_after < 10; ++stop_after) {
        Gate decoder(false, 10);
        int seen = 0;
        for (int token : {model, thinking, 11, 12, end, model, text, 3, 4, end}) {
            if (seen++ == stop_after) {
                break;
            }
            decoder.accept(token);
        }
        assert(decoder.release([](const int32_t *, int) {
            assert(false);
            return std::string{};
        }).empty());
    }
}
