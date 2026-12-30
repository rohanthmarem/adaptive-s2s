from scripts.decode_d51 import require
from scripts.decode_d51.instrument import APPEND, START


HEADER = (
    ("#pragma once", '#pragma once\n#include "preview.hpp"'),
    ("      phase = Phase::rejected;",
     "      d53::current<State>().invalidate();\n      phase = Phase::rejected;"),
    ("    if (phase != Phase::empty || (mode != 1 && mode != 2)) return false;",
     """    if (phase != Phase::empty || (mode != 1 && mode != 2)) {
      d53::current<State>().invalidate();
      return false;
    }"""),
    (" public:", """ public:
  State &ahead_state() { return ahead; }
  size_t frontier_samples() const { return computed; }"""),
)

SITE = (
    ('#include "d51.hpp"', """#include "d51.hpp"

static auto &d53_preview() {
  return d53::current<MoonshineStreamingState>();
}

extern "C" __attribute__((visibility("default"))) size_t d53_read(uint64_t *buffer, size_t capacity) {
  return d53_preview().read(buffer, capacity);
}"""),
    (START, '  d53_preview().begin(this, stream, d53::enabled());\n' + START),
    (APPEND, '  d53_preview().admit(this, stream, audio_length, sample_rate);\n' + APPEND + """
  if (d53_preview().due()) {
    std::lock_guard<std::mutex> lock(this->streaming_model_mutex);
    d53_preview().prepare(this, *this->streaming_model, d51::frontier.ahead_state(),
                          this->streaming_state, d51::frontier.frontier_samples(),
                          this->streaming_samples_processed, this->current_streaming_segment_id);
  }"""),
    ("    d51::frontier.stop(this, stream);",
     "    d53_preview().stop(this, stream);\n    d51::frontier.stop(this, stream);"),
    ("  d51::frontier.release(this, stream);",
     "  d53_preview().release(this, stream);\n  d51::frontier.release(this, stream);"),
    ("""    int new_frames = 0;
    int err = this->streaming_model->encode(&this->streaming_state, is_final,
                                            &new_frames);
    if (err != 0) {
      LOGF("Failed to encode: %d", err);
      throw std::runtime_error("Failed to encode: " + std::to_string(err));
    }""",
     """    d53_preview().encode(this, *this->streaming_model, this->streaming_state,
                         new_samples_start, audio_length, segment_id,
                         is_new_segment, is_final, d51_ready);"""),
)


def substitute(text, replacements):
    for index, (old, new) in enumerate(replacements):
        require(text.count(old) == 1, f"D53 source boundary {index}")
        text = text.replace(old, new)
    return text


def attach(text):
    return substitute(text, SITE)


def extend(text):
    return substitute(text, HEADER)
