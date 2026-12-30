from __future__ import annotations

HOOK = """#include "transcriber.h"
#include "d51.hpp"

namespace d51 {
thread_local Frontend<MoonshineStreamingState> frontier;
}

extern "C" __attribute__((visibility("default"))) int d51_arm(int mode) {
  return d51::frontier.arm(mode);
}

extern "C" __attribute__((visibility("default"))) size_t d51_read(uint64_t *buffer, size_t capacity) {
  return d51::frontier.report(buffer, capacity);
}"""

START = """  if (!this->streaming_model) throw std::runtime_error("D51 streaming model required");
  d51::frontier.start(this, stream, this->streams.size() == 1 &&
      this->options.vad_threshold == 0.0f && this->options.vad_hop_size == 512 &&
      this->options.vad_max_segment_duration == 15.0f &&
      this->options.vad_look_behind_sample_count >= 512 &&
      this->options.decode_incomplete_lines && this->options.use_speculative_decoding &&
      !this->options.identify_speakers && !this->options.word_timestamps,
      this->streaming_model->config);
  stream->start();"""

APPEND = """  stream->add_to_new_audio_buffer(audio_data, audio_length, sample_rate);
  d51::frontier.add(this, stream, audio_data, audio_length, sample_rate,
      [this](MoonshineStreamingState *state, const float *chunk, size_t n) {
        std::lock_guard<std::mutex> lock(this->streaming_model_mutex);
        return this->streaming_model->process_audio_chunk(state, chunk, n, nullptr);
      });"""

HOOKS = (
    ('#include "transcriber.h"', HOOK),
    ("  delete stream;", "  d51::frontier.release(this, stream);\n  delete stream;"),
    ("  stream->start();", START),
    ("    stream->stop();", "    d51::frontier.stop(this, stream);\n    stream->stop();"),
    ("  stream->add_to_new_audio_buffer(audio_data, audio_length, sample_rate);", APPEND),
    ("    line.id =", "    d51::frontier.segment(this, stream, segment_index, segment.start_time);\n    line.id ="),
    ("  size_t new_samples_start = this->streaming_samples_processed;",
     """  size_t new_samples_start = this->streaming_samples_processed;
  const size_t d51_ready = d51::frontier.ready(this, audio_data, audio_length,
      is_new_segment, is_final, new_samples_start, this->streaming_state);"""),
    ("    for (size_t chunk_index = 0; chunk_index < chunk_count; chunk_index++) {",
     "    for (size_t chunk_index = d51_ready; chunk_index < chunk_count; chunk_index++) {"),
    ("      size_t offset = chunk_index * chunk_size;",
     "      size_t offset = chunk_index * chunk_size;\n      d51::frontier.advanced(new_samples_start + offset, chunk_size);"),
    ("  if (this->streaming_state.memory_len == 0) {",
     """  d51::frontier.commit(this->streaming_samples_processed, this->streaming_state);
  if (this->streaming_state.memory_len == 0) {"""),
)


def instrument(text):
    head, marker, body = text.partition("void Transcriber::free_stream(int32_t stream_id) {")
    if not marker or marker in body:
        raise ValueError("D51 stream boundary")
    for index, (before, after) in enumerate(HOOKS):
        source = head if index == 0 else body
        pattern = "\n" + before + "\n" if index else before + "\n"
        replacement = "\n" + after + "\n" if index else after + "\n"
        if source.count(pattern) != 1:
            raise ValueError(f"D51 source boundary {index}")
        if index:
            body = body.replace(pattern, replacement)
        else:
            head = head.replace(pattern, replacement)
    return head + marker + body
