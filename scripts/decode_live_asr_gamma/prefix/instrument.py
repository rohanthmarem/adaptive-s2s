from __future__ import annotations

from pathlib import Path
from shutil import copyfile

CODE = Path(__file__).resolve().parent


def one(text, anchor, insertion, *, before=False):
    if text.count(anchor) != 1:
        raise ValueError("Missing or ambiguous pinned native source anchor " + anchor)
    return text.replace(anchor, insertion + "\n" + anchor if before else anchor + "\n" + insertion)


def transcriber(text):
    start = "std::string *Transcriber::transcribe_segment_with_streaming_model("
    end = "std::string *Transcriber::sanitize_text("
    left, body = text.split(start)
    body, right = body.split(end)
    body = one(
        body, "  bool is_new_segment = (segment_id != this->current_streaming_segment_id);",
        """  auto &probe = prefix_probe::begin(is_new_segment, is_final,
                                    is_new_segment ? 0 : this->streaming_state.memory_len);""",
    )
    body = one(
        body, "  if (this->streaming_state.memory_len == 0) {",
        "  prefix_probe::encoded(probe, this->streaming_state);", before=True,
    )
    body = one(
        body, "  this->streaming_model->decoder_reset(&this->streaming_state);",
        """  probe.decoded = 1;
  prefix_probe::Timer decode_timer(probe.decode);
  if (this->streaming_state.cache_seq_len || !this->streaming_state.k_self.empty() ||
      !this->streaming_state.v_self.empty()) probe.stale = 1;""",
    )
    body = one(body, "    std::vector<int> draft;", "    probe.full = 1;")
    body = one(body, "          &this->streaming_state, current_token, logits.data());",
               "      if (err != 0) ++probe.decode_errors;")
    body = one(
        body, "  std::string text = this->streaming_model->tokens_to_text(tokens);",
        "  prefix_probe::record_tokens(probe, tokens);", before=True,
    )
    return '#define ADAPTIVE_PREFIX_EXPORTS\n#include "native.hpp"\n' + left + start + body + end + right


VERIFY = """    if (prefix_probe::local().rows.empty()) return 1;
    auto &probe = prefix_probe::local().rows.back();
    probe.draft = speculative_len;
    const auto identity = prefix_probe::identity(*state, prefix_probe::local().epoch);
    if (state->cache_seq_len != 0) probe.stale = 1;
    int err = 0;
    {
      prefix_probe::Timer verify_timer(probe.verification);
      err = run_decoder(tokens_with_bos, logits);
    }"""


SHAPE = """    probe.accepted = diverge_point;
    if (!probe.mismatch.measure(speculative_tokens, predictions, speculative_len) ||
        probe.mismatch.first != size_t(diverge_point)) probe.bad_shape = 1;
    const prefix_probe::Shape shape{
      size_t(config.depth) * size_t(config.nheads), tokens_with_bos.size(),
      size_t(diverge_point) + 1, size_t(config.head_dim)};
    const bool supported = biaser == nullptr && cross_attention_buffer.empty() && cross_attn_steps == 0;
    const bool usable = prefix_probe::eligible(probe, *state, identity, shape, supported);"""


ROLLBACK = """      prefix_probe::Prefix candidate{};
      const auto mode = prefix_probe::local().armed ? prefix_probe::mode() : prefix_probe::disabled;
      if (usable && mode == prefix_probe::shadow) {
        prefix_probe::Timer copy_timer(probe.shadow_copy);
        candidate = {state->k_self, state->v_self, state->cache_seq_len};
        if (!prefix_probe::crop(candidate, shape)) probe.bad_shape = 1;
      }
      int new_pred = 0;
      std::vector<float> logits2;
      const size_t offset = size_t(diverge_point) * config.vocab_size;
      {
        prefix_probe::Timer rollback_timer(probe.replay);
        if (usable && mode == prefix_probe::compact && prefix_probe::crop(*state, shape)) {
          probe.cropped = shape.keep;
          new_pred = predictions[diverge_point];
        } else {
          if (mode == prefix_probe::compact && usable) probe.bad_shape = 1;
          probe.replayed = shape.keep;
          state->cache_seq_len = 0;
          state->k_self.clear();
          state->v_self.clear();

          std::vector<int64_t> accepted_tokens;
          accepted_tokens.push_back(config.bos_id);
          for (int i = 0; i < diverge_point; ++i) {
            accepted_tokens.push_back(static_cast<int64_t>(speculative_tokens[i]));
          }

          err = run_decoder(accepted_tokens, logits2);
          if (err != 0) return err;
          if (biaser != nullptr) {
            biaser->reset();
            for (int i = 0; i < diverge_point; ++i) {
              biaser->advance(static_cast<int32_t>(speculative_tokens[i]));
            }
          }

          new_pred = biased_argmax(logits2.data() + offset);
        }
      }
      if (usable && mode == prefix_probe::shadow && !probe.bad_shape) {
        prefix_probe::Timer compare_timer(probe.shadow_compare);
        prefix_probe::compare_replay(probe, candidate, *state, logits.data() + offset,
                                    logits2.data() + offset, config.vocab_size,
                                    new_pred == predictions[diverge_point]);
      }
      if (!identity.valid(*state, prefix_probe::local().epoch)) probe.stale = 1;
      continue_ar_decoding(new_pred);"""


def decoder(text):
    start = "int MoonshineStreamingModel::decode_full("
    left, body = text.split(start)
    body = one(body, "      int err = run_decoder(next_input, logits);",
               "      if (err != 0) ++prefix_probe::local().rows.back().decode_errors;")
    anchor = "    int err = run_decoder(tokens_with_bos, logits);"
    if body.count(anchor) != 1:
        raise ValueError("Unexpected verifier")
    body = body.replace(anchor, VERIFY)
    body = one(body, "    if (diverge_point == speculative_len) {", SHAPE, before=True)
    anchor = "      state->cache_seq_len = 0;"
    until = "      continue_ar_decoding(new_pred);"
    before, rest = body.split(anchor)
    removed, after = rest.split(until)
    if removed.count("err = run_decoder(accepted_tokens, logits2);") != 1:
        raise ValueError("Unexpected divergence replay")
    before = before[:before.rindex("    } else {")] + "    } else {\n"
    return '#include "native.hpp"\n' + left + start + before + ROLLBACK + after


def install(folder):
    for name in ("native.hpp", "prefix.hpp"):
        copyfile(CODE / name, folder / name)
    for name, change in (("transcriber.cpp", transcriber), ("moonshine-streaming-model.cpp", decoder)):
        path = folder / name
        path.write_text(change(path.read_text()))
