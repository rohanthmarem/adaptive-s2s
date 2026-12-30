from copy import copy
from time import perf_counter

import numpy as np

from inkling_duplex.policy_audition_reader import user_span
from inkling_duplex.reasoning_audition import WIDTH
from scripts.policy_audition_reader_design import training
from scripts.reasoning_audition_apple import Native, render
from scripts.reasoning_gain_apple import _States
from scripts.reasoning_gain_store import check, digest, sha


def template(vocab, system, text):
    return vocab.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def envelope(vocab, system):
    marker = "p102-boundary-check"
    prefix, suffix = template(vocab, system, marker).split(marker)
    return {
        "before": list(vocab.encode(prefix, add_special_tokens=False)),
        "after": list(vocab.encode(suffix, add_special_tokens=False)),
    }


def mention_tokens(offsets, spans):
    positions = []
    for left, right in spans:
        hits = [i for i, (start, stop) in enumerate(offsets) if left < stop and right > start]
        check(
            hits and offsets[hits[0]][0] <= left < right <= offsets[hits[-1]][1]
            and hits == list(range(hits[0], hits[-1] + 1)), "Unaligned marked phrase",
        )
        positions.append(hits[0])
    check(len(set(positions)) == len(positions) == 4, "Non-unique training mentions")
    return positions


def align(vocab, system, text, row, span, labels):
    rendered = template(vocab, system, text)
    encoded = vocab(rendered, add_special_tokens=False, return_offsets_mapping=True)
    check(
        tuple(encoded["input_ids"]) == row and len(encoded["offset_mapping"]) == len(row)
        and rendered.count(text) == 1, "Tokenizer offset mismatch",
    )
    return mention_tokens(encoded["offset_mapping"][span], labels + rendered.index(text))


class ReaderSession(Native):
    def observe(self, ids, span):
        self.apple.guard()
        mx = self.mx
        view = copy(self.apple.model)
        view._decoder = _States(self.decoder)
        values = mx.array([list(ids)], dtype=mx.int32)
        with view.lease(0) as turn:
            states = turn.advance(values)[0]
            embedded = self.decoder.backbone.embed_tokens.weight[values[0, span]]
            mx.eval(states, embedded)
            last = np.asarray(states[-1]).copy()
            features = np.stack((np.asarray(states[span]), np.asarray(embedded)), axis=1)
        check(
            last.shape == (WIDTH,) and features.shape == (span.stop - span.start, 2, WIDTH)
            and last.dtype == features.dtype == np.float16 and np.isfinite(last).all()
            and np.isfinite(features).all(), "Expected frozen hidden states and embeddings",
        )
        return last, features

    def contexts(self, texts, language, *, labels=None):
        vocab = self.apple.vocab
        system = language["system"]
        tokens, ids = render(vocab, system, texts)
        chat = envelope(vocab, system)
        spans = [user_span(row, chat)[1] for row in ids]
        lengths = np.array([s.stop - s.start for s in spans], np.int32)
        check(0 < int(lengths.sum()) <= 160000, "Capture memory budget")
        h = np.empty((len(texts), WIDTH), np.float16)
        positions = np.empty((int(lengths.sum()), 2, WIDTH), np.float16)
        mentions = []
        start = perf_counter()
        offset = 0
        for i, (row, span) in enumerate(zip(ids, spans, strict=True)):
            last, view = self.observe(row, span)
            h[i] = last
            positions[offset:offset + len(view)] = view
            offset += len(view)
            if labels is not None:
                mentions.append(align(vocab, system, texts[i], row, span, labels[i]))
        elapsed = perf_counter() - start
        check(offset == len(positions), "Truncated activation bank")
        report = self.parity(ids, h)
        captured = {
            "tokens": tokens, "chat": chat, "h": h, "lengths": lengths,
            "prefix": digest(ids[0][:24]), "request_hashes": list(map(digest, ids)),
        }
        if labels is not None:
            captured["mentions"] = np.asarray(mentions, np.int32)
        return captured, positions, ids, report | {
            "prefix_s": elapsed, "prompts": len(texts), "max_prompt_tokens": max(map(len, ids)),
            "total_prompt_tokens": sum(map(len, ids)), "user_tokens": len(positions),
            "final_sha256": sha(h.tobytes()), "positions_sha256": sha(memoryview(positions).cast("B")),
        }


def capture_fit(session, language):
    texts, spans, targets = training(language)
    captured, positions, _, report = session.contexts(texts, language, labels=spans)
    readout, evidence = session.train_projection(captured["h"][:64], captured["tokens"])
    text = captured | {"readout": readout, "targets": targets}
    return {"text": text, "positions": positions}, report | evidence | {
        "target_mentions": 2 * len(texts), "decoy_mentions": 2 * len(texts),
        "families": 16, "wordings_per_order": 2,
    }
