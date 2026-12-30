from copy import copy
from time import perf_counter

import numpy as np

from inkling_duplex.reasoning_audition import (
    BLOCK, RANK, VOCAB, WIDTH, action_ids, intervene, pairs, prompt,
)
from scripts.reasoning_audition_design import training
from scripts.reasoning_gain_apple import _States
from scripts.reasoning_gain_store import check, digest, sha


BATCH = 16


def competition(peak, letters):
    letters = action_ids(letters)
    check(
        peak.shape == (VOCAB,) and peak.dtype.kind == "f" and np.isfinite(peak).all(),
        "Expected all native competitor peaks",
    )
    values = peak.astype(np.float32)
    values[list(letters)] = -np.inf
    selected = np.argsort(-values, kind="stable")[:64]
    check(len(set(selected)) == 64 and not set(letters).intersection(selected), "Overlapping competition")
    return np.array([*letters, *selected], np.int32)


def render(vocab, system, texts):
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    letters = "ABC"
    tokens = [vocab.encode(k, add_special_tokens=False) for k in letters]
    check(all(len(t) == 1 for t in tokens), "Non-atomic action")
    ids = action_ids([t[0] for t in tokens])
    result = []
    for text in texts:
        values = render_audio_prompt(vocab, system_prompt=system, history=[], user_text=text, num_audio_tokens=0)
        template = vocab.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        check(template.count(system) == template.count(text) == 1, "Modified system or user request")
        for label, token in zip(letters, ids, strict=True):
            check(
                vocab.encode(template + label, add_special_tokens=False) == values + [token],
                "Non-atomic action in context",
            )
        result.append(prompt(values))
    check(len(set(result)) == len(texts) and len({v[:24] for v in result}) == 1, "Prompt collision or variable prefix")
    return list(ids), result


class Native:
    def __init__(self, apple):
        self.apple = apple
        self.mx = apple.mx
        self.decoder = apple.model._decoder
        matrix = self.decoder.backbone.embed_tokens.weight
        check(
            self.decoder.text.args.tie_word_embeddings is True and matrix.shape == (VOCAB, WIDTH)
            and matrix.dtype == self.mx.float16, "Expected tied P40 head",
        )

    def encode(self, prompt_ids):
        self.apple.guard()
        mx = self.mx
        view = copy(self.apple.model)
        view._decoder = _States(self.decoder)
        values = mx.array([list(prompt(prompt_ids))], dtype=mx.int32)
        with view.lease(0) as turn:
            state = turn.advance(values)[0, -1]
            mx.eval(state)
            hidden = np.asarray(state).copy()
        check(hidden.dtype == np.float16 and hidden.shape == (WIDTH,) and np.isfinite(hidden).all(), "Prompt state")
        return hidden

    def _raw(self, states):
        self.apple.guard()
        mx = self.mx
        check(
            states.dtype == np.float16 and states.shape == (len(states), WIDTH)
            and 1 <= len(states) <= BATCH and np.isfinite(states).all(), "Decoder positions",
        )
        z = self.decoder.classifier(mx.array(states))
        check(z.shape == (len(states), VOCAB) and z.dtype == mx.float16, "Native logits geometry")
        return z

    def _batches(self, states):
        for offset in range(0, len(states), BATCH):
            x = states[offset:offset + BATCH]
            n = len(x)
            if n < BATCH:
                x = np.concatenate((x, np.repeat(x[-1:], BATCH - n, axis=0)))
            yield n, self._raw(x)

    def greedy(self, states):
        mx = self.mx
        tokens, flags = [], []
        for n, logits in self._batches(states):
            valid = mx.all(mx.isfinite(logits))
            choices = mx.argmax(logits, axis=1)
            maxima = mx.max(logits, axis=1, keepdims=True)
            unique = mx.sum((logits == maxima).astype(mx.int32), axis=1) == 1
            mx.eval(valid, choices, unique)
            check(valid.item(), "Nonfinite unmasked logits")
            tokens.append(np.asarray(choices, dtype=np.int32)[:n].copy())
            flags.append(np.asarray(unique, dtype=bool)[:n].copy())
        return np.concatenate(tokens), np.concatenate(flags)

    def argmax(self, states):
        tokens, unique = self.greedy(states)
        return np.where(unique, tokens, -1)

    def parity(self, ids, h):
        mx = self.mx
        neutral = {"V": np.zeros((WIDTH, RANK), np.float32), "W": np.zeros((49, RANK), np.float32),
                   "U": np.zeros((RANK, WIDTH), np.float32)}
        blank = np.zeros((len(h), BLOCK), np.float32)
        direct = intervene(h, h.astype(np.float32), pairs(blank, blank), neutral)
        check(np.array_equal(direct, h), "Nonzero intervention at origin")
        for (_, original), (_, zero) in zip(self._batches(h), self._batches(direct), strict=True):
            equal = mx.all(original == zero) & mx.all(mx.isfinite(original))
            mx.eval(equal)
            check(equal.item(), "Zero intervention changed native vocabulary")
        for row, expected in zip(ids, h, strict=True):
            raw = self._raw(expected[None])
            top = mx.argmax(raw, axis=1)
            valid = mx.all(mx.isfinite(raw))
            mx.eval(top, valid)
            check(
                valid.item() and [int(top.item())] == self.apple.greedy(0, list(row), 1)["ids"],
                "Neutral first-token mismatch",
            )
        return {"zero_exact": len(ids), "native_first_exact": len(ids)}

    def capture(self, texts, language):
        tokens, ids = render(self.apple.vocab, language["system"], texts)
        start = perf_counter()
        h = np.stack([self.encode(row) for row in ids])
        elapsed = perf_counter() - start
        report = self.parity(ids, h)
        return {
            "tokens": tokens, "h": h, "prefix": digest(ids[0][:24]), "request_hashes": list(map(digest, ids)),
        }, ids, report | {
            "prefix_s": elapsed, "prompts": len(texts), "max_prompt_tokens": max(map(len, ids)),
            "total_prompt_tokens": sum(map(len, ids)), "states_sha256": sha(h.tobytes()),
        }

    def train_projection(self, h, tokens):
        check(h.shape == (64, WIDTH), "Training mask quota")
        mx = self.mx
        peak = np.full(VOCAB, -np.inf, np.float32)
        for _, logits in self._batches(h):
            value = mx.max(logits, axis=0)
            valid = mx.all(mx.isfinite(logits))
            mx.eval(value, valid)
            check(valid.item(), "Nonfinite training peak")
            np.maximum(peak, np.asarray(value), out=peak)
        ids = competition(peak, tokens)
        rows = mx.array(ids)
        readout = self.decoder.backbone.embed_tokens.weight[rows]
        mx.eval(readout)
        matrix = np.asarray(readout, np.float32).copy()
        check(matrix.shape == (67, WIDTH) and np.isfinite(matrix).all(), "Tied row selection")
        reference = []
        for n, logits in self._batches(h):
            subset = mx.take(logits, rows, axis=1)
            mx.eval(subset)
            reference.append(np.asarray(subset, np.float32)[:n].copy())
        native = np.concatenate(reference)
        check(np.array_equal(native.max(0), peak[ids]), "Training vocabulary order")
        error = float(np.max(np.abs(native - h.astype(np.float32) @ matrix.T)))
        check(error <= 0.125, "Tied FP32 training readout differs")
        return matrix, {"train_readout_max_abs": error, "competitors": 64, "selection": sha(ids.tobytes())}


def neutral(session, language, prior):
    texts, instructions, table = training(language)
    check(len(texts) == 64 and prior["native"] == session.apple.identity, "Different P86/P94 native identity")
    features, _, report = session.capture(texts, language)
    readout, evidence = session.train_projection(features["h"], features["tokens"])
    disjoint = features["prefix"] not in prior["prefixes"] and set(prior["requests"]).isdisjoint(features["request_hashes"])
    return features | {
        "instructions": instructions, "table": table, "readout": readout, "gains": session.apple.gains,
        "gain_request_gate": disjoint,
    }, report | evidence | {"previous_request_gate": disjoint}
