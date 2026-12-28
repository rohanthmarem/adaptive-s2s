import os
import time
from importlib.metadata import version
from pathlib import Path

from scripts.policy_focus import (
    DYNAMIC, FIT, HEADS, LABELS, LEARNING, PROBES, WEIGHTS, features, fit, marker,
    predict, static, training,
)
from scripts.policy_ground_capture import check_files, validate
from scripts.policy_ground_inputs import RUNTIME, digest, parse, require, sha, write_once


def render(tokenizer, messages):
    template = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(template, add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    cuts = [i for i, token in enumerate(ids) if token == end]
    require(len(cuts) == len(messages), "Unexpected chat boundary")
    spans = []
    for pos, message in enumerate(messages[1:], 1):
        tokens = tokenizer.encode(message["content"], add_special_tokens=False)
        a, b = cuts[pos] - len(tokens), cuts[pos]
        require(
            a > cuts[pos - 1] and ids[a:b] == tokens
            and message["role"] == ("user" if pos % 2 else "assistant"),
            "Cannot isolate role content in native chat template",
        )
        spans.append((a, b))
    require(messages[-1]["role"] == "user", "Query must precede the response")
    check_ids(ids)
    return ids, spans


def check_ids(ids):
    require(
        0 < len(ids) <= RUNTIME["max_input_tokens"]
        and all(0 <= value < RUNTIME["vocab"] for value in ids)
        and set(ids).isdisjoint({RUNTIME["pad"], 248070, 248076, 248071}),
        "Prompt overflow or invalid token",
    )


def prepare():
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer

    from inkling_duplex.apple_generation import AppleDecoder

    torch.set_num_threads(1)
    revision = RUNTIME["revision"]
    name = "models--" + RUNTIME["model"].replace("/", "--")
    snapshot = Path(HF_HUB_CACHE) / name / "snapshots" / revision
    vocab = Path(RUNTIME["tokenizer_root"]) / revision
    check_files(snapshot, RUNTIME["weights"])
    check_files(vocab, RUNTIME["tokenizer"])
    tokenizer = AutoTokenizer.from_pretrained(vocab, local_files_only=True, token=False)
    stops = [tokenizer.convert_tokens_to_ids(s) for s in RUNTIME["stops"]]
    require(
        len(set(stops)) == 2 and tokenizer.pad_token_id == RUNTIME["pad"]
        and all(tokenizer.encode(s, add_special_tokens=False) == [t]
                for s, t in zip(RUNTIME["stops"], stops, strict=True)),
        "Stop or pad token changed",
    )
    model = AppleDecoder.load(snapshot, [s for s in RUNTIME["weights"] if s.endswith(".safetensors")])
    require(model.vocab == RUNTIME["vocab"], "Vocabulary mismatch")
    runtime = {
        "revision": revision, "stops": stops, "width": model.width,
        "versions": {k: version(k) for k in ("mlx", "mlx-lm", "torch", "transformers", "numpy")},
    }
    return Decoder(model, tokenizer, runtime)


class Decoder:
    def __init__(self, model, tokenizer, runtime):
        self.model = model
        self.tokenizer = tokenizer
        self.runtime = runtime
        self.special = set(tokenizer.all_special_ids)

    def clear(self):
        import mlx.core as mx

        mx.clear_cache()

    def prefix(self, ids, spans):
        import mlx.core as mx
        import numpy as np

        cut = spans[-1][1]
        cache = self.model.text.make_cache()
        hidden = self.model.backbone(mx.array([ids[:cut]], dtype=mx.int32), cache=cache)
        last = hidden[0].astype(mx.float32)
        mx.eval(last)
        return cache, np.asarray(last)

    def insert(self, ids, spans, marker_text):
        extra = self.tokenizer.encode(marker_text, add_special_tokens=False)
        require(
            not self.special.intersection(extra)
            and self.tokenizer.decode(extra, clean_up_tokenization_spaces=False) == marker_text,
            "Marker token collision or lossy rendering",
        )
        cut = spans[-1][1]
        full = ids[:cut] + extra + ids[cut:]
        check_ids(full)
        return full

    def generate(self, ids, cache=None):
        import mlx.core as mx
        import torch

        from inkling_duplex.apple_generation import greedy_ids

        stops, limit = self.runtime["stops"], RUNTIME["greedy_limit"]
        started = time.perf_counter()
        if cache is None:
            inputs = torch.tensor([ids], dtype=torch.long)
            before = time.perf_counter()
            tokens, first, _ = self.model.generate(inputs, RUNTIME["pad"], stops, limit)
            first += before - started
        else:
            def step(previous):
                chunk = ids if previous is None else [previous]
                logits = self.model.advance(mx.array([chunk], dtype=mx.int32), cache)
                choice = mx.argmax(logits, axis=-1)
                valid = mx.all(mx.isfinite(logits))
                mx.eval(choice, valid)
                require(valid.item(), "Non-finite logits")
                return choice.item()

            tokens, first, _ = greedy_ids(step, stops, limit)
        body = tokens[:-1] if tokens[-1] in stops else tokens
        text = self.tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        result = {
            "tokens": tokens, "first": first, "elapsed": time.perf_counter() - started,
            "text": text.strip(), "special": bool(self.special.intersection(body)),
        }
        validate(result, stops)
        return result

    def parity(self):
        log = []
        for row, suffix in zip(PROBES, ("", "u2", "withdrawn", "u1"), strict=True):
            raw, spans = render(self.tokenizer, static(row, "natural"))
            ids = self.insert(raw, spans, marker(row, suffix) if suffix else "")
            contiguous = self.generate(ids)
            cache, _ = self.prefix(raw, spans)
            split = self.generate(ids[spans[-1][1]:], cache)
            log.append({
                "ids": digest(ids), "contiguous": contiguous["tokens"], "split": split["tokens"],
            })
        return log

    def prepare_job(self, row, arm, weights):
        start = time.perf_counter()
        adaptive = arm in DYNAMIC
        ids, spans = render(self.tokenizer, static(row, "natural" if adaptive else arm))
        ready = time.perf_counter()
        record = {"tokenize": ready - start, "readout": 0.0, "prefix": 0.0, "cut": 0}
        cache = None
        if adaptive:
            cache, hidden = self.prefix(ids, spans)
            read = time.perf_counter()
            prediction = predict(features(hidden, spans, row), weights, len(row))
            label = prediction["labels"]["permuted" if arm == "permuted" else "state"]
            ids = self.insert(ids, spans, marker(row, label, arm == "status"))
            record.update(
                prediction=prediction, cut=spans[-1][1], readout=time.perf_counter() - read,
                prefix=read - ready, label=label,
            )
        record.update(inputs=len(ids), encoded=digest(ids))
        return ids, cache, record


def learn(decoder, binding, probes):
    import numpy as np

    train, labels, shuffled = training(parse(LEARNING.read_bytes()))
    rows, rendered, lengths = [], [], []
    started = time.perf_counter()
    for i, turns in enumerate(train):
        ids, spans = render(decoder.tokenizer, static(turns, "natural"))
        cache, hidden = decoder.prefix(ids, spans)
        rows.append(features(hidden, spans, turns))
        cut = spans[-1][1]
        rendered.append(digest(ids[:cut]))
        lengths.append(cut)
        del hidden, cache
        if (i + 1) % 12 == 0:
            decoder.clear()
    extracted = time.perf_counter()
    weights = fit(rows, labels, shuffled)
    elapsed = time.perf_counter() - extracted
    with WEIGHTS.open("xb") as stream:
        np.savez(stream, **weights)
        stream.flush()
        os.fsync(stream.fileno())
    write_once(FIT, {
        "binding": binding, "runtime": decoder.runtime, "parity": probes, "prefills": len(rows),
        "weights": sha(WEIGHTS.read_bytes()), "ordered": digest(rendered), "lengths": lengths,
        "prefill_seconds": extracted - started, "fit_seconds": elapsed,
    })


def load_heads(weights):
    import numpy as np

    with np.load(weights, allow_pickle=False) as data:
        require(set(data.files) == set(HEADS), "Missing head")
        result = {name: data[name] for name in HEADS}
    require(
        all(v.ndim == 2 and v.shape[1] == len(LABELS) and np.isfinite(v).all() for v in result.values()),
        "Changed head",
    )
    return result
