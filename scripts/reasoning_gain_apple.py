from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from inkling_duplex.reasoning_gain import ARMS, GainDecoder, GainToken, geometry, prepare, prepare_controls
from scripts.reasoning_gain_store import check, digest, encode, sha


STOPS = (248046, 248044)
CHECKPOINT = "0b9f682659ada1269e2b67e5ff0124a9d9b6165f3d6244bb17d284bb91154349"


class _States:
    def __init__(self, decoder):
        self.text = decoder.text
        self.backbone = decoder.backbone

    def advance(self, ids, cache, embeddings):
        return self.backbone(ids, cache=cache, input_embeddings=embeddings)


def _teacher(mx, generator, code, prompt, target, guard):
    check(
        0 < len(prompt) <= 224 and 1 < len(target) <= 192 and target[-1] == STOPS[0]
        and all(0 <= n < STOPS[1] for n in target[:-1]), "Teacher alignment",
    )
    view = copy(generator)
    view._decoder = _States(generator._decoder)
    classifier = generator._decoder.classifier
    tokens = mx.array([list(prompt) + list(target[:-1])], dtype=mx.int32)
    labels = mx.array(target, dtype=mx.int32)
    parts = []
    guard()
    with view.lease(code) as turn:
        states = turn.advance(tokens)[0, len(prompt) - 1:]
        check(states.shape == (len(target), 1024), "Teacher positions")
        for i in range(0, len(target), 16):
            guard()
            raw = classifier(states[i:i + 16])
            check(
                raw.dtype == mx.float16 and raw.shape == (min(16, len(target) - i), 248320),
                "Expected full tied FP16 logits",
            )
            z = raw.astype(mx.float32)
            valid = mx.all(mx.isfinite(z))
            shifted = z - mx.max(z, axis=1, keepdims=True)
            pick = mx.take_along_axis(shifted, labels[i:i + 16, None], axis=1)[:, 0]
            selected = pick - mx.logsumexp(shifted, axis=1)
            mx.eval(valid, selected)
            check(valid.item(), "Nonfinite raw logits")
            parts.append(np.asarray(selected).copy())
    logp = np.concatenate(parts)
    check(logp.shape == (len(target),) and np.isfinite(logp).all() and np.max(logp) <= 0, "Teacher values")
    return logp


def _snapshot(model, guard):
    from mlx.utils import tree_flatten

    digest_ = sha256()
    total = 0
    for name, value in sorted(tree_flatten(model._decoder.text.parameters())):
        guard()
        check(value.dtype in (model._mx.float16, model._mx.float32), "Unexpected frozen parameter type")
        digest_.update(encode([name, str(value.dtype), list(value.shape)]))
        blocks = value.reshape(-1)
        for start in range(0, blocks.size, 2 ** 20):
            data = np.ascontiguousarray(np.asarray(blocks[start:start + 2 ** 20]))
            digest_.update(data.view(np.uint8))
            total += data.nbytes
    check(total > 0, "Missing frozen Qwen parameters")
    return digest_.hexdigest()


class Apple:
    def __init__(self, model, vocab, mx, parity, pins, guard):
        self.guard = guard
        self.model = model
        self.vocab = vocab
        self.mx = mx
        self.parity = parity
        self.decoder = GainDecoder(model)
        self.gains = self.decoder.gains()
        self.system = geometry(self.gains)
        self.pins = pins
        self.weights = tuple(model._weights.values())
        self.identity = self._identity()

    def _identity(self):
        from mlx_lm.models import qwen3_5

        state = self.parity.load_state("context", expected=CHECKPOINT)
        return digest({
            "pins": self.pins,
            "mlx": getattr(self.mx, "__version__", None),
            "source": sha(Path(qwen3_5.__file__).read_bytes()),
            "loaded_qwen": _snapshot(self.model, self.guard),
            "checkpoint": {key: sha(value.tobytes()) for key, value in state.items()},
            "gains": sha(self.decoder.gains().tobytes()),
        })

    def verify(self):
        check(
            all(a is b for a, b in zip(self.weights, self.model._weights.values(), strict=True))
            and self.identity == self._identity() and self.decoder._current(), "P40 weights changed",
        )

    def _binding(self, token):
        if isinstance(token, GainToken):
            bound = self.decoder.bind(token)
            return bound.generator, bound.code
        check(type(token) is int and 0 <= token < 4, "Unexpected raw hard code")
        return self.model, token

    def scores(self, token, prompt, target):
        generator, code = self._binding(token)
        return _teacher(self.mx, generator, code, prompt, target, self.guard)

    def teacher(self, token, prompt, target):
        lp = self.scores(token, prompt, target)
        return [float(lp.mean(dtype=np.float64)), float(lp[-1])]

    def greedy(self, token, prompt, cap):
        self.guard()
        start = perf_counter()
        generator, code = self._binding(token)
        ids = []
        with generator.stream(prompt, code, STOPS, cap) as stream:
            for event in stream:
                check(
                    event.index == len(ids) and event.is_stop == (event.token_id in STOPS),
                    "Inconsistent decoding event",
                )
                ids.append(event.token_id)
                if len(ids) == 1:
                    first = perf_counter() - start
                if len(ids) % 8 == 0:
                    self.guard()
        check(0 < len(ids) <= cap and event.finish_reason in ("stop", "length"), "Greedy accounting")
        return {
            "ids": ids, "reason": event.finish_reason, "first_s": first,
            "elapsed_s": perf_counter() - start, "active_s": event.active_s, "setup_s": event.setup_s,
        }

    def parity_check(self, code, prompt, target, cap, *, incremental=False):
        zero = GainToken(code, np.zeros((4, 4), np.float32))
        hard = self.scores(code, prompt, target)
        direct = self.scores(zero, prompt, target)
        check(hard.tobytes() == direct.tobytes(), "Nonexact zero teacher")
        old, new = self.greedy(code, prompt, cap), self.greedy(zero, prompt, cap)
        check(old["ids"] == new["ids"] and old["reason"] == new["reason"], "Nonexact zero greedy")
        result = {"teacher_exact": True, "greedy_exact": True}
        if incremental:
            sequential = self.parity._teacher(self.mx, self.model, code, prompt, target)
            bound = self.decoder.bind(zero)
            clone = self.parity._teacher(self.mx, bound.generator, code, prompt, target)
            check(sequential.tobytes() == clone.tobytes(), "Nonexact incremental zero parity")
            result["incremental_exact"] = True
            result["incremental_prefill_max_abs"] = float(np.max(np.abs(sequential - hard)))
        return result


@contextmanager
def apple(guard):
    from scripts import v6_attention_reply as p40

    p40.fresh_process()
    from scripts import v6_reply_stream as stream

    guard()
    with stream.lease("mlx"):
        import torch
        from inkling_duplex import tone_attention_apple as native

        torch.set_num_threads(1)
        native.require_precision()
        import mlx.core as mx

        check(mx.metal.is_available() and mx.default_device().type == mx.gpu, "Expected Apple GPU")
        mx.set_cache_limit(64 * 2 ** 20)
        model, _, vocab, stops, _, pins = p40.language()
        try:
            check(
                pins["checkpoint"] == CHECKPOINT and tuple(stops) == STOPS and model.vocab == 248320
                and tuple(p40.TONE_LABELS) == ("neutral", "happy", "sad", "angry"), "P40 bindings",
            )
            guard()
            session = Apple(model, vocab, mx, p40.parity, pins, guard)
            yield session
            session.verify()
        finally:
            model.invalidate()
            mx.synchronize()
            mx.clear_cache()


def slope(model, train, position):
    cell, code = divmod(position, 4)
    example = train["cells"][cell]
    prompt, target = example["prompt"], example["target"]
    proof = model.parity_check(code, prompt, target, 40, incremental=True) if position < 8 else {}
    begin = perf_counter()
    values = [model.teacher(code, prompt, target)]
    for column in range(16):
        for sign in (1, -1):
            offset = np.zeros(16, np.float32)
            offset[column] = sign * model.system["radius"]
            token = GainToken(code, offset.reshape(4, 4))
            values.append(model.teacher(token, prompt, target))
    return {
        "cell": cell, "code": code, "gains": model.gains, "scores": np.array(values),
        "checks": proof, "teacher_s": perf_counter() - begin, "labels": len(target) * len(values),
    }


def _turn(data, index, state):
    return prepare(data["x"][index], data["y"][index], int(data["ticks"][index]), state)


def qualify(model, train, fitted, i):
    state = fitted["state"]
    check(np.array_equal(state["codes"], model.gains), "Changed native gains")
    evidence = {}
    if i == 0:
        row = train["cells"][0]
        evidence = model.parity_check(0, row["prompt"], row["target"], 40, incremental=True)
        check(
            np.array_equal(model.teacher(0, row["prompt"], row["target"]), fitted["base"][0, 0]),
            "Unchanged hard baseline required",
        )
    results = []
    for left, right in train["pairs"][i * 5:i * 5 + 5]:
        rows = []
        for a, b in ((left, right), (right, left)):
            token, donor = _turn(train, a, state), _turn(train, b, state)
            own, other = train["cell"][[a, b]]
            hard = fitted["base"][[own, other], token.code, 0]
            cells = [train["cells"][idx] for idx in (own, other)]
            margins = [float(hard[0] - hard[1])]
            for change in (token, token.swap(donor)):
                one, two = [model.teacher(change, c["prompt"], c["target"])[0] for c in cells]
                margins.append(one - two)
            rows.append(margins)
        results.append(np.mean(rows, axis=0).tolist())
    check(len(results) == 5, "Inconsistent qualification group")
    return {"margins": results, "checks": evidence}


def conditions(query, state):
    check(
        set(query) == {"id", "x", "y", "ticks", "prompt", "cap"}
        and query["x"].shape == (2, 960) and query["y"].shape == (2, 8)
        and query["ticks"].shape == (2,) and query["cap"] in (40, 192), "Blind query projection",
    )
    tokens, elapsed = [], []
    for j in (0, 1):
        begin = perf_counter()
        token = _turn(query, j, state)
        elapsed.append(perf_counter() - begin)
        row = prepare_controls(query["x"][j], query["y"][j], int(query["ticks"][j]), state)
        check(
            np.array_equal(token.delta, row["gain"].delta) and token.code == row["gain"].code,
            "Control feature discrepancy",
        )
        tokens.append(row)
    for j in (0, 1):
        tokens[j]["swap"] = tokens[j]["gain"].swap(tokens[1 - j]["gain"])
        tokens[j]["hard"] = tokens[j]["hard"].code
    return tokens, elapsed


def _order(pid):
    return sorted(ARMS, key=lambda arm: digest(["P86/arm", pid, arm]))


def generate(model, query, state):
    tokens, elapsed = conditions(query, state)
    rows = {}
    for arm in _order(query["id"]):
        rows[arm] = [model.greedy(row[arm], query["prompt"], query["cap"]) for row in tokens]
    return {
        "id": query["id"], "prepare_s": elapsed, "codes": [row["hard"] for row in tokens],
        "rows": rows,
    }


def teacher(model, query, state, options):
    check(options["id"] == query["id"] and set(options) == {"id", "options"}, "Unordered references")
    tokens, _ = conditions(query, state)
    rows = {}
    for arm in _order(query["id"]):
        rows[arm] = np.array([
            [model.teacher(row[arm], query["prompt"], answer) for answer in options["options"]]
            for row in tokens
        ], dtype=np.float64)
    return {"id": query["id"], "rows": rows}


def fact_probe(model, train, state, example, index):
    replies = {"hard": [], "gain": []}
    for take in train["pairs"][index]:
        token = _turn(train, take, state)
        replies["hard"].append(model.greedy(token.code, example["prompt"], 40))
        replies["gain"].append(model.greedy(token, example["prompt"], 40))
    return {"index": index, "replies": replies, "fact": example["fact"]}


def replay(model, query, state, options, prior, likelihood):
    from scripts.reasoning_gain_score import check_replay

    check(
        prior["id"] == query["id"] == likelihood["id"] == options["id"]
        and set(prior["rows"]) == set(likelihood["rows"]) == set(ARMS), "Replay identities",
    )
    current = generate(model, query, state)
    second = teacher(model, query, state, options)
    check(current["codes"] == prior["codes"], "Replay code drift")
    errors = []
    for arm in ARMS:
        errors.append(check_replay(
            prior["rows"][arm], current["rows"][arm], likelihood["rows"][arm], second["rows"][arm],
        ))
    check_ = model.parity_check(current["codes"][0], query["prompt"], options["options"][0], query["cap"])
    return {"id": query["id"], "max_teacher_delta": max(errors), "checks": check_}
