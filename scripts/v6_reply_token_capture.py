from __future__ import annotations

import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import v6_reply_token as rt
from scripts.reasoning_direct_store import ROOT, digest, file_hash, sha
from scripts.v6_reply_token import check
from scripts.v6_reply_token_data import SYSTEM


@dataclass(frozen=True)
class Condition:
    token: rt.Token
    prepare_s: float


class Apple:
    def __init__(self, generator, renderer, vocab, identity, mx, logits, guard):
        self.model = generator
        self.render = renderer
        self.vocab = vocab
        self.identity = identity
        self.mx = mx
        self.logits = logits
        self.guard = guard

    def verify(self, row):
        user = self.vocab.decode(row["context"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        check(self.vocab.encode(user, add_special_tokens=False) == row["context"], "context_roundtrip")
        check(self.render(system_prompt=SYSTEM, history=[], user_text=user, num_audio_tokens=0)
              == row["prompt"], "native_chat_parity")

    @contextmanager
    def lease(self, code):
        with self.model.lease(code) as turn:
            def step(ids):
                self.guard()
                raw = self.logits(self.mx, turn, ids, rt.VOCAB)
                self.mx.eval(raw)
                return np.asarray(raw)

            yield step

    def peak(self):
        return int(self.mx.get_peak_memory())


@contextmanager
def apple(guard):
    from scripts import v6_attention_reply as p40

    p40.fresh_process()
    sys.path[:0] = [str(ROOT / folder) for folder in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from scripts import v6_reply_stream as stream

    guard()
    with stream.lease("mlx"):
        import torch
        from inkling_duplex import tone_attention_apple as native

        torch.set_num_threads(1)
        native.require_precision()
        import mlx.core as mx

        check(mx.metal.is_available() and mx.default_device().type == mx.gpu, "apple_device")
        mx.set_cache_limit(64 * 2**20)
        model, render, vocab, stops, _, pins = p40.language()
        try:
            from mlx_lm.models import qwen3_5

            check(model.vocab == rt.VOCAB and tuple(stops) == rt.STOPS
                  and pins["checkpoint"] == p40.CHECKPOINT
                  and tuple(p40.TONE_LABELS) == ("neutral", "happy", "sad", "angry"), "backbone")
            backend = {"qwen_source": file_hash(Path(qwen3_5.__file__)),
                       "mlx": getattr(mx, "__version__", None), "torch": str(torch.__version__)}
            guard()
            yield Apple(model, render, vocab, digest(pins | backend), mx, p40.parity._logits, guard)
        finally:
            model.invalidate()
            mx.synchronize()
            mx.clear_cache()


def conditions(head, rows, index):
    row = rows[index]
    check(set(row) == {"context", "prompt", "audio", "donors"}
          and len(row["audio"]) == len(row["donors"]) == 2
          and 0 < len(row["prompt"]) <= rt.PROMPT
          and all(type(t) is int and 0 <= t < rt.VOCAB for t in row["prompt"]), "query_projection")
    context = rt.lexical(row["context"])
    paths = {}
    heard = []
    for k, audio in enumerate(row["audio"]):
        features = rt.matrix(np.asarray(audio), (rt.WIDTH,))
        receipt = head.listen(features)
        heard.append(list(receipt.categories))
        for arm in rt.ARMS:
            if arm == "text" and k:
                continue
            donor = None
            if arm == "donor":
                flat = row["donors"][k]
                if flat is None:
                    continue
                check(type(flat) is int and 0 <= flat < 2 * len(rows) and flat // 2 != index
                      and rows[flat // 2] is not None, "donor_index")
                donor = np.asarray(rows[flat // 2]["audio"][flat % 2])
            start = perf_counter()
            token = head.prepare(None if arm == "text" else features, context, arm=arm, donor=donor)
            elapsed = perf_counter() - start
            check(token.code == (None if arm == "text" else receipt.code), "hard_code_mismatch")
            paths[arm, k] = Condition(token, elapsed)
    return heard, paths


def by_arm(outputs):
    check(("text", 0) in outputs and ("text", 1) not in outputs, "shared_disabled_path")
    return {arm: [outputs.get((arm, k if arm != "text" else 0)) for k in (0, 1)] for arm in rt.ARMS}


class Auditor:
    def __init__(self):
        self.raw = {}
        self.decisions = {}
        self.count = Counter()
        self.max_error = 0.0

    def observe(self, head, path, prefix, raw, decision, target=None, score=None):
        self.count["decisions"] += 1
        token = path.token
        key = (token.code, tuple(prefix))
        base = rt.checked_logits(raw)
        expected = int(np.argmax(base))
        zero = head.adjust(None, prefix, raw)
        check(not zero.ids and not zero.deltas and zero.base == zero.winner == expected == decision.base,
              "zero_token_parity")
        if token.style is None or len(prefix) >= rt.LIMIT or expected >= rt.ORDINARY:
            check(not decision.ids and decision.winner == expected, "bypass")
        self.count["zero_token_parity"] += 1
        raw_hash = sha(raw.tobytes())
        if key in self.raw:
            self.count["same_native_prefix"] += 1
        check(self.raw.setdefault(key, raw_hash) == raw_hash, "same_native_prefix")
        identity = (token, key)
        if identity in self.decisions:
            self.count["same_condition_prefix"] += 1
        check(self.decisions.setdefault(identity, decision) == decision, "same_condition_prefix")
        adjusted = base.copy()
        if decision.ids:
            ids = list(decision.ids)
            check(len(ids) == len(set(ids)) <= rt.SUPPORT and max(ids) < rt.ORDINARY and min(ids) >= 0,
                  "support")
            adjusted[ids] += np.asarray(decision.deltas)
            self.count["support_adjusted"] += 1
        check(int(np.argmax(adjusted)) == decision.winner and
              all(decision.at(eos) == 0.0 for eos in rt.STOPS), "decision_parity")
        if target is not None:
            peak = float(np.max(adjusted))
            normalizer = peak + float(np.log(np.sum(np.exp(adjusted - peak), dtype=np.float64)))
            error = abs(float(adjusted[target]) - normalizer - score)
            check(np.isfinite(error) and error <= 1e-9, "dense_normalization")
            self.max_error = max(self.max_error, error)
            self.count["teacher_positions"] += 1
            self.count["outside_support"] += int(target not in decision.ids)
            self.count["eos_positions"] += int(target == rt.STOPS[0])


def generate_one(runtime, head, path, prompt, *, audit=None):
    emitted = []
    token = path.token
    stats = Counter()
    head_s = path.prepare_s
    first = None
    terminal = None
    finish = "cap"
    start = perf_counter()
    with runtime.lease(token.code) as step:
        ids = prompt
        for _ in range(rt.GREEDY):
            raw = step(ids)
            adjust_start = perf_counter()
            decision = head.adjust(token, emitted, raw)
            after = perf_counter()
            head_s += after - adjust_start
            if first is None:
                first = after - start + path.prepare_s
            stats[decision.reason] += 1
            stats["changes"] += int(decision.winner != decision.base)
            if audit is not None:
                audit.observe(head, path, emitted, raw, decision)
            chosen = decision.winner
            if chosen >= rt.ORDINARY:
                terminal = chosen
                finish = "stop" if chosen in rt.STOPS else "reserved"
                break
            emitted.append(chosen)
            ids = [chosen]
    total = perf_counter() - start + path.prepare_s
    return {"ids": emitted, "finish": finish, "terminal": terminal, "code": token.code, "events": dict(stats),
            "first_s": first, "total_s": total, "head_s": head_s, "prepare_s": path.prepare_s}


def generate(runtime, head, rows, index, *, audit=None):
    row = rows[index]
    if row is None:
        return None
    heard, paths = conditions(head, rows, index)
    runtime.verify(row)
    order = list(paths)
    offset = index % len(order)
    output = {key: generate_one(runtime, head, paths[key], row["prompt"], audit=audit)
              for key in order[offset:] + order[:offset]}
    return {"heard": heard, "arms": by_arm(output)}


def teacher_path(runtime, head, paths, prompt, answer, *, audit=None):
    check(2 <= len(answer) <= rt.TEACHER and answer[-1] == rt.STOPS[0], "reference_stop")
    rt.lexical(answer[:-1])
    check(len({p.token.code for p in paths.values()}) == 1, "crossed_codes")
    code = next(iter(paths.values())).token.code
    prefix = []
    values = {k: [] for k in paths}
    with runtime.lease(code) as step:
        ids = prompt
        for target in answer:
            raw = step(ids)
            base = rt.checked_logits(raw)
            base_probability = float(base[target]) - rt.log_partition(base)
            for key, path in paths.items():
                decision = head.adjust(path.token, prefix, base)
                value = base_probability + decision.at(target)
                check(np.isfinite(value) and value <= 1e-9, "log_probability")
                if audit is not None:
                    audit.observe(head, path, prefix, raw, decision, target, value)
                values[key].append(value)
            prefix.append(target)
            ids = [target]
    return {k: float(np.mean(v, dtype=np.float64)) for k, v in values.items()}


def teacher(runtime, head, rows, index, answers, *, audit=None):
    row = rows[index]
    check((row is None) == (answers is None), "eligibility_changed")
    if row is None:
        return None
    check(len(answers) == 2 and answers[0] != answers[1], "reference_pair")
    runtime.verify(row)
    heard, paths = conditions(head, rows, index)
    codes = defaultdict(dict)
    for key, path in paths.items():
        codes[path.token.code][key] = path
    values = {key: [] for key in paths}
    for group in codes.values():
        for answer in answers:
            part = teacher_path(runtime, head, group, row["prompt"], answer, audit=audit)
            for key, value in part.items():
                values[key].append(value)
    return {"heard": heard, "arms": by_arm(values), "native_paths": 2 * len(codes),
            "native_positions": len(codes) * sum(map(len, answers))}


def strip_timings(generated):
    if generated is None:
        return None
    return {"heard": generated["heard"], "arms": {
        arm: [None if item is None else {k: v for k, v in item.items() if not k.endswith("_s")} for item in turns]
        for arm, turns in generated["arms"].items()
    }}


def replay(runtime, head, rows, index, answers, locked_generation, locked_teacher):
    audit = Auditor()
    generated = generate(runtime, head, rows, index, audit=audit)
    measured = teacher(runtime, head, rows, index, answers, audit=audit)
    check(strip_timings(generated) == strip_timings(locked_generation), "generation_replay")
    if generated is None:
        check(locked_teacher is None, "missing_replay")
        return {"available": False}
    check(measured["heard"] == locked_teacher["heard"] and measured["native_paths"] == locked_teacher["native_paths"]
          and measured["native_positions"] == locked_teacher["native_positions"], "teacher_provenance")
    error = 0.0
    for arm in rt.ARMS:
        for actual, expected in zip(measured["arms"][arm], locked_teacher["arms"][arm], strict=True):
            check((actual is None) == (expected is None), "teacher_missing")
            if expected is not None:
                difference = float(np.max(np.abs(np.array(actual) - np.array(expected))))
                check(np.isfinite(difference) and difference <= 1e-6, "teacher_replay")
                error = max(error, difference)
    check(all(audit.count[key] > 0 for key in ("same_native_prefix", "same_condition_prefix",
                                               "zero_token_parity", "eos_positions")), "empty_replay")
    return {"available": True, "checked": dict(audit.count), "max_logp_error": error,
            "max_normalization_error": audit.max_error}
