from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from os import getpid
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "out/encoder_v6/aeq/reply"
PLAN = BASE / "experiments/encoder_v6/aeq_reply_plan.json"
RESULT = PLAN.with_name("aeq_reply.json")
TONE = BASE / "src/inkling_duplex/tone_mlx.py"
GROUPS = 109
REPLAY = (0, 54, 108)
CODES = (0, 1, 2, 3, None)
LABELS = ("neutral", "happy", "sad", "angry", "zero")
STOPS = (248046, 248044)
CAP = 192
VOCAB = 248320
CONTEXT = "617badb6eb35a80d8e783bb5e855a0fb1ea144b1c7edbef356fd327df42b0271"
LANGUAGE = "c4744bc9bb4f6d4d2337621cdd3bfa97dd4aa6e03d75238455df4962863348ba"
HEADER = struct.Struct("<BIIQ32s32s32s32s")
SCORES = 5 * 3 * 8
PAYLOAD = SCORES + 5 * CAP * 8


def _check(ok, reason):
    if not ok:
        raise ValueError(f"AEQ language capture rejected: {reason}")


def _sha(data):
    return hashlib.sha256(data).digest()


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _pretty(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _bytes(path, size=None):
    _check(path.is_file() and path.resolve() == path, "missing or linked file")
    length = path.stat().st_size
    _check(length == size if size is not None else 0 < length <= 2**20, "file length")
    with path.open("rb") as f:
        raw = f.read(length + 1)
    _check(len(raw) == length, "short read")
    return raw


def _committed(path):
    raw = _bytes(path)
    name = path.relative_to(BASE).as_posix()
    _check(raw == subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=BASE), name)
    return raw


def _pins():
    raw = _committed(PLAN)
    spec = json.loads(raw)
    _check(spec["tone_mlx_sha256"] is not None, "awaiting frozen tone_mlx")
    _check(_sha(_committed(TONE)).hex() == spec["tone_mlx_sha256"], "MLX readout drift")
    for name, expected in spec["sha256"].items():
        read = _committed if name == "scripts/v6_tone_reply.py" else _bytes
        _check(_sha(read(BASE / name)).hex() == expected, f"source drift {name}")
    identity = json.loads(_bytes(PLAN.with_name("aeq_language.json")))
    model = json.loads(_bytes(PLAN.with_name("tone_rollout_plan.json")))
    _check(
        spec["groups"] == identity["encoded_groups"] == GROUPS and identity["passed"] is True
        and spec["language_sha256"] == identity["language_sha256"] == LANGUAGE
        and spec["context_sha256"] == model["anchor"]["state"] == CONTEXT
        and spec["labels"] == list(LABELS) and spec["codes"] == list(CODES)
        and spec["teacher_columns"] == ["neutral", "amused", "anger"]
        and spec["stops"] == list(STOPS) and spec["cap"] == CAP
        and spec["replay"] == list(REPLAY) and spec["MLX_ENABLE_TF32"] == "0",
        "protocol",
    )
    return _sha(raw)


def _runtime():
    _check(
        os.environ.get("MLX_ENABLE_TF32") == "0"
        and not any(k == "mlx" or k.startswith("mlx.") for k in tuple(sys.modules)),
        "start a fresh process with MLX_ENABLE_TF32=0 before import",
    )
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false",
    )
    names = ("mlx", "mlx-lm", "torch", "transformers", "tokenizers", "numpy")
    packages = {name: version(name) for name in names}
    return _sha(_compact([platform.platform(), platform.python_version(), packages, "tf32=0"]))


def _source():
    from scripts import v6_aeq_f64 as f64
    from scripts import v6_aeq_language as language

    contract = json.loads(_bytes(PLAN.with_name("aeq_language.json")))
    _check(language._manifest() == contract["files"], "language inputs")
    receipt, groups = f64.collect()
    _check(
        _pretty(receipt) == _bytes(f64.RESULT)
        and receipt["deliveries"]["joint"] == GROUPS * 4 and len(groups) == GROUPS,
        "f64 identity",
    )
    return groups


def _pack(groups, render, vocab, stops, system, digest):
    from scripts import v6_aeq_language as language
    from scripts import v6_reply_data as assets

    contract = json.loads(_bytes(PLAN.with_name("aeq_language.json")))
    _check(
        digest == CONTEXT and tuple(stops) == STOPS
        and system == language.prior.CFG["system"] and render.args[0] is vocab
        and assets.qd.vocabulary_pins() == contract["tokenizer"],
        "unexpected model, stops, or tokenizer",
    )
    encode = partial(vocab.encode, add_special_tokens=False)
    decode = partial(vocab.decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def verified(text):
        return language.prior.verified_ids(text, encode, decode)

    rows = language.pack(groups, render, verified, stops)
    _check(language.fingerprint(rows) == LANGUAGE and len(rows) == GROUPS, "packed IDs")
    return rows


def _row_id(row):
    return _sha(_compact([row.number, row.prompt_ids, row.targets]))


def _validate_scores(scores):
    _check(
        isinstance(scores, np.ndarray) and not np.ma.isMaskedArray(scores)
        and scores.shape == (5, 3) and scores.dtype == np.float64
        and np.isfinite(scores).all() and not (scores > 0).any(),
        "teacher scores",
    )


def _parse(payload):
    _check(len(payload) == PAYLOAD, "payload length")
    scores = np.frombuffer(payload, dtype="<f8", count=15).reshape(5, 3)
    generated = np.frombuffer(payload, dtype="<i8", offset=SCORES).reshape(5, CAP)
    _validate_scores(scores)
    live = generated >= 0
    lengths = live.sum(1)
    terminal = np.isin(generated, STOPS)
    _check(
        (generated >= -1).all() and (generated < VOCAB).all() and (lengths > 0).all()
        and np.array_equal(live, np.arange(CAP)[None] < lengths[:, None])
        and not (terminal[:, :-1] & live[:, 1:]).any()
        and (terminal.any(1) | (lengths == CAP)).all(),
        "invalid generated extent or stop",
    )
    return scores, generated


def _measure(decoder, row):
    from scripts import v6_tone_teacher as teacher

    scores = teacher.score(decoder, row.prompt_ids, row.targets, CODES, STOPS)
    _validate_scores(scores)
    generated = np.full((5, CAP), -1, dtype="<i8")
    for k, code in enumerate(CODES):
        with decoder.stream(row.prompt_ids, code, STOPS, CAP) as stream:
            finished = False
            for step, event in enumerate(stream):
                token = event.token_id
                _check(
                    not finished and step < CAP and type(event.index) is int and event.index == step
                    and type(token) is int and 0 <= token < VOCAB,
                    "unexpected token or index",
                )
                stop = token in STOPS
                reason = "stop" if stop else "length" if step + 1 == CAP else None
                _check(event.is_stop is stop and event.finish_reason == reason, "event termination")
                generated[k, step] = token
                finished = reason is not None
            _check(finished, "incomplete decode")
    payload = scores.astype("<f8", copy=False).tobytes() + generated.tobytes()
    _parse(payload)
    return payload


def _publish(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    _check(path.parent.resolve() == path.parent, "linked destination")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


@contextmanager
def _exclusive():
    ROOT.mkdir(parents=True, exist_ok=True)
    _check(ROOT.resolve() == ROOT, "linked output")
    lockfile = ROOT / ".lock"
    _check(not lockfile.is_symlink(), "linked lock")
    with lockfile.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check(not RESULT.exists() and not RESULT.is_symlink(), "aggregate frozen")
        yield


def _session(plan, create=False):
    path = ROOT / "session.bin"
    if create and not path.exists():
        _check(not any((ROOT / k).exists() for k in ("capture", "replay")), "lost session")
        _publish(path, plan + os.urandom(32))
    raw = _bytes(path, 64)
    _check(raw[:32] == plan, "plan changed after session start")
    return raw[32:]


def _sign(key, raw):
    return raw + hmac.digest(key, raw, "sha256")


def _verified(key, path, size):
    data = _bytes(path, size + 32)
    raw = data[:-32]
    _check(hmac.compare_digest(data, _sign(key, raw)), "record authentication")
    return raw


@dataclass(frozen=True, repr=False)
class Record:
    number: int
    pid: int
    runtime: bytes
    inputs: bytes
    data: bytes
    chain: bytes


def _stage(original):
    if original is None:
        return ROOT / "capture", tuple(range(GROUPS)), bytes(32)
    return ROOT / "replay", REPLAY, original[-1].chain


def _read(plan, key, original=None):
    directory, order, chain = _stage(original)
    records = []
    if not directory.exists() and not directory.is_symlink():
        return records
    _check(directory.is_dir() and directory.resolve() == directory, "linked stage")
    files = set()
    with os.scandir(directory) as entries:
        for count, entry in enumerate(entries):
            _check(count < 2 * len(order) + 2, "excess files")
            if not entry.name.startswith(".pending-"):
                files.add(entry.name)
    names = {f"{i:03}.{ext}" for i in order[:len(files) // 2] for ext in ("req", "bin")}
    _check(files == names, "missing, extra or interrupted reservation, preserve first attempt")
    for i in order[:len(files) // 2]:
        header = _verified(key, directory / f"{i:03}.req", HEADER.size)
        stage, pos, number, pid, lock, runtime, inputs, previous = HEADER.unpack(header)
        _check(
            stage == int(original is not None) and pos == i and number > 0 and pid > 0
            and lock == plan and previous == chain
            and (not records or (number > records[-1].number and runtime == records[-1].runtime)),
            "changed order, runtime or chain",
        )
        raw = _verified(key, directory / f"{i:03}.bin", HEADER.size + PAYLOAD)
        _check(raw.startswith(header), "reservation mismatch")
        data = raw[HEADER.size:]
        _parse(data)
        if original is not None:
            first = original[i]
            _check(
                all(pid != r.pid for r in original)
                and (number, runtime, inputs) == (first.number, first.runtime, first.inputs)
                and first.data == data,
                "fresh-process replay mismatch",
            )
        chain = _sha(raw)
        records.append(Record(number, pid, runtime, inputs, data, chain))
    return records


def _complete(plan, key, original=None, *, publish=False):
    directory, order, _ = _stage(original)
    rows = _read(plan, key, original)
    _check(len(rows) == len(order), "incomplete stage")
    seal = directory.with_suffix(".seal")
    expected = plan + rows[-1].chain
    if publish and not seal.exists():
        _publish(seal, _sign(key, expected))
    _check(_verified(key, seal, len(expected)) == expected, "stage seal")
    return rows


def _append(decoder, rows, plan, key, runtime, original, current, end, until):
    directory, order, chain = _stage(original)
    for i, seen in zip(order[:len(current)], current, strict=True):
        _check(seen.inputs == _row_id(rows[i]) and seen.number == rows[i].number, "input drift")
        chain = seen.chain
    pid = getpid()
    for i in order[len(current):end]:
        if time.time() >= until:
            break
        row = rows[i]
        inputs = _row_id(row)
        if original is not None:
            _check(
                inputs == original[i].inputs and row.number == original[i].number,
                "changed replay input",
            )
        header = HEADER.pack(
            int(original is not None), i, row.number, pid, plan, runtime, inputs, chain
        )
        _publish(directory / f"{i:03}.req", _sign(key, header))
        data = _measure(decoder, row)
        raw = header + data
        _publish(directory / f"{i:03}.bin", _sign(key, raw))
        if original is not None:
            _check(original[i].data == data, "fresh-process replay mismatch")
        chain = _sha(raw)
        current.append(Record(row.number, pid, runtime, inputs, data, chain))
        print(directory.name, len(current), len(order), flush=True)


def _with_model(groups, plan, key, runtime, original, current, end, until):
    from inkling_duplex import tone_mlx
    from scripts import v6_tone_generate as greedy
    from scripts import v6_tone_reply as reply
    from scripts import v6_tone_teacher as teacher

    _check(
        tone_mlx.LABELS == LABELS[:-1] and teacher.PROJECTION_ROWS == 16
        and greedy.MAX_TOKENS == CAP and greedy.MAX_PROMPT == 224,
        "tone layout",
    )
    if time.time() >= until:
        return
    decoder, render, vocab, stops, system, digest = reply.language()
    _check(
        isinstance(decoder, greedy.ToneGenerator) and decoder.vocab == VOCAB
        and decoder._head is not None,
        "missing contextual decoder",
    )
    rows = _pack(groups, render, vocab, stops, system, digest)
    _append(decoder, rows, plan, key, runtime, original, current, end, until)


def _extract(plan, key, original, current, end, until):
    runtime = _runtime()
    if original is not None:
        _check(all(r.pid != getpid() for r in original), "new process required for replay")
    _check(all(r.runtime == runtime for r in (original or current)), "runtime drift")
    groups = _source()
    if time.time() < until:
        from scripts import v6_reply_stream as stream

        with stream.lease("mlx"):
            _with_model(groups, plan, key, runtime, original, current, end, until)


def _work(replay, limit, until):
    _check(limit is None or type(limit) is int and limit > 0, "invalid limit")
    _check(
        until is None or type(until) in (float, int) and math.isfinite(until) and until > 0,
        "invalid Unix deadline",
    )
    until = math.inf if until is None else until
    plan = _pins()
    with _exclusive():
        key = _session(plan, create=not replay)
        original = _complete(plan, key) if replay else None
        directory, order, _ = _stage(original)
        current = _read(plan, key, original)
        start = len(current)
        end = len(order) if limit is None else min(start + limit, len(order))
        seal = directory.with_suffix(".seal")
        if seal.exists() or seal.is_symlink():
            _complete(plan, key, original)
        elif start < end and time.time() < until:
            _extract(plan, key, original, current, end, until)
            _check(_read(plan, key, original) == current, "checkpoint readback")
        complete = len(current) == len(order)
        if complete:
            _complete(plan, key, original, publish=True)
        return {
            "stage": directory.name, "completed": len(current), "new": len(current) - start,
            "total": len(order), "complete": complete,
            "sha256": current[-1].chain.hex() if current else None,
        }


def capture(*, limit=None, until=None):
    return _work(False, limit, until)


def replay(*, limit=None, until=None):
    return _work(True, limit, until)


def _panel():
    plan = _pins()
    key = _session(plan)
    captured = _complete(plan, key)
    checked = _complete(plan, key, captured)
    numbers = np.array([r.number for r in captured], dtype=np.int64)
    blocks = [_parse(r.data) for r in captured]
    scores = np.stack([x for x, _ in blocks])
    generated = np.stack([y for _, y in blocks])
    lengths = (generated >= 0).sum(-1)
    terminal = np.isin(generated, STOPS)
    report = {
        "schema": 1,
        "study": "aeq_reply",
        "plan_sha256": plan.hex(),
        "language_sha256": LANGUAGE,
        "runtime_sha256": captured[0].runtime.hex(),
        "numbers_sha256": _sha(_compact(numbers.tolist())).hex(),
        "capture_sha256": captured[-1].chain.hex(),
        "replay_sha256": checked[-1].chain.hex(),
        "scores_sha256": _sha(scores.tobytes()).hex(),
        "generated_sha256": _sha(generated.tobytes()).hex(),
        "prompts": len(captured),
        "replayed": len(checked),
        "teacher_scores": scores.size,
        "generations": lengths.size,
        "tokens_including_stop": int(lengths.sum()),
        "stopped": int(terminal.sum()),
        "first_token_stop": int(terminal[:, :, 0].sum()),
        "cap": CAP,
        "at_cap": int((lengths == CAP).sum()),
        "stop_at_cap": int(terminal[:, :, -1].sum()),
        "cap_without_stop": int((~terminal.any(-1)).sum()),
    }
    return report, (scores, generated, numbers, LABELS, STOPS)


def freeze():
    with _exclusive():
        report, _ = _panel()
        _publish(RESULT, _pretty(report))
        return {"frozen": True, "sha256": _sha(_bytes(RESULT)).hex()}


def load(expected_sha256=None):
    raw = _bytes(RESULT)
    _check(expected_sha256 is None or _sha(raw).hex() == expected_sha256, "aggregate digest")
    report, panel = _panel()
    _check(raw == _pretty(report), "aggregate drift")
    return panel


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for fn in (capture, replay, freeze):
        command = sub.add_parser(fn.__name__)
        command.set_defaults(run=fn)
        if fn is not freeze:
            command.add_argument("--limit", type=int)
            command.add_argument("--until", type=float)
    options = vars(parser.parse_args(argv))
    options.pop("command")
    run = options.pop("run")
    print(_compact(run(**options)).decode(), flush=True)


if __name__ == "__main__":
    main()
