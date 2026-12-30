from __future__ import annotations

import json
import os
import struct
import sys
from time import perf_counter_ns as now
from types import SimpleNamespace

from scripts.decode_d58.policy import STOPS, VOCAB
from scripts.decode_d58.score import PROMPT, TOTAL, numbers
from scripts.reasoning_audio_repair.common import check_id, encoded, pin, require, sha, write_once
from scripts.reasoning_audio_repair.weight_header import unique

from .contract import HANDOFF, ROOT, prior, protocol, raw


def pack(ids):
    require(all(type(x) is int and 0 <= x < VOCAB for x in ids), "invalid token")
    return struct.pack(f"<{len(ids)}q", *ids)


def digest_ids(ids):
    return sha(pack(ids))


def unpack(payload, expected):
    require(len(payload) == PROMPT * 8 and type(expected["prompt_tokens"]) is int and expected["prompt_tokens"] == PROMPT
            and type(expected["code"]) is int and expected["code"] == 2
            and sha(payload) == expected["prompt_sha256"], "sealed prompt")
    ids = list(struct.unpack("<44q", payload))
    require(pack(ids) == payload, "prompt extent")
    return ids


def approve(text, ids, code, expected):
    require(sha(text.encode()) == expected["asr_sha256"] and type(code) is int
            and code == expected["code"] == 2, "changed input")
    payload = pack(ids)
    require(unpack(payload, expected) == list(ids), "prompt handoff")
    return payload


def check_tokens(ids, expected):
    require(len(ids) == TOTAL == expected["generated_count"] and digest_ids(ids) == expected["token_sha256"]
            and ids[-1] in STOPS and all(t < min(STOPS) for t in ids[:-1]), "changed emitted sequence")


def signature():
    auth = protocol()["authority"]
    result = prior.baseline()
    path = ROOT / "out/decode/d46/a1/model.json"
    payload = raw(path, 1 << 20)
    require(sha(payload) == auth["table_receipt_sha256"] == result["table_receipt_sha256"], "D46 receipt")
    receipt = json.loads(payload, object_pairs_hook=unique)
    expected = receipt["signature"]
    require(receipt["study"] == "D46" and receipt["status"] == "matched" and receipt["arm"] == "reference"
            and receipt["index"] == 0 and pin(expected) == auth["signature_sha256"] == result["signature_sha256"]
            and expected["eligible"] is True and len(expected["sentence_sha256"]) == 4
            and encoded({k: expected[k] for k in auth["input"]}) == encoded(auth["input"]), "D56 identity")
    check_id(expected["asr_sha256"])
    return expected


def identity(expected):
    keys = ("prompt_sha256", "prompt_tokens", "code", "token_sha256", "generated_count", "text_sha256",
            "sentence_sha256", "eligible")
    return pin({key: expected[key] for key in keys} | {"repeated_trigrams": 0})


def handoff(expected):
    payload = raw(HANDOFF, 352)
    stat = HANDOFF.stat()
    require(stat.st_nlink == 1 and stat.st_uid == os.getuid() and stat.st_mode & 0o077 == 0, "private handoff")
    return unpack(payload, expected)


def extraction(receipt):
    expected = signature()
    proof = receipt["extraction"]
    require(proof["signature_sha256"] == pin(expected)
            and proof["asr_sha256"] == expected["asr_sha256"]
            and proof["prompt_sha256"] == expected["prompt_sha256"]
            and proof["input_sha256"] == expected["input_pcm_sha256"]
            and proof["code"] == expected["code"] and proof["blocks"] == 63
            and proof["samples"] == 79680 and proof["closed"] is True
            and proof["language_loads"] == proof["audio_jobs"] == 0, "extraction identity")
    numbers((proof[key] for key in ("input_ns", "asr_setup_ns", "recognition_ns", "close_ns", "tokenization_ns")), 1)
    return handoff(expected)


def recognize(pcm, runtime, report):
    from scripts import v6_audio_call as call
    from scripts import v6_tone_reply as tone

    options = call.streams(SimpleNamespace(asr="stream"), runtime)
    with call.calls.speech_environment():
        from decode_live_asr_assets import verify
        from decode_live_asr_gamma.pipeline import StreamingASR

        verify()
        bundle = options["bundle"]
        names = [bundle / "readout.pt", bundle / "ticks.onnx", options["head_path"]]
        call.calls.verify({name: runtime["assets"][str(name)] for name in names})
        start = now()
        backend = StreamingASR.load(**options)
        report["asr_setup_ns"] = now() - start
        try:
            start = now()
            turn, info = tone.recognize(backend, pcm)
            report.update(blocks=info["blocks"], recognition_ns=now() - start)
        finally:
            start = now()
            backend.close()
            require(backend.active is backend.decoder is backend.runtime is backend.head is None, "ASR retained")
            report.update(closed=True, close_ns=now() - start)
    return turn.text


def extract(report):
    import numpy as np
    import torch

    from scripts import decode_d47, v6_call
    from scripts import v6_reply_data as assets
    from scripts import v6_tone_data as data
    from scripts.decode_d45_delivery import prompt_for

    torch.set_num_threads(1)
    expected = signature()
    frozen = prior.baseline()
    record = raw(v6_call.RUNTIME)
    require(sha(record) == frozen["runtime_sha256"] and not HANDOFF.exists(), "ASR runtime")
    details = report["extraction"] = dict(language_loads=0, audio_jobs=0, signature_sha256=pin(expected))
    path = ROOT / protocol()["extract"]["file"]
    start = now()
    require(path.resolve(strict=True) == path, "input path")
    pcm = np.frombuffer(decode_d47.input_bytes(path), dtype="<f4").copy()
    details.update(input_ns=now() - start, samples=len(pcm), input_sha256=sha(pcm))
    require(details["input_sha256"] == expected["input_pcm_sha256"]
            and details["samples"] == expected["input_samples"], "recording identity")
    text = recognize(pcm, json.loads(record, object_pairs_hook=unique), details)
    details.update(asr_sha256=sha(text.encode()))
    require(details["blocks"] == 63 and details["asr_sha256"] == expected["asr_sha256"], "ASR drift")
    start = now()
    render, _, stops = assets.tokenizer()
    require(tuple(stops) == STOPS, "tokenizer")
    ids, code = prompt_for(render, data.census.CFG["system"], text, expected, expected)
    payload = approve(text, ids, code, expected)
    details.update(tokenization_ns=now() - start, code=code, prompt_sha256=sha(payload))
    require("mlx.core" not in sys.modules, "unexpected Metal import")
    write_once(HANDOFF, payload)
    require(extraction(report) == list(ids), "prompt readback")
