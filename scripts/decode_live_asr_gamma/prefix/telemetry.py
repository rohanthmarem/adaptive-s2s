from __future__ import annotations

import ctypes
import hashlib
import json

MODES = {"shadow": 1, "native": 2, "compact": 3}
COUNTS = (
    "epoch reset final before frames emitted invalidated stale decoded full draft accepted replayed cropped "
    "unsupported bad_shape identified compared key_exact value_exact prediction_exact logits_exact token_count "
    "decode_errors"
).split()
ERRORS = ("key_error", "value_error", "logit_error")
CLOCKS = ("decode", "verification", "replay", "shadow_copy", "shadow_compare")
NUMBER = ctypes.c_uint64


class Time(ctypes.Structure):
    _fields_ = [("wall", NUMBER), ("cpu", NUMBER)]


class Row(ctypes.Structure):
    _fields_ = [
        *((key, NUMBER) for key in COUNTS),
        *((key, ctypes.c_double) for key in ERRORS),
        *((key, Time) for key in CLOCKS),
        ("bits", NUMBER * 16), ("count", NUMBER), ("first", NUMBER), ("token_ids", NUMBER * 1024),
    ]

    def export(self):
        data = {key: getattr(self, key) for key in (*COUNTS, *ERRORS)}
        for key in CLOCKS:
            t = getattr(self, key)
            data[key] = {"wall": t.wall, "cpu": t.cpu}
        changed = [64 * i + j for i, mask in enumerate(self.bits) if mask for j in range(64) if mask & (1 << j)]
        if (
            self.draft > 1024 or self.token_count > 1024 or len(changed) != self.count
            or any(p >= self.draft for p in changed) or self.first != self.accepted
            or self.first != (changed[0] if changed else self.draft)
        ):
            raise ValueError("Inconsistent native prefix measurements")
        data["mismatches"] = changed
        data["tokens"] = hashlib.sha256(bytes(self.token_ids)[:self.token_count * 8]).hexdigest()
        return data


class Probe:
    def __init__(self, lib, arm):
        lib.adaptive_prefix_size.restype = ctypes.c_size_t
        lib.adaptive_prefix_finish.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if lib.adaptive_prefix_size() != ctypes.sizeof(Row) or lib.adaptive_prefix_mode() != MODES[arm]:
            raise ValueError("Unexpected native instrumentation ABI")
        self.rows = (Row * 64)()
        self.lib = lib

    def start(self):
        if self.lib.adaptive_prefix_start() != 0:
            raise RuntimeError("Nested or incomplete pass")

    def finish(self):
        n = self.lib.adaptive_prefix_finish(self.rows, ctypes.sizeof(self.rows))
        if not 0 <= n <= len(self.rows):
            raise RuntimeError("Missing or truncated native measurements")
        return [self.rows[i].export() for i in range(n)]


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def hypothesis(result):
    return signature([
        [
            line.text, line.start_time, line.duration, line.is_complete, line.is_new, line.is_updated,
            line.has_text_changed,
            [(w.word, w.start, w.end, w.confidence) for w in line.words or ()],
        ]
        for line in result.lines
    ])


def measured_record(base, instrumented):
    class Record(base):
        def create_stream(self, *, update_interval):
            if update_interval != 1.0:
                raise ValueError("Unexpected refresh interval")
            stream = super().create_stream(update_interval=update_interval)
            self.updates = []
            probe = Probe(stream._lib, instrumented) if instrumented else None
            invoke = self.native.update_transcription

            def measure(*args, **kwargs):
                if probe:
                    probe.start()
                try:
                    result = invoke(*args, **kwargs)
                finally:
                    events = probe.finish() if probe else []
                self.updates.append({
                    "stopping": self.stopping, "samples": round(stream._stream_time * 16000),
                    "output": hypothesis(result), "lines": len(result.lines), "events": events,
                    "updated": sum(bool(line.is_updated) for line in result.lines),
                })
                return result

            def update(*args, **kwargs):
                try:
                    return measure(*args, **kwargs)
                except Exception:
                    self.trace_failure = True
                    raise

            self.native.update_transcription = update
            return stream

        def receipt(self, audio, trace):
            capture = super().receipt(audio, trace)
            updates = getattr(self, "updates", [])
            complete = (
                not getattr(self, "trace_failure", False)
                and [x["stopping"] for x in updates] == [final for final, _ in self.passes]
            )
            return capture | {"updates": updates, "complete_trace": complete, "capture_first": self.first}

    return Record
