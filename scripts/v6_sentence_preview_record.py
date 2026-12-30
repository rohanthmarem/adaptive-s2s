from __future__ import annotations

import hashlib
import json
import math
import os
import re
from importlib.metadata import version
from time import perf_counter_ns


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def voice_runtime():
    import onnxruntime

    require(onnxruntime.__version__ == "1.32.0" and version("kokoro-onnx") == "0.6.1"
            and os.environ.get("ONNX_PROVIDER") == "CPUExecutionProvider", "Unregistered D39 voice runtime")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value, *, line=False):
    return (json.dumps(value, sort_keys=True, indent=None if line else 2, allow_nan=False) + "\n").encode()


def write(path, value):
    with path.open("xb") as stream:
        stream.write(encode(value))


def read(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    require(raw == encode(data), f"Noncanonical {path.name}")
    return data


def integer(n, minimum=0):
    return type(n) is int and n >= minimum


def digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "Unexpected D39 receipt fields")


def numbers(obj, names, minimum=0):
    require(all(integer(obj[key], minimum) for key in names.split()), "Invalid D39 counters")


def intervals(spans):
    require(
        type(spans) is list and all(
            type(span) is list and len(span) == 2 and all(integer(n) for n in span) for span in spans
        ), "Invalid D39 clock intervals",
    )


def check_audio(audio, work):
    fields(audio, "segments pcm frames leading_zeros nonzero peak rms release_ns first_nonzero_ready_ns "
                  "projected_first_nonzero_ns projected_stall_ns")
    numbers(audio, "frames nonzero first_nonzero_ready_ns projected_first_nonzero_ns", 1)
    numbers(audio, "leading_zeros projected_stall_ns")
    require(digest(audio["pcm"]) and all(integer(t) for t in audio["release_ns"]), "Invalid PCM receipt")
    peak, rms = audio["peak"], audio["rms"]
    require(
        type(peak) is float and type(rms) is float and math.isfinite(peak) and 0 < rms <= peak,
        "Invalid PCM amplitude",
    )
    parts = audio["segments"]
    for part in parts:
        fields(part, "text words frames pcm leading_zeros")
        numbers(part, "words frames", 1)
        numbers(part, "leading_zeros")
        require(digest(part["text"]) and digest(part["pcm"]), "Invalid segment digest")
    chunks = [audio["frames"]]
    if len(work) > 1:
        chunks = [p["frames"] + (4320 if i + 1 < len(parts) else 0) for i, p in enumerate(parts)]
        require(all(
            w["creates"] == 1 and w["generated_frames"] == p["frames"]
            for w, p in zip(work, parts, strict=True)
        ), "Invalid split synthesis")
    ready = audio["release_ns"][0]
    stalled = 0
    for frames, release in zip(chunks, audio["release_ns"], strict=True):
        stalled += max(0, release - ready)
        ready = max(ready, release) + frames * 10**9 // 24000
    require(stalled == audio["projected_stall_ns"], "Changed projected stall")


def check_trial(row, expected):
    from scripts.v6_sentence_preview import _validate

    fields(row, "row code mode status native_status prompt tokens generated terminal text repeats first_repeat_at "
                "offer_after decision_ns wall_ns cpu_ns steps_ns decoder_step_ns first_id_ns work audio")
    numbers(row, "row code repeats cpu_ns")
    numbers(row, "generated decision_ns wall_ns decoder_step_ns first_id_ns", 1)
    require((row["row"], row["code"], row["mode"]) == expected, "Changed D39 request order")
    require(digest(row["prompt"]) and digest(row["tokens"]), "Missing request fingerprint")
    intervals(row["steps_ns"])
    for w in row["work"]:
        fields(w, "preview released issued_ns calls_ns start_ns end_ns discard_ns wall_ns thread_cpu_ns "
                  "creates create_ns generated_frames decoder_overlap_ns")
        numbers(w, "issued_ns wall_ns thread_cpu_ns creates create_ns generated_frames decoder_overlap_ns")
        intervals(w["calls_ns"])
        require(type(w["preview"]) is bool and type(w["released"]) is bool, "Invalid synthesis status")
        for key in ("start_ns", "end_ns", "discard_ns"):
            require(w[key] is None or integer(w[key]), "Invalid synthesis timestamp")
    _validate(row)
    finish, status, original = row["terminal"], row["status"], row["native_status"]
    repeat, offer, count = row["first_repeat_at"], row["offer_after"], row["generated"]
    require(
        (repeat is None and row["repeats"] == 0)
        or (integer(repeat, 4) and 0 < row["repeats"] <= count - repeat + int(finish != "stop")),
        "Invalid repeat accounting",
    )
    require(offer is None or (integer(offer, 1) and (repeat is None or offer < repeat)), "Invalid offer")
    if original == "candidate":
        require(digest(row["text"]) and finish == "stop" and (
            status == "incomplete" or status == "repeated_trigram" and repeat is not None
            or repeat is None and (status in {"accepted", "empty"} or status == "changed_head" and offer is not None)
        ), "Changed final decision")
    else:
        require(row["text"] is None and original == status and (
            status == "incomplete" and finish == "length"
            or status == "blocked" and (finish in {"stop", "length"} or finish is None and count < 192)
        ), "Invalid native refusal")
    if row["audio"] is not None:
        check_audio(row["audio"], row["work"])


class Journal:
    def __init__(self, folder, start, budget_s):
        self.path = folder / "requests.jsonl"
        self.start = start
        self.deadline = start + budget_s * 10**9
        self.guards = 0
        self.count = 0
        self.last = start
        with self.path.open("xb"):
            pass

    def guard(self):
        self.guards += 1
        if perf_counter_ns() >= self.deadline:
            raise TimeoutError("D39 time budget exhausted")

    def emit(self, row):
        from scripts.v6_sentence_preview import SCHEDULE

        end = perf_counter_ns()
        with self.path.open("ab") as stream:
            stream.write(encode({"end_ns": end - self.start, "trial": row}, line=True))
            stream.flush()
            os.fsync(stream.fileno())
        if row["status"] != "error":
            require(self.count < len(SCHEDULE) and row["wall_ns"] <= end - self.last, "Unexpected D39 request")
            check_trial(row, SCHEDULE[self.count])
        self.count += 1
        self.last = end

    def finish(self, source, resources, result):
        rows = result.pop("rows")
        record = {
            "source": source, "journal": sha(self.path), "requests": self.count, "guards": self.guards,
            "resources": resources, "result": result, "elapsed_ns": perf_counter_ns() - self.start,
        }
        require(self.count == len(rows) and perf_counter_ns() < self.deadline, "D39 completion refused")
        require(encode(replay(self.path, record)) == encode(rows), "D39 journal diverged")
        write(self.path.with_name("complete.json"), record)


def replay(path, record):
    from scripts.v6_sentence_preview import SCHEDULE, _report

    fields(record, "source journal requests guards resources result elapsed_ns")
    require(digest(record["source"]) and sha(path) == record["journal"], "Changed D39 receipt")
    numbers(record, "requests guards elapsed_ns", 1)
    result = record["result"]
    fields(result, "study device scope p40 checkpoint backbone inputs voice kokoro packages sample_rate gap cap "
                   "stops setup_ns warm_ns panel_ns timing_evidence origin summary")
    numbers(result, "setup_ns warm_ns panel_ns", 1)
    lines = path.read_bytes().splitlines(keepends=True)
    require(len(lines) == len(SCHEDULE) == record["requests"] == 36, "Missing or extra D39 request")
    finish = result["setup_ns"] + result["warm_ns"]
    rows = []
    for raw, expected in zip(lines, SCHEDULE, strict=True):
        entry = json.loads(raw)
        fields(entry, "end_ns trial")
        row, end = entry["trial"], entry["end_ns"]
        require(encode(entry, line=True) == raw and integer(end, 1), "Invalid event framing")
        check_trial(row, expected)
        require(finish + row["wall_ns"] <= end <= record["elapsed_ns"], "Request clock overlap")
        finish = end
        rows.append(row)
    require(
        result["warm_ns"] + sum(r["wall_ns"] for r in rows) <= result["panel_ns"]
        and result["setup_ns"] + result["panel_ns"] <= record["elapsed_ns"]
        and encode(_report(rows)) == encode(result["summary"]), "Unreproducible D39 result",
    )
    return rows


def compact(rows):
    from scripts.v6_sentence_preview import _cost

    def metrics(row):
        fields = ("row", "code", "mode", "status", "terminal", "generated", "first_id_ns", "decision_ns",
                  "wall_ns", "cpu_ns", "offer_after", "first_repeat_at", "decoder_step_ns")
        return {k: row[k] for k in fields} | {
            "first_nonzero_ready_ns": (row["audio"] or {}).get("first_nonzero_ready_ns"),
            "overlap_ns": sum(w["decoder_overlap_ns"] for w in row["work"]),
            "trial_sha256": hashlib.sha256(encode(row)).hexdigest(),
        }

    return {
        "attempts": [metrics(r) for r in rows],
        "first_decoder_request": _cost(rows[:1]),
        "subsequent_requests": _cost(rows[1:]),
    }
