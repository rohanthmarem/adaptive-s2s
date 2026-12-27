from __future__ import annotations

import math
from collections import Counter

from reasoning_direct_store import RULES, committed, digest, execution, file_hash, implementation, read, require, save

LIMIT_S = 16.0
CAP = 192
COUNTS = {"generated", "private_count", "private_blocks", "speech_count"}
CLOCKS = {"prime_s", "prefill_s", "total_s"}
DECODED = {"ok", "malformed", "capped", "invalid_text"}
ABSENT = {"empty", "reserved_marker", "too_long", "too_short"}


def validate_result(result, request):
    require(
        set(result) == {"index", "status", "text", *COUNTS, *CLOCKS}
        and type(result["index"]) is int and result["index"] == request["index"]
        and result["status"] in DECODED and isinstance(result["text"], str),
        "Wrong native result or unexpected output field",
    )
    require(all(type(result[k]) is int and 0 <= result[k] <= CAP for k in COUNTS)
            and all(type(result[k]) in (float, int) and math.isfinite(result[k]) and result[k] > 0 for k in CLOCKS)
            and result["prime_s"] + result["prefill_s"] < result["total_s"] <= LIMIT_S, "Invalid decoder clock")
    n = result["generated"]
    private, blocks, speech = result["private_count"], result["private_blocks"], result["speech_count"]
    text = result["text"]
    direct = request["mode"] == "direct"
    require(1 <= n <= CAP and (result["status"] != "capped" or n == CAP)
            and (not direct or not blocks) and (blocks or not private)
            and speech + private + 2 * blocks <= n, "Inconsistent decoder accounting")
    if result["status"] == "ok":
        overhead = 1 if direct else 3 + 3 * blocks
        require(n == speech + private + overhead and speech > 0 and text.strip()
                and "<|" not in text and "|>" not in text
                and all(c in "\n\r\t" or c.isprintable() or c.isspace() for c in text),
                "Incomplete or unsafe visible answer")
    else:
        require(not text, "Invalid output must be suppressed")


def validate_receipt(payload, request):
    require(set(payload) == {"status", "wall_s", "result"}, "Unexpected receipt fields")
    status, elapsed, result = payload["status"], payload["wall_s"], payload["result"]
    if request["status"] != "ready":
        require(status in ABSENT and status == request["status"] and elapsed == 0 and result is None,
                "Unavailable request reached decoder")
    elif status == "interrupted":
        require(result is None and elapsed is None, "Uncertain interrupted record")
    elif status == "timeout":
        require(result is None and elapsed == LIMIT_S, "Invalid timeout receipt")
    else:
        require(type(elapsed) in (int, float) and 0 < elapsed <= LIMIT_S and result["status"] == status,
                "Invalid wall clock or mismatched status")
        validate_result(result, request)
        require(result["total_s"] <= elapsed + 0.002, "Decoder clock exceeds dispatch interval")


def context(study, phase):
    study.admit(phase)
    parents = (phase + "_plan", "dev_prefix") if phase == "dev" else (phase + "_plan",)
    for name in parents:
        committed(study.public(name))
        study.report(name)
    rules = execution()["native"]
    require(rules["request_deadline_s"] == LIMIT_S and rules["cap_including_generated_markers"] == CAP,
            "Native caps drifted")
    return parents, digest({
        "phase": phase, "rules": file_hash(RULES), "locks": [file_hash(study.public(k)) for k in parents],
        "code": implementation("native", "records"),
    })


class Journal:
    def __init__(self, folder, context_id, rows):
        self.folder, self.context_id, self.rows = folder, context_id, rows
        require(all(i == r["index"] for i, r in enumerate(rows))
                and len(rows) == len({r["key"] for r in rows}), "Invalid request sequence")

    def paths(self, i):
        return self.folder / f"{i:04d}.start", self.folder / f"{i:04d}.json"

    def identity(self, i):
        return {"context": self.context_id, "index": i, "request_sha256": digest(self.rows[i])}

    def start(self, i):
        marker, path = self.paths(i)
        require(not marker.exists() and not path.exists(), "Attempt already started")
        save(marker, self.identity(i))

    def finish(self, i, status, elapsed, result=None):
        marker, path = self.paths(i)
        identity = self.identity(i)
        require(read(marker) == identity and not path.exists(), "Stale attempt")
        payload = {"status": status, "wall_s": elapsed, "result": result}
        validate_receipt(payload, self.rows[i])
        body = {"identity": identity, "payload": payload}
        save(path, body | {"sha256": digest(body)})

    def replay(self, *, recover=False):
        present = set(self.folder.glob("*.start")) | set(self.folder.glob("*.json"))
        done = []
        for i, row in enumerate(self.rows):
            marker, path = self.paths(i)
            if marker not in present:
                break
            present.remove(marker)
            expected = self.identity(i)
            require(read(marker) == expected, "Stale or reordered start marker")
            if path not in present:
                require(recover and not present, "Partial, nonterminal or missing completion")
                self.finish(i, "interrupted", None)
            else:
                present.remove(path)
            entry = read(path)
            checksum = entry.pop("sha256")
            require(set(entry) == {"identity", "payload"} and entry["identity"] == expected
                    and digest(entry) == checksum, "Receipt identity or hash mismatch")
            validate_receipt(entry["payload"], row)
            done.append(entry["payload"])
        require(not present, "Unmatched, missing or duplicate output records")
        return done


def activation(rows):
    native = [r for r in rows if r["view"] == "raw" and r["arm"] == "native"]
    success = [r for r in native if r["status"] == "ok"]
    private = sum(r["result"]["private_count"] > 0 for r in success)
    failures = len(native) - len(success)
    return {
        "scheduled": len(native), "complete_private": private, "failures": failures,
        "passed": len(native) == 8 and private >= 2 and failures <= 2,
    }


def predictions(study, phase):
    parents, identity = context(study, phase)
    rows = study.load(phase + "_plan", (phase + "_asr",))
    done = Journal(study.root / phase / "rows", identity, rows).replay()
    require(len(rows) == len(done) and rows, "Cannot seal a partial run")
    outputs = [
        {k: row[k] for k in ("index", "key", "clip", "view", "arm", "length")} | receipt
        for row, receipt in zip(rows, done, strict=True)
    ]
    summary = {"context": identity, "attempts": len(outputs), "status": Counter(r["status"] for r in outputs)}
    if phase == "dev":
        summary["activation"] = activation(outputs)
    study.seal(phase + "_predictions", outputs, summary, parents)
    print(summary)
