import hashlib
import json
import time
import wave
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np
from reasoning_gap_data import (
    EXPERIMENT,
    ROOT,
    SPLITS,
    checked,
    digest,
    fingerprint,
    manifest,
    require,
    sessions,
    validate_manifest,
    write_json,
)
from reasoning_gap_external_data import CONTROL, MODEL, committed
from reasoning_gap_external_metric import distribution
from reasoning_gap_external_store import check_scripts
from reasoning_gap_features import read, read_vad, records_for
from reasoning_gap_smart_live import ARTIFACT, PACKET, RATE, SmartRule, window
from reasoning_gap_trigger import track

CACHE = ROOT / "out/reasoning/gap_smart_ami"
PLAN = EXPERIMENT / "gap_smart_ami_plan.json"
LOCK = EXPERIMENT / "gap_smart_ami_predictions.json"
RESULT = EXPERIMENT / "gap_smart_ami_results.json"
SPEC = json.loads(PLAN.read_bytes())
BATCH = SPEC["inputs"]["checkpoint_candidates"]


def provenance():
    committed(PLAN)
    validate_manifest(SPEC["pins"])
    artifact = committed(ARTIFACT)
    prior = committed(EXPERIMENT / "gap_fusion_predictions.json")
    chosen = prior["folds"]["5"]
    selected = ROOT / "out/reasoning/gap_fusion/models.json"
    if selected.is_file():
        checked(selected, artifact["provenance"]["source_model_file_sha256"])
        require(
            json.loads(selected.read_bytes())["5"]["smart_fit"] == artifact["model"],
            "Different exported Smart weights",
        )
    require(
        artifact["provenance"]["source_model_file_sha256"]
        == prior["cache"]["out/reasoning/gap_fusion/models.json"]
        and artifact["provenance"]["training_sha256"] == chosen["train_sha256"]
        and artifact["provenance"]["source_lock_sha256"]
        == digest(EXPERIMENT / "gap_fusion_predictions.json")
        and artifact["provenance"]["training_count"] == chosen["train_rows"] == 400
        and artifact["provenance"]["smart_checkpoint_sha256"] == CONTROL["smart_sha256"]
        and artifact["model"]["price"] == chosen["choices"]["smart_fit"]
        and artifact["wait_frames"] == SPEC["policy"]["action_frames"]
        and chosen["choices"]["smart_burst_search"] == SPEC["controls"]["burst_search"],
        "Calibration provenance changed",
    )
    files = [
        ROOT / "scripts" / f"reasoning_gap_{k}.py"
        for k in (
            "data",
            "features",
            "trigger",
            "external_data",
            "external_smart",
            "external_store",
            "reference",
            "replay",
            "score",
            "study",
            "match",
            "smart_live",
            "smart_ami",
            "smart_ami_score",
            "smart_ami_guard",
        )
    ]
    files.extend(
        ROOT / "tests" / f"test_reasoning_gap_{k}.py"
        for k in ("smart_live", "smart_ami")
    )
    result = {
        "plan_sha256": digest(PLAN),
        "scripts": manifest(files),
        "smart": CONTROL["smart_sha256"],
        "packages": {
            k: version(k) for k in ("numpy", "onnxruntime", "torch", "transformers")
        },
    }
    check_scripts(result)
    return result


@dataclass(frozen=True, slots=True)
class Source:
    row: object
    vad: str
    pcm: str
    features: str

    def clock(self):
        path = self.row.file("vad", ".npy")
        checked(path, self.vad)
        probabilities = np.load(path, allow_pickle=False)
        require(probabilities.shape == (self.row.count,), "Wrong VAD shape")
        events, limits, _ = track(probabilities.tolist())
        data = read(self.row, self.features, "stops", "limits")
        require(
            data["stops"].tolist() == [e.stop for e in events]
            and data["limits"].tolist() == list(limits),
            "Different trigger clocks",
        )
        return probabilities, events, data


def sources():
    all_rows = sessions(*SPLITS)
    hashes = read_vad(all_rows)
    result = []
    for row, feature in records_for("test"):
        record = json.loads(row.file("vad", ".json").read_bytes())
        require(
            record["frames"] == row.count and record["file"] == hashes[row.meeting],
            "Unexpected VAD stamp",
        )
        result.append(Source(row, record["file"], record["pcm"], feature))
    policy = SPEC["inputs"]
    require(
        len(result) == policy["meetings"]
        and {r.row.split for r in result} == {"test"}
        and len({r.row.team for r in result}) == policy["teams"]
        and sum(r.row.count for r in result) == policy["packets"],
        "AMI population changed",
    )
    return result


def validate_audio(handle, source):
    require(
        handle.getnframes() == source.row.samples
        and handle.getframerate() == RATE
        and handle.getsampwidth() == 2
        and handle.getnchannels() in (1, 2),
        "Unexpected meeting waveform",
    )
    handle.rewind()
    remaining = source.row.count * PACKET
    pcm = hashlib.sha256()
    while remaining:
        count = min(remaining, 262144)
        data = handle.readframes(count)
        require(len(data) == count * handle.getnchannels() * 2, "Truncated meeting")
        pcm.update(data)
        remaining -= count
    require(pcm.hexdigest() == source.pcm, "Different audio under VAD track")
    handle.rewind()


def pcm32(data, channels):
    signal = np.frombuffer(data, dtype="<i2").astype(np.float32)
    if channels == 2:
        signal = signal.reshape(-1, 2).mean(axis=1)
    return signal / np.float32(32768)


def prefix(handle, event):
    start, stop = window(event)
    handle.setpos(start)
    x = pcm32(handle.readframes(stop - start), handle.getnchannels())
    require(len(x) == stop - start, "Truncated Smart prefix")
    return x


def infer(event, x, model, rule):
    begin = time.perf_counter_ns()
    probability = float(model.probability(x)) if np.any(x) else None
    checked_at = time.perf_counter_ns()
    action = rule.wait(probability) if probability is not None else None
    end = time.perf_counter_ns()
    return [
        event.stop,
        *window(event),
        hashlib.sha256(x).hexdigest(),
        probability,
        action,
        checked_at - begin,
        end - checked_at,
    ]


def indices(events):
    for first in range(0, len(events), BATCH):
        yield first, events[first : first + BATCH]


def block_path(cache, source, start):
    return cache / source.row.meeting / f"{start:05d}.json"


def header(run, source, first):
    return [run, source.row.meeting, source.pcm, source.vad, source.features, first]


def recover(path, identity, events, rule):
    payload = json.loads(path.read_bytes())
    records = payload["records"]
    require(
        payload["header"] == identity
        and len(records) == len(events)
        and payload["sha256"] == fingerprint(records),
        "Mismatched checkpoint",
    )
    for event, record in zip(events, records, strict=True):
        stop, left, right, audio, p, wait, elapsed, decision = record
        require(
            (stop, left, right) == (event.stop, *window(event))
            and len(audio) == 64
            and elapsed >= 0
            and decision >= 0
            and (p is None and wait is None or p is not None and rule.wait(p) == wait),
            "Corrupt prefix or deadline",
        )
    return records


def persist(path, identity, records):
    write_json(
        path, {"header": identity, "records": records, "sha256": fingerprint(records)}
    )


def restore(cache, run, source, events, rule):
    records = []
    files = []
    for first, batch in indices(events):
        path = block_path(cache, source, first)
        records.extend(recover(path, header(run, source, first), batch, rule))
        files.append(digest(path))
    return records, files


def duration_summary(values):
    stats = distribution(values)
    stats["total_s"] = sum(values) / 1000
    stats["late_counts"] = {
        str(t): sum(v > t for v in values) for t in (32, 64, 96, 128)
    }
    return stats


def receipts(data, record):
    calls = []
    runtime = []
    decisions = []
    hashes = {}
    for item, events, files in data:
        hashes[item.row.meeting] = {
            "checkpoints": len(files),
            "checkpoint_sha256": fingerprint(files),
            "samples_sha256": item.pcm,
            "events": len(events),
            "decisions_sha256": fingerprint([x[:6] for x in events]),
        }
        for row in events:
            if row[4] is not None:
                calls.append(row[6] / 1e6)
                runtime.append((row[6] + row[7]) / 1e6)
                decisions.append(row[7] / 1e6)
    n = sum(r["events"] for r in hashes.values())
    require(
        n == SPEC["inputs"]["candidates"] and len(hashes) == SPEC["inputs"]["meetings"],
        "Incomplete AMI prediction set",
    )
    return {
        "provenance": record,
        "run": fingerprint(record),
        "meetings": hashes,
        "teams": len({r.row.team for r, _, _ in data}),
        "triggers": n,
        "calls": len(calls),
        "no_audio": n - len(calls),
        "smart_ms": duration_summary(calls),
        "calibration_ms": duration_summary(decisions),
        "combined_ms": duration_summary(runtime),
        "model_inputs": "cached_VAD_and_completed_PCM_only",
    }


def forecast(until):
    record = provenance()
    checked(MODEL, CONTROL["smart_sha256"])
    run = fingerprint(record)
    cache = CACHE / run
    items = sources()
    from reasoning_gap_external_smart import LocalSmart

    model = None
    rule = SmartRule.load()
    started = time.monotonic()
    completed = []
    active = 0
    reused = 0
    for source in items:
        _, events, _ = source.clock()
        with wave.open(str(source.row.audio), "rb") as handle:
            validate_audio(handle, source)
            for first, batch in indices(events):
                path = block_path(cache, source, first)
                identity = header(run, source, first)
                if path.exists():
                    recover(path, identity, batch, rule)
                    reused += len(batch)
                    continue
                if model is None:
                    model = LocalSmart()
                records = []
                for event in batch:
                    if time.time() >= until - 3:
                        print(
                            json.dumps(
                                {
                                    "paused": source.row.meeting,
                                    "resume_from": first,
                                    "reused": reused,
                                    "new": active,
                                }
                            ),
                            flush=True,
                        )
                        return False
                    records.append(infer(event, prefix(handle, event), model, rule))
                persist(path, identity, records)
                active += len(batch)
        records, files = restore(cache, run, source, events, rule)
        completed.append((source, records, files))
        print(
            json.dumps(
                {
                    "meeting": len(completed),
                    "new": active,
                    "reused": reused,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            ),
            flush=True,
        )
    lock = receipts(completed, record)
    write_json(LOCK, lock)
    print(
        json.dumps(
            {
                "lock": digest(LOCK),
                "calls": lock["calls"],
                "combined_ms": lock["combined_ms"],
            }
        ),
        flush=True,
    )
    return True
