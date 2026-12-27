import argparse
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import policy_spoken_score as qa
from scripts import v6_spoken_ledger as ledger
from scripts import v6_spoken_panel as panel
from scripts.v6_spoken_panel import PLAN, freeze, source

LIMIT = PLAN["secondary"]["delay_fail_s"]
MAIN = PLAN["primary"]
HEARD = panel.BASE / "retranscribed"
HEARD_LOCK = panel.DESIGN.with_name("spoken_audio.json")
REPORT = panel.DESIGN.with_name("spoken_test.json")


def last_ms(probabilities):
    last = -1
    count = 0
    stop = None
    for i, p in enumerate(probabilities, 1):
        if not 0 <= p <= 1:
            raise ValueError("Invalid Silero probability")
        if p >= (0.35 if count and last + 1 == i else 0.5):
            count += 1
            last = i
        if i - last == 19:
            if count >= 4:
                stop = last * 32
            count = 0
    if count >= 4:
        raise ValueError("Missing end of input")
    return stop


def pcm(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 24000 or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Invalid generated audio")
    active = np.flatnonzero(np.abs(audio) > 0.001)
    if not len(active):
        return None, np.empty(0, np.float32)
    lo, hi = int(active[0]), int(active[-1])
    return lo / rate, audio[max(0, lo - rate // 4) : hi + rate // 4 + 1]


def outcome(item, trace, first, prompt, target, all_targets, reheard):
    item = item or {}
    trace = trace or {}
    measure = item.get("measure", {})
    events = trace.get("events", [])
    ends = [event for event in events if event["type"] == "endpoint"]
    interrupted = any(event["type"] == "barge_in" for event in events)
    single = len(ends) == 1 and measure.get("users") == measure.get("replies") == 1
    end_ms = last_ms(item.get("vad", []))
    words = " ".join(t["text"] for t in trace.get("history", []) if t["role"] == "user")
    played = " ".join(item.get("played", [])).strip()
    reference = qa.words(prompt)
    audible = qa.words(played)
    content = qa.score(played, target, all_targets)
    readback = qa.score(reheard, target, all_targets)
    valid = bool(
        single
        and not interrupted
        and measure.get("valid")
        and played
        and first is not None
        and end_ms is not None
        and first >= ends[0]["t"] >= end_ms / 1000
    )
    delay = first - end_ms / 1000 if valid else None
    latency = trace.get("latency", {})
    prompts = [r["prompt"] for r in item.get("streams", [])]
    suffixes = [s for s in measure.get("cue_suffixes", []) if s]
    return {
        "played_first_hit": valid and content["first_hit"],
        "played_anywhere": valid and content["anywhere_hit"],
        "asr_first_hit": valid and readback["first_hit"],
        "both_first_hit": valid and readback["first_hit"] and content["first_hit"],
        "attempt_wrong": valid and content["unmatched_attempt"],
        "abstention": content["abstention"],
        "multiple": content["multiple"],
        "leak": content["leak"],
        "speech": first is not None,
        "valid": valid,
        "error": not bool(item),
        "complete": valid
        and item["audio_complete"]
        and all(x["complete"] for x in item["streams"]),
        "single": single,
        "barge": interrupted,
        "styled": bool(measure.get("styles")),
        "forwarded": any(s in p for s in suffixes for p in prompts),
        "model": bool(prompts),
        "cue": bool(suffixes),
        "asr_calls": latency.get("asr_calls", 0),
        "streaming": latency.get("streaming_asr", {}),
        "input_edits": qa.edit_distance(reference, qa.words(words)),
        "input_words": len(reference),
        "spoken_edits": qa.edit_distance(audible, qa.words(reheard)) if audible else 0,
        "spoken_words": len(audible),
        "pcm_delay_last_vad_s": delay,
        "capped_pcm_s": min(delay, LIMIT) if valid else LIMIT,
        "cpu_seconds": item.get("cpu_seconds"),
        "wall_seconds": item.get("wall_seconds"),
        "audio_after_endpoint_s": first - ends[0]["t"] if valid else None,
        "recognition": source.digest(words),
        "reply": source.digest(played),
    }


def bootstrap(deltas):
    rng = random.Random(MAIN["seed"])
    k = len(deltas)
    n = MAIN["draws"]
    draws = sorted(sum(rng.choices(deltas, k=k)) / k for _ in range(n))
    return [draws[int(n * 0.025)], draws[int(n * 0.975)]]


def timing(rows, left, right):
    pairs = {
        name: {r["key"]: r for r in rows if r["arm"] == name} for name in (left, right)
    }
    a, b = pairs[left], pairs[right]
    if not a or a.keys() != b.keys():
        raise ValueError("Missing recording")
    uncapped = []
    clusters = defaultdict(list)
    for key in sorted(a):
        x, y = a[key], b[key]
        first = x["pcm_delay_last_vad_s"]
        second = y["pcm_delay_last_vad_s"]
        if first is not None and second is not None:
            uncapped.append(first - second)
        clusters[x["row"]].append(x["capped_pcm_s"] - y["capped_pcm_s"])
    if any(len(v) != len(source.REGIONS) for v in clusters.values()):
        raise ValueError("Expected all regional readings per question")
    values = [statistics.mean(v) for v in clusters.values()]
    return {
        "all_n": len(a),
        "joint_n": len(uncapped),
        "median_difference_s": statistics.median(uncapped) if uncapped else None,
        "capped_mean_difference_s": statistics.mean(values),
        "capped_ci95": bootstrap(values),
    }


def stats(rows, metric):
    values = sorted(r[metric] for r in rows if r[metric] is not None)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50": statistics.median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "mean": statistics.mean(values),
    }


def aggregate(rows):
    if not rows:
        raise ValueError("Empty cell")
    result = {"n": len(rows)}
    for k, v in rows[0].items():
        if isinstance(v, bool) or k in (
            "asr_calls",
            "input_edits",
            "input_words",
            "spoken_edits",
            "spoken_words",
        ):
            result[k] = sum(int(r[k]) for r in rows)
    result["input_wer"] = result["input_edits"] / result["input_words"]
    result["spoken_wer"] = (
        result["spoken_edits"] / result["spoken_words"]
        if result["spoken_words"]
        else None
    )
    result["input_exact"] = sum(r["input_edits"] == 0 for r in rows)
    result["streaming"] = dict(sum((Counter(r["streaming"]) for r in rows), Counter()))
    for k in (
        "pcm_delay_last_vad_s",
        "audio_after_endpoint_s",
        "capped_pcm_s",
        "cpu_seconds",
        "wall_seconds",
    ):
        result[k] = stats(rows, k)
    return result


def compare(rows, left, right):
    uncertainty = {"seed": MAIN["seed"], "n": MAIN["draws"]}
    a = {r["key"]: r for r in rows if r["arm"] == left}
    b = {r["key"]: r for r in rows if r["arm"] == right}
    metrics = [MAIN["measure"], "asr_first_hit", "valid", "both_first_hit"]
    return {
        "candidate": left,
        "baseline": right,
        "audio": timing(rows, left, right),
        "same_transcript": sum(a[k]["recognition"] == b[k]["recognition"] for k in a),
        "same_reply": sum(a[k]["reply"] == b[k]["reply"] for k in a),
        **{k: qa.paired(rows, left, right, k, uncertainty) for k in metrics},
    }


def retranscribe(tasks):
    from inkling_duplex.speech import INPUT_RATE, WhisperWordRecognizer, to_rate

    recognizer = WhisperWordRecognizer(model_name="base.en", align_ctc=False)
    prior = {}
    for job in tasks:
        files = ledger.Files(ledger.OUTPUT, job)
        record = source.read(files.record)
        valid = "result" in record
        checksum = record["files"].get("trace.wav") if valid else None
        path = HEARD / f"{job['ordinal']:04d}.json"
        if path.exists():
            text = source.read(path)["text"]
            if checksum in prior and prior[checksum] != text:
                raise ValueError("Inconsistent transcription of identical audio")
        elif valid and checksum not in prior:
            _, x = pcm(files.pcm)
            text = (
                recognizer.transcribe(to_rate(x, 24000, INPUT_RATE)) if len(x) else ""
            )
        else:
            text = prior.get(checksum, "")
        if not isinstance(text, str) or (not valid and text):
            raise ValueError("Invalid transcript")
        freeze(path, {"pcm": checksum, "text": text, "job": job["ordinal"]})
        prior[checksum] = text
        if len(prior) % 10 == 0:
            print(job["ordinal"] + 1, len(prior), flush=True)


def audio_seal(tasks):
    receipts = []
    prior = {}
    for job in tasks:
        path = HEARD / f"{job['ordinal']:04d}.json"
        record = source.read(ledger.Files(ledger.OUTPUT, job).record)
        checksum = record["files"].get("trace.wav") if "result" in record else None
        item = source.read(path)
        if (
            set(item) != {"job", "pcm", "text"}
            or not isinstance(item["text"], str)
            or item["job"] != job["ordinal"]
            or ("result" in record and not checksum)
            or (checksum in prior and prior[checksum] != item["text"])
            or item["pcm"] != checksum
            or (not checksum and item["text"])
        ):
            raise ValueError("Misaligned output transcription")
        prior[checksum] = item["text"]
        receipts.append(source.file_hash(path))
    return {
        "trials": source.file_hash(ledger.SEALED),
        "asr": "base.en",
        "files": receipts,
    }


def join(cohort, tasks):
    source_rows = source.metadata()
    labels = qa.targets(cohort["questions"], source_rows, PLAN["selection"]["aliases"])
    inputs = {q["row"]: q for q in cohort["questions"]}
    check = {}
    rows = []
    for job in tasks:
        files = ledger.Files(ledger.OUTPUT, job)
        record = source.read(files.record)
        item = record.get("result")
        key = job["key"]
        row, region = key.split("/")
        index = int(row)
        heard = source.read(HEARD / f"{job['ordinal']:04d}.json")
        log = None
        first = None
        if item is not None:
            log = source.read(files.log)
            first, _ = pcm(files.pcm)
            if item["vad"] != check.setdefault(key, item["vad"]):
                raise ValueError("VAD input timing drift")
        metrics = outcome(
            item,
            log,
            first,
            source_rows[index]["prompt"],
            labels[index],
            labels.values(),
            heard["text"],
        )
        rows.append(
            {
                "key": key,
                "arm": job["arm"],
                "row": index,
                "region": region,
                "reader": inputs[index]["speakers"][region],
                "group": inputs[index]["group"],
                **metrics,
            }
        )
    return rows


def report(rows):
    arms = tuple(PLAN["arms"])
    if len(rows) != len(arms) * sum(PLAN["selection"]["quota"].values()) * len(
        source.REGIONS
    ):
        raise ValueError("Unexpected replay count")

    def summarize(group):
        return {arm: aggregate([r for r in group if r["arm"] == arm]) for arm in arms}

    def breakdown(key):
        labels = sorted({r[key] for r in rows})
        return {
            label: summarize([r for r in rows if r[key] == label]) for label in labels
        }

    return {
        "inventory": {
            "recordings": len({r["key"] for r in rows}),
            "readers": len({r["reader"] for r in rows}),
            "questions": len({r["row"] for r in rows}),
            "arms": len(arms),
            "trials": len(rows),
        },
        "totals": summarize(rows),
        "by_region": breakdown("region"),
        "by_class": breakdown("group"),
        "primary": compare(rows, MAIN["candidate"], MAIN["baseline"]),
        "exploratory": [
            compare(rows, *pair) for pair in PLAN["secondary"]["diagnostic"]
        ],
        "inputs": panel.verify_files(
            [panel.DESIGN, panel.PANEL, ledger.LOCK, ledger.SEALED, HEARD_LOCK]
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("listen", "score", "verify"))
    args = parser.parse_args()
    cohort = panel.verify()
    tasks = ledger.jobs(cohort["recordings"])
    lock = source.read(ledger.LOCK)
    if panel.verify_files(map(Path, lock["files"])) != lock["files"]:
        raise ValueError("Changed scorer or runtime")
    if ledger.seal(ledger.OUTPUT, tasks, source.file_hash(ledger.LOCK)) != source.read(
        ledger.SEALED
    ):
        raise ValueError("Unsealed predictions")
    if args.action == "listen":
        retranscribe(tasks)
        freeze(HEARD_LOCK, audio_seal(tasks))
        print(source.file_hash(HEARD_LOCK))
        return
    if audio_seal(tasks) != source.read(HEARD_LOCK) or panel.build(False) != cohort:
        raise ValueError("Changed selection or replay transcripts")
    result = report(join(cohort, tasks))
    if args.action == "score":
        freeze(REPORT, result)
    if result != source.read(REPORT):
        raise ValueError("Metrics changed")
    print(result["primary"])


if __name__ == "__main__":
    main()
