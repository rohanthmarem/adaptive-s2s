from __future__ import annotations

import argparse
import re

from . import recognition
from .audio_only import read_audio
from .common import CONFIG, Rejected, check_id, checkpoint, encoded, pin, require, sha, show
from .cost import workload
from .measure_asr import local_file, partition
from .pcm import inventory


SEAL = re.compile(rb',"sha256":"([0-9a-f]{64})"}\n\Z')
CLOCKS = re.compile(rb'([1-9][0-9]{0,17}),"engine":"([0-9a-f]{64})","input_ns":([1-9][0-9]{0,17}),'
                    rb'"recognition_ns":([1-9][0-9]{0,17}),"text":')
OPAQUE = re.compile(rb'"(?:[^"\\\x00-\x1f]++|\\(?:["\\bfnrt]|u[0-9a-f]{4}))*+"}')


def envelope(path, kind, protocol, expected=None):
    local_file(path)
    require(path.stat().st_size <= (16 if kind == "asr" else 1) * 1024**2, "oversized_record")
    raw = path.read_bytes()
    match = SEAL.search(raw)
    require(match, "record_footer")
    digest = match[1].decode("ascii")
    require(sha(raw[:match.start()] + b"}") == digest and (expected is None or expected == digest), "broken_seal")
    start = b'{"body":'
    end = b',"kind":' + encoded(kind) + b',"protocol":' + encoded(protocol)
    require(raw.startswith(start) and raw.endswith(end, 0, match.start()), "record_kind")
    return raw[len(start):match.start() - len(end)], sha(raw)


def clocks(data, clip, engine):
    start = b'{"clip":' + encoded(clip) + b',"elapsed_ns":'
    require(data.startswith(start), "clip_assignment")
    match = CLOCKS.match(data, len(start))
    require(match and match[2] == engine.encode("ascii") and OPAQUE.fullmatch(data, match.end()), "cache_record")
    elapsed, prep, decode = (int(match[k]) for k in (1, 3, 4))
    require(prep + decode == elapsed, "clock_sum")
    return prep, decode


def group_times(keys, refs, timings):
    return {"work": workload({k: refs[k] for k in keys}),
            "input_ns": sum(timings[k][0] for k in keys), "recognition_ns": sum(timings[k][1] for k in keys)}


def audit(tasks, prepared_pin, pilot_pin):
    protocol = checkpoint(CONFIG)
    staged, _ = envelope(recognition.recognition_path(True), "asr", protocol, check_id(pilot_pin))
    header, marker, rest = staged.partition(b',"entries":{')
    require(header.startswith(b'{"engine":{') and marker, "pilot_engine")
    engine = sha(header[len(b'{"engine":'):])
    folder = recognition.WORK / "asr" / engine
    require(folder.resolve() == recognition.WORK.resolve() / "asr" / engine and folder.is_dir(), "cache_redirect")
    final = recognition.recognition_path(False)
    require(not final.exists() and not final.is_symlink(), "existing_full_result")
    first = recognition.keys_for(tasks, True)
    more = [k for k in recognition.keys_for(tasks, False) if k not in first]
    coverage = partition(tasks, first, more)
    pilot = recognition.speech_refs(tasks, first)
    ordered = list(recognition.speech_refs(tasks, more))
    refs = recognition.speech_refs(tasks, tasks)
    names = {item.name for item in folder.iterdir()}
    count = len(names) - len(pilot)
    require(0 <= count < len(ordered), "prefix_size")
    partial, pending = ordered[:count], ordered[count:]
    keys = [*pilot, *partial]
    require(names == {digest + ".json" for digest in keys}, "noncontiguous_prefix")
    retained, clocks_by_key, seals = {}, {}, []
    for key in keys:
        path = folder / (check_id(key) + ".json")
        data, seal = envelope(path, "recognized", protocol)
        clocks_by_key[key] = clocks(data, refs[key], engine)
        seals.append([key, seal])
        if key in pilot:
            retained[key] = data
    expected = b",".join(encoded(key) + b":" + retained[key] for key in sorted(pilot))
    require(rest == expected + b'},"pilot":true,"prepared":' + encoded(check_id(prepared_pin)) + b'}', "pilot_changed")
    return {"pin": pin([prepared_pin, pilot_pin, engine, seals]), "coverage": coverage,
            "pilot": group_times(pilot, refs, clocks_by_key), "partial": group_times(partial, refs, clocks_by_key),
            "pending": workload({key: refs[key] for key in pending})}


def inspect(prepared, pilot):
    local_file(recognition.PREPARED)
    tasks = read_audio(recognition.PREPARED, prepared["pin"])
    require(len(tasks) == prepared["tasks"] and all(prepared[k] == v for k, v in inventory(tasks).items()),
            "unexpected_inventory")
    result = audit(tasks, prepared["pin"], pilot["pin"])
    check_prefix(result, pilot)
    return result


def check_prefix(info, pilot):
    from .timing_checks import check_work

    require(set(info) == {"pin", "coverage", "pilot", "partial", "pending"}, "prefix_fields")
    check_id(info["pin"])
    done, todo = pilot["cost"]["work"], pilot["forecast"]["work"]
    first, partial, pending = info["pilot"], info["partial"], info["pending"]
    for group in (first, partial):
        require(set(group) == {"work", "input_ns", "recognition_ns"}
                and all(type(group[k]) is int and group[k] >= 0 for k in ("input_ns", "recognition_ns")),
                "prefix_clocks")
    require(first["work"] == done and first["input_ns"] + first["recognition_ns"] == pilot["asr_ns"],
            "pilot_clock_mismatch")
    for field in ("input_ns", "recognition_ns"):
        require(first[field] == sum(row[field] for row in pilot["cost"]["phase_by_rate"].values()),
                "pilot_phase_mismatch")
    check_work(pending)
    observed = partial["work"]
    if observed["unique"]:
        check_work(observed)
        require(partial["input_ns"] > 0 and partial["recognition_ns"] > 0, "empty_clocks")
    else:
        require(observed == workload({}) and partial["input_ns"] == partial["recognition_ns"] == 0,
                "empty_prefix")
    require(set(observed["rates"]) | set(pending["rates"]) == set(todo["rates"]), "prefix_rates")
    for rate, expected in todo["rates"].items():
        for key in ("turns", "frames", "windows"):
            require(sum(group["rates"].get(rate, {}).get(key, 0) for group in (observed, pending)) == expected[key],
                    "prefix_partition")
    counts = info["coverage"]
    quantities = {"unique_pcm", "shared_pcm", "shared_pcm_frames"}
    require(set(counts) == {"reused", "new", *quantities}
            and all(type(counts[k]) is int and counts[k] >= 0 for k in quantities), "coverage_fields")
    for arm, group, size in (("reused", done, pilot["cost"]["dialogues"]),
                             ("new", todo, pilot["forecast"]["remaining_dialogues"])):
        require(counts[arm] == {"dialogues": size, "clips": group["unique"], "frames": group["frames"]},
                "coverage_join")
    require(0 < counts["unique_pcm"] <= done["unique"] + todo["unique"] - counts["shared_pcm"]
            and counts["shared_pcm"] <= min(done["unique"], todo["unique"])
            and counts["shared_pcm"] <= counts["shared_pcm_frames"] <= min(done["frames"], todo["frames"])
            and (counts["shared_pcm"] == 0) == (counts["shared_pcm_frames"] == 0), "pcm_coverage")


def main():
    from .stages import guard_receipt

    parser = argparse.ArgumentParser()
    for role in ("preparation", "pilot"):
        parser.add_argument("--" + role + "-registry", required=True)
        parser.add_argument("--" + role + "-receipt", required=True)
    args = parser.parse_args()
    prepared = guard_receipt("prepare-history", args.preparation_registry, args.preparation_receipt)
    pilot = guard_receipt("pilot-asr", args.pilot_registry, args.pilot_receipt)
    show(inspect(prepared["report"], pilot["report"]))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        show({"rejected": reason if re.fullmatch("[A-Za-z0-9_]+", reason) else "unclassified"})
        raise SystemExit(1) from None
