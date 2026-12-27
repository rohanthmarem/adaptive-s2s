from __future__ import annotations

from statistics import median

from scripts.synthesis_fast.study import SPLITS, checksum
from scripts.synthesis_fourier.score import read
from scripts.synthesis_fourier_holdout import score as held
from scripts.synthesis_fourier_holdout.study import intersections
from scripts.synthesis_fourier_holdout.timing import tails
from scripts.synthesis_margin import cases, metrics
from scripts.synthesis_margin import score as prior
from scripts.synthesis_margin.render import audio_hash, recognize

from .validate import ARMS, SPEC, schedule, seal, turns


def ledger(root):
    warm, cold, observed, fallback = [], [], {}, []
    for block in schedule():
        repeat, group = block["repeat"], block["group"]
        conditions = [*ARMS, "fallback"] if repeat == 0 else ARMS
        rows = {arm: read(root, prior.block_name(repeat, group, arm)) for arm in conditions}
        for phase, order, target in (("cold", [block["cold"]], cold), ("warm", block["positions"], warm)):
            for position in order:
                trial = {arm: row["cold"] if phase == "cold" else row["warm"][str(position)]
                         for arm, row in rows.items()}
                control = trial["accelerate"]["audit"]
                for arm, item in trial.items():
                    key = arm, group, position
                    audit = item["audit"]
                    if observed.setdefault(key, audit) != audit:
                        raise ValueError("Nonrepeatable integration audio")
                    if any(audit[field] != control[field] for field in ("input_sha256", "engine_speed")):
                        raise ValueError("Altered feed or speed calibration")
                    if phase == "cold":
                        item["timing"].update(prepare_ms=rows[arm]["prepare_ms"], prepare_cpu_ms=rows[arm]["prepare_cpu_ms"])
                if repeat == 0 and phase == "cold":
                    fallback.append(trial["fallback"]["timing"])
                target.append(dict(group=group, position=position, repeat=repeat, arms=block["arms"], metrics=trial))
    spec = SPEC["design"]
    if (len(warm), len(cold), len(fallback)) != (spec["steady_per_arm"], spec["cold_per_arm"], spec["forced_fallback"]):
        raise ValueError("Missing integration measurements")
    return warm, cold, observed, fallback


def comparison(warm, cold, control, arm):
    results = prior.paired(warm, cold, control, arm)
    for phase, keys in ((warm, prior.WARM), (cold, (*prior.COLD, "interactive_ms", "interactive_cpu_ms"))):
        rows = [dict(group=r["group"], position=r["position"], reference=r["metrics"][control]["timing"],
                     test=r["metrics"][arm]["timing"]) for r in phase]
        for key in keys:
            values = prior.timing_series(rows, key)
            values.update(tails([(r["group"], r["reference"][key], r["test"][key]) for r in rows]))
            values["strata"] = {}
            for i, name in enumerate(cases.STRATA):
                subset = [r for r in rows if r["position"] == i]
                before, after = ([x[column][key] for x in subset] for column in ("reference", "test"))
                values["strata"][name] = dict(ratio=sum(after) / sum(before),
                                               p95_ratio=metrics.p95(after) / metrics.p95(before))
            results["timings"][key] = values
    return results


def timing(warm, cold, fallback):
    comparisons = {
        "accelerate": comparison(warm, cold, "accelerate", "candidate"),
        "reference": comparison(warm, cold, "reference", "candidate"),
        "preparation": comparison(warm, cold, "candidate", "prepared"),
    }
    regressions = {}
    for control, output in comparisons.items():
        for key, data in output["timings"].items():
            for subset, values in (("all", data), *data["strata"].items()):
                for kind in ("ratio", "p95_ratio"):
                    if values[kind] > 1:
                        regressions[f"{control}.{key}.{subset}.{kind}"] = values[kind]
    points = ("first_ms", "full_ms", "cpu_ms")
    base = comparisons["accelerate"]["timings"]
    ref = comparisons["reference"]["timings"]
    gates = dict(
        speed=all(base[k]["ratio"] < 1 and ref[k]["ratio"] <= 1.05 for k in points),
        tail=all(base[k]["p95_ratio"] <= 1.05 for k in points),
        readiness=comparisons["preparation"]["timings"]["interactive_ms"]["ratio"] < 1,
    )
    return gates, dict(
        comparisons=comparisons, regressions=regressions, forced_fallback_cold=fallback,
        median_prepare={key: median(x["metrics"]["prepared"]["timing"][key] for x in cold)
                        for key in ("prepare_ms", "prepare_cpu_ms")},
    )


def round_trip(folder, turn, rendered, sizes):
    import numpy as np
    import soundfile as sf
    from inkling_duplex.live import Player

    spec = SPEC["readback"]
    queue = Player()
    queue.start_turn()
    offset = 0
    for text, size in zip(turn.phrases, sizes, strict=True):
        queue.enqueue(rendered[offset:offset + size], text)
        offset += size
    if offset != len(rendered):
        raise ValueError("Lost output in phrase slicing")
    output = np.empty_like(rendered)
    cursor = 0
    steps = spec["chunks"]
    index = 0
    while cursor < offset:
        count = min(steps[index % len(steps)], offset - cursor)
        output[cursor:cursor + count] = queue.pull(count)
        cursor += count
        index += 1
    key = audio_hash(rendered)
    if queue.active or queue.spoken_text() != " ".join(turn.phrases) or audio_hash(output) != key:
        raise ValueError("In-memory playback did not preserve phrase order and exact audio")
    wave = folder / f"{key}.wav"
    if not wave.exists():
        sf.write(wave, output, spec["sample_rate"], subtype="FLOAT")
        reread, rate = sf.read(wave, dtype="float32")
        if rate != spec["sample_rate"] or audio_hash(reread) != key:
            raise ValueError("The float WAV did not round-trip")
        np.savez(wave.with_suffix(".npz"), rendered=reread)
    return key, wave.with_suffix(".npz")


def audio(work, observed, material):
    from adaptive_s2s.tts import SENTENCE_GAP

    folder = work / "readback"
    folder.mkdir()
    wave = held.WaveComparison()
    voices, mismatches = {}, []
    panel = dict(replies=0, model_calls=0, words=0, edge_words=0)
    for group, trio in enumerate(material):
        for index, turn in enumerate(trio):
            panel["replies"] += 1
            panel["model_calls"] += sum(len(SENTENCE_GAP.split(p)) for p in turn.phrases)
            targets = metrics.word_score(turn, "")
            for key in ("words", "edge_words"):
                panel[key] += targets[key]
            data = {}
            for arm in (*ARMS, "fallback"):
                identity = arm, group, index
                audit = observed[identity]
                joined, raw, _ = prior.unique_pcm(work / "panel", identity, audit)
                key, recording = round_trip(folder, turn, joined, audit["sizes"])
                voices[key] = recording
                data[arm] = joined, raw, audit
            for arm, ref in (("candidate", "reference"), ("prepared", "reference"), ("fallback", "accelerate")):
                if any(data[arm][2][k] != data[ref][2][k] for k in ("sizes", "raw_sha256", "returned_sha256")):
                    mismatches.append([arm, group, index])
            joined, raw, audit = data["candidate"]
            wave.add(data["accelerate"], (joined, raw, audit | dict(events=data["reference"][2]["events"])))
    heard = recognize([(path, digest) for digest, path in sorted(voices.items())])
    transcripts = []
    for group, trio in enumerate(material):
        for index, turn in enumerate(trio):
            before, after = [heard[observed[arm, group, index]["returned_sha256"]] for arm in ("accelerate", "candidate")]
            transcripts.append(dict(group=group, reference=metrics.word_score(turn, before),
                                    test=metrics.word_score(turn, after), changed=metrics.words(before) != metrics.words(after)))
    words = prior.asr_deltas(transcripts)
    acoustic = wave.summary()
    failures = held.quality_failures(acoustic, words, panel)
    return dict(panel=panel, wave=acoustic, asr=words, readback_files=len(voices), mismatches=mismatches,
                quality_failures=failures, audits_sha256=checksum([observed[key] for key in sorted(observed)]))


def score(work, job):
    root = work / "panel"
    if seal(root, job["identity"]) != job["locked"]:
        raise ValueError("The sealed installation trials changed")
    material = turns()
    overlap = intersections(material, dict(fast_development=SPLITS["development"], fast_reserved=SPLITS["reserved"],
                                           Fourier_development=cases.DEV, Fourier_reserved=cases.HELD))
    warm, cold, observed, fallback = ledger(root)
    gates, times = timing(warm, cold, fallback)
    events = {arm: read(root, "interrupt-" + arm) for arm in SPEC["disruption"]["conditions"]}
    summaries = {arm: held.summarize_interruptions(data["events"]) for arm, data in events.items()}
    failures = held.interruption_failures(summaries)
    count = sum(len(data["events"]) for data in events.values())
    outside = read(root, "outside")
    result = audio(work, observed, material)
    gates.update(interruption=not failures and count == SPEC["disruption"]["trials"],
                 outside=outside["sha256"] == observed["candidate", 0, 0]["returned_sha256"],
                 controls=not result["mismatches"], quality=not result["quality_failures"])
    return dict(gates=gates, passed=all(gates.values()), timing=times, overlap=overlap, audio=result, outside=outside,
                interruptions=summaries, interruption_events=events, interruption_failures=failures)
