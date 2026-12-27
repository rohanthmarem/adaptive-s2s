from __future__ import annotations

import json
from collections import Counter
from statistics import median

from scripts.synthesis_fast.study import checksum

from .cases import CONTROLS, DEV_ARMS, GROUPS, ROUNDS, STRATA, TREATMENTS, schedule
from .metrics import drift, p95, passes, quiet_ms, summary, word_score, words
from .plan import DRAWS, SEED, SPEED_LIMITS, digest
from .render import audio_hash, recognize

WARM = ("first_ms", "first_audible_ms", "full_ms", "first_cpu_ms", "cpu_ms")
COLD = ("cold_ms", "cold_cpu_ms")
PRIMARY = ("first_ms", "cpu_ms")


def block_name(repeat, group, arm):
    return f"{repeat}-{group}-{arm}"


def jobs(split, selection):
    for block in schedule(split, selection):
        for arm in block.arms:
            yield block_name(block.repeat, block.group, arm), dict(
                kind="block", split=split, group=block.group, arm=arm, repeat=block.repeat,
                positions=list(block.positions), cold=block.cold,
            )
    arms = DEV_ARMS if split == "development" else (*CONTROLS, selection)
    for arm in arms:
        yield "cancel-" + arm, dict(kind="cancel", arm=arm)


def seal(folder, split, selection, identity):
    signatures = {}
    for directory, expected in jobs(split, selection):
        path = folder / directory
        request = json.loads((path / "job.json").read_text())
        if request != expected | {"identity": identity}:
            raise ValueError("Stale or mismatched trial request")
        signatures[directory] = digest(path / "record.json")
    return dict(jobs=len(signatures), identity=identity, sha256=checksum(signatures))


def grouped_interval(rows, numerator, denominator):
    import numpy as np

    groups = {group: index for index, group in enumerate(sorted({x["group"] for x in rows}))}
    data = np.zeros((len(groups), 2))
    for x in rows:
        data[groups[x["group"]], 0] += numerator(x)
        data[groups[x["group"]], 1] += denominator(x)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(groups), size=(DRAWS, len(groups)))
    total = data[indices].sum(axis=1)
    return np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975]).round(6).tolist()


def timing_series(rows, key):
    left = [x["reference"][key] for x in rows]
    right = [x["test"][key] for x in rows]
    delta = [b - a for a, b in zip(left, right, strict=True)]
    interval = grouped_interval(rows, lambda x: x["test"][key], lambda x: x["reference"][key])
    return dict(
        pairs=len(rows), reference_mean=round(sum(left) / len(left), 4), trial_mean=round(sum(right) / len(right), 4),
        reference_p95=round(p95(left), 4), trial_p95=round(p95(right), 4), median_delta=round(median(delta), 4),
        ratio=round(sum(right) / sum(left), 6), ratio_95=interval, faster=sum(x < 0 for x in delta),
    )


def strata(rows, key):
    result = {}
    for label in sorted({x[key] for x in rows}):
        group = [x for x in rows if x[key] == label]
        result[str(label)] = {k: round(sum(x["test"][k] for x in group) / sum(x["reference"][k] for x in group), 6)
                              for k in PRIMARY}
    return result


def paired(warm, cold, reference, arm):
    def row(item):
        return dict(group=item["group"], stratum=STRATA[item["position"]], repeat=item["repeat"],
                    order="reference_first" if item["arms"].index(reference) < item["arms"].index(arm) else "trial_first",
                    reference=item["metrics"][reference]["timing"], test=item["metrics"][arm]["timing"])

    steady = [row(x) for x in warm]
    fresh = [row(x) for x in cold]
    times = {**{k: timing_series(steady, k) for k in WARM}, **{k: timing_series(fresh, k) for k in COLD}}
    return dict(timings=times, **{k: strata(steady, k) for k in ("stratum", "order", "repeat")})


def timing_passes(compared):
    failed = []
    for name, results in compared.items():
        for k, limit in SPEED_LIMITS[name].items():
            if results["timings"][k]["ratio"] > limit:
                failed.append(f"{name}.{k}")
        for k in PRIMARY:
            if results["timings"][k]["ratio_95"][1] >= 1:
                failed.append(f"{name}.{k}.uncertain")
            for label in ("order", "stratum"):
                if any(series[k] >= 1 for series in results[label].values()):
                    failed.append(f"{name}.{k}.{label}")
    return failed


def selection(results):
    def eligible(arm):
        item = results[arm]
        return not item["quality_failures"] and all(
            point["timings"][key]["ratio"] < 1 for point in item["compared"].values() for key in PRIMARY
        )

    def rank(arm):
        item = results[arm]
        return item["wave"]["p95_spectral_distance"], item["compared"]["accelerate"]["timings"]["cpu_ms"]["ratio"]

    return min((arm for arm in TREATMENTS if eligible(arm)), key=rank, default=None)


def asr_deltas(rows):
    count = sum(x["reference"]["words"] for x in rows)
    misses = sum(x["test"]["edge_misses"] - x["reference"]["edge_misses"] for x in rows)
    interval = grouped_interval(rows, lambda x: x["test"]["errors"] - x["reference"]["errors"],
                                lambda x: x["reference"]["words"])
    before, after = (sum(x[key]["errors"] for x in rows) for key in ("reference", "test"))
    return dict(
        words=count, changes_95=interval, reference_errors=before, trial_errors=after,
        reference_wer=before / count, trial_wer=after / count, extra_errors_per_word=(after - before) / count,
        upper_extra_errors_per_word=interval[1], extra_edge_misses=misses,
        edge_words=sum(x["reference"]["edge_words"] for x in rows),
        reference_edge_misses=sum(x["reference"]["edge_misses"] for x in rows),
        trial_edge_misses=sum(x["test"]["edge_misses"] for x in rows),
        changed_transcripts=sum(x["changed"] for x in rows),
        regressions=sum(x["test"]["errors"] > x["reference"]["errors"] for x in rows),
        improvements=sum(x["test"]["errors"] < x["reference"]["errors"] for x in rows),
    )


def ledger(folder, split, choice):
    warm, cold = [], []
    setups = {}
    observed = {}
    for block in schedule(split, choice):
        records = {}
        for arm in block.arms:
            path = folder / block_name(block.repeat, block.group, arm) / "record.json"
            records[arm] = json.loads(path.read_text())
            setups.setdefault(arm, []).append((records[arm]["setup_ms"], records[arm]["max_rss_mib"]))
        for kind, order, target in (("cold", (block.cold,), cold), ("warm", block.positions, warm)):
            for index in order:
                metrics = {name: row[kind] if kind == "cold" else row[kind][str(index)] for name, row in records.items()}
                for name, row in metrics.items():
                    key = (name, block.group, index)
                    if observed.setdefault(key, row["audit"]) != row["audit"]:
                        raise ValueError(f"Nonrepeatable cold or steady output in {name} {block.group}/{index}")
                    if row["audit"]["input_sha256"] != metrics["accelerate"]["audit"]["input_sha256"]:
                        raise ValueError("Different tokens, speed or voice supplied")
                if metrics["accelerate"]["audit"] != metrics["fused"]["audit"]:
                    raise ValueError("The prior bit-exact control no longer matches")
                target.append(dict(group=block.group, position=index, repeat=block.repeat, arms=block.arms, metrics=metrics))
    if len(warm) != len(GROUPS[split]) * ROUNDS[split] * 3 or len(cold) * 3 != len(warm):
        raise ValueError("Missing measured turns")
    summary_by_arm = {
        name: dict(workers=len(rows), median_model_setup_ms=median(x[0] for x in rows),
                   max_worker_rss_mib=max(x[1] for x in rows)) for name, rows in setups.items()
    }
    return warm, cold, observed, summary_by_arm


def unique_pcm(folder, key, audit):
    import numpy as np

    arm, group, position = key
    path = folder / block_name(0, group, arm) / f"turn{position}.npz"
    with np.load(path) as archive:
        record = archive["rendered"]
        raw = [archive[f"raw{i}"] for i in range(len(audit["raw_sha256"]))]
    if audio_hash(record) != audit["returned_sha256"] or [audio_hash(x) for x in raw] != audit["raw_sha256"]:
        raise ValueError("Changed waveform after sealing")
    return record, raw, str(path)


def acoustic_scores(folder, split, arms, observations):
    waveforms = {}
    quality = {name: [] for name in arms}
    added_gap = {name: [] for name in arms}
    for group, cases in enumerate(GROUPS[split]):
        for position in range(len(cases)):
            def retrieve(arm):
                key = arm, group, position
                record, raw, path = unique_pcm(folder, key, observations[key])
                waveforms.setdefault(observations[key]["returned_sha256"], path)
                return record, raw, observations[key]["events"]

            original, expected, _ = retrieve("accelerate")
            quiet = quiet_ms(original)
            for arm in arms:
                candidate, actual, events = retrieve(arm)
                added_gap[arm].append(max(0, quiet_ms(candidate) - quiet))
                for reference, output, event in zip(expected, actual, events, strict=True):
                    quality[arm].append(drift(reference, output, event))
    return quality, added_gap, waveforms


def word_scores(split, arms, observed, heard):
    outputs = {arm: [] for arm in arms}
    for g, cases in enumerate(GROUPS[split]):
        for i, turn in enumerate(cases):
            def transcript(arm):
                return heard[observed[arm, g, i]["returned_sha256"]]

            baseline = transcript("accelerate")
            before = word_score(turn, baseline)
            for arm in arms:
                hypothesis = transcript(arm)
                outputs[arm].append(dict(group=g, reference=before, test=word_score(turn, hypothesis),
                                         changed=words(baseline) != words(hypothesis)))
    return {name: asr_deltas(rows) for name, rows in outputs.items()}


def cancellations(folder, arms):
    records = {arm: json.loads((folder / ("cancel-" + arm) / "record.json").read_text()) for arm in arms}
    return {
        arm: dict(
            interrupts=len(data["events"]), stale_samples=sum(row["stale"] for row in data["events"]),
            changed_recoveries=sum(not row["recovered"] for row in data["events"]),
            max_interrupt_ms=max(row["idle_ms"] for row in data["events"]),
            median_interrupt_ms=median(row["idle_ms"] for row in data["events"]),
            forced_interrupt_ms=next((row["idle_ms"] for row in data["events"] if row["forced_retry"]), None),
            forced_cost=data["retry_cost"],
        ) for arm, data in records.items()
    }


def accounting(warm, cold, arm):
    def draw(items):
        records = [x["metrics"][arm] for x in items]
        calls = [e for record in records for e in record["audit"]["events"]]
        all_turns = [record["timing"] for record in records]
        retries = [r["timing"] for r in records if any(e["fallback"] for e in r["audit"]["events"])]
        return dict(
            turns=len(records), trials_with_retry=len(retries),
            graph_calls=sum(len(r["audit"]["raw_sha256"]) for r in records),
            retry_reasons=dict(Counter(e["fallback"] for e in calls if e["fallback"])),
            CPU_including_retries_ms=sum(t["cpu_ms"] for t in all_turns),
            CPU_on_retry_turns_ms=sum(t["cpu_ms"] for t in retries),
            returned_s=sum(sum(r["audit"]["sizes"]) for r in records) / 24000,
        )

    return dict(cold=draw(cold), warm=draw(warm))


def score(work, job):
    split, choice = job["split"], job["selection"]
    folder = work / split
    if seal(folder, split, choice, job["identity"]) != job["seal"]:
        raise ValueError("Unsealed observations")
    warm, cold, observed, setups = ledger(folder, split, choice)
    arms = ("whole", *TREATMENTS) if split == "development" else (choice,)
    quality, gaps, files = acoustic_scores(folder, split, arms, observed)
    print("Sealed waveform comparisons", {arm: len(scores) for arm, scores in quality.items()}, flush=True)
    transcripts = recognize([(path, key) for key, path in sorted(files.items())])
    asr = word_scores(split, arms, observed, transcripts)
    cancel = cancellations(folder, (*CONTROLS, *arms))
    output = {}
    for arm in arms:
        compare = {control: paired(warm, cold, control, arm) for control in CONTROLS}
        acoustic = summary(quality[arm])
        acoustic["p95_added_pause_ms"] = p95(gaps[arm])
        for key in ("max_interrupt_ms", "stale_samples", "changed_recoveries"):
            acoustic[key] = cancel[arm][key]
        acoustic["max_interrupt_overhead_ms"] = acoustic["max_interrupt_ms"] - cancel["accelerate"]["max_interrupt_ms"]
        fails = passes(split, acoustic, asr[arm])
        limits = timing_passes(compare)
        output[arm] = dict(wave=acoustic, asr=asr[arm], compared=compare, quality_failures=fails, time_failures=limits,
                           useful=not (fails or limits))
        if split == "development" and arm in TREATMENTS:
            output[arm]["vs_uncropped"] = paired(warm, cold, "whole", arm)
    controls_ok = all(not (cancel[k]["stale_samples"] or cancel[k]["changed_recoveries"]) for k in CONTROLS)
    if split == "development":
        clean = output["whole"]["wave"]["minimum_finite_snr_db"]
        controls_ok = controls_ok and (clean is None or clean >= 75)
    selected = selection(output) if split == "development" else choice
    return dict(
        selected=selected if controls_ok else None, candidates=output, controls_ok=controls_ok, cancellation=cancel,
        per_arm={name: accounting(warm, cold, name) | setups[name] for name in (*CONTROLS, *arms)},
        fused_vs_accelerate=paired(warm, cold, "accelerate", "fused"), distinct_asr_calls=len(transcripts),
        output_sha256=checksum([x["metrics"]["accelerate"]["audit"]["returned_sha256"] for x in warm]),
        speed_calibration=sorted({row["engine_speed"] for row in observed.values()}),
        useful=bool(split == "reserved" and controls_ok and output[choice]["useful"]),
    )
