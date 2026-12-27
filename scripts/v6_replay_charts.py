import math

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel

CALLS = {
    "literal_stream": "Separate · stream",
    "stream": "Guarded · stream",
    "literal_batch": "Separate · batch",
    "batch": "Guarded · batch",
    "v5": "v5 · raw",
}
REGIONS = {"usa": "US", "kenya": "Kenya", "ind_s": "South India"}
CPU = {
    "single": "One thread",
    "defer": "Defer partials",
    "single_defer": "Both changes",
    "control": "Current",
}
ROUTES = {
    "learned": "Cues + acoustics",
    "acoustic": "Acoustics only",
    "uniform4": "Fixed · 4",
    "uniform4_late": "Fixed · 4 + delay",
    "offset": "Fixed · shifted",
    "jitter": "Random cut",
    "energy": "Energy change",
    "cosine": "State change",
    "cue_change": "Cue change",
    "cue_mass": "Cue strength",
    "lagged": "Stale audio",
    "uniform2": "Fixed · 2",
    "dense": "Every tick",
}


def pilot_panels(doc):
    if doc["scope"] != "development_only_deployment_screen_no_holdout_access_or_reselection":
        raise ValueError("Unexpected efficiency study")
    cost, latency, parity = [], [], []
    for key, label in CPU.items():
        system = doc["systems"][key]
        data, main = system["all"], system["main"]
        if data["n"] != 16 or main["n"] != 8 or data["audio_s"] != 58.96:
            raise ValueError("Changed efficiency cohort")
        timing = main["ms"]
        summary = f"{data['raw_text_matches']}/16 identical · {main['n']} main turns"
        costs = [data["ms"][m]["total"] / 1000 for m in ("cpu", "wall")]
        delays = [timing["ready"]["median"], timing["ready"]["p95"], timing["backlog"]["p95"]]
        same = [data[m] / 16 for m in ("raw_text_matches", "word_clock_matches")]
        for target, values in ((cost, costs), (latency, delays), (parity, same)):
            target.append(entry(key, label, values, summary, key == "control"))
    return [
        panel("asr_pilot_cost", "CPU pilot", cost, ["CPU", "Elapsed"], "seconds", "control"),
        panel(
            "asr_pilot_delay",
            "Pilot delay",
            latency,
            ["Median", "95th percentile", "Backlog p95"],
            "ms",
            "control",
        ),
        panel(
            "asr_pilot_text",
            "Pilot parity",
            parity,
            ["Exact transcript", "Exact word timing"],
            reference="control",
        ),
    ]


def paired_interval(comparison, measure, difference):
    effect = comparison[measure]
    if (
        effect["utterances"] != 75
        or effect["questions"] != 25
        or not math.isclose(difference, effect["delta"], abs_tol=1e-10)
        or not math.isclose(
            effect["delta"], (effect["gained"] - effect["lost"]) / 75, abs_tol=1e-10
        )
        or not -1 <= effect["ci95"][0] <= effect["ci95"][1] <= 1
    ):
        raise ValueError("Mismatched answer comparison")
    return effect["ci95"]


def call_panels(doc):
    comparison = doc["primary"]
    baseline = comparison["baseline"]
    contender = comparison["candidate"]
    cells = doc["totals"]
    by_region = doc["by_region"]
    if (
        doc["inventory"]
        != {"trials": 375, "arms": 5, "recordings": 75, "questions": 25, "readers": 13}
        or (contender, baseline) != ("literal_stream", "batch")
        or set(cells) != set(CALLS)
        or set(by_region) != set(REGIONS)
        or comparison["audio"]["all_n"] != 75
    ):
        raise ValueError("Different spoken test or comparison")
    answers, errors, timing, recognition, readers, cost = [], [], [], [], [], []
    checks = ("played_first_hit", "asr_first_hit", "both_first_hit", "valid")
    for key, name in CALLS.items():
        row = cells[key]
        n = row["n"]
        regions = [by_region[r][key] for r in REGIONS]
        if (
            n != 75
            or row["pcm_delay_last_vad_s"]["n"] != row["valid"]
            or row["capped_pcm_s"]["n"] != n
            or any(r["n"] != 25 for r in regions)
            or sum(r[checks[0]] for r in regions) != row[checks[0]]
        ):
            raise ValueError("Broken trial denominators")
        detail = f"{row[checks[0]]}/{n} played · {row[checks[1]]}/{n} transcribed · {row['valid']}/{n} valid"
        other = key != contender
        hit = entry(key, name, [row[m] / n for m in checks], detail, other)
        error = [row[m] / n for m in ("attempt_wrong", "abstention", "multiple", "leak", "error")]
        error.append(1 - row["complete"] / n)
        errors.append(entry(key, name, error, detail, other))
        readers.append(entry(key, name, [r[checks[0]] / r["n"] for r in regions], detail, other))
        recognition.append(entry(key, name, [row["input_wer"], row["spoken_wer"]], detail, other))
        pcm = row["pcm_delay_last_vad_s"]
        waits = [
            row["capped_pcm_s"]["mean"],
            pcm["p50"],
            pcm["p95"],
            row["audio_after_endpoint_s"]["p50"],
        ]
        delay = entry(key, name, waits, detail, other)
        if not other:
            hit["paired"] = [
                paired_interval(comparison, m, (row[m] - cells[baseline][m]) / n) for m in checks
            ]
            delta = waits[0] - cells[baseline]["capped_pcm_s"]["mean"]
            if not math.isclose(
                delta, comparison["audio"]["capped_mean_difference_s"], abs_tol=1e-9
            ):
                raise ValueError("Latency mismatch")
            delay["paired"] = [comparison["audio"]["capped_ci95"], None, None, None]
        answers.append(hit)
        timing.append(delay)
        cpus, wall = row["cpu_seconds"], row["wall_seconds"]
        numbers = [cpus["mean"], cpus["p95"], wall["mean"]]
        cost.append(
            entry(key, name, numbers, f"{cpus['n']} CPU traces · {wall['n']} wall times", other)
        )
    return [
        panel(
            "call_answer",
            "Answers",
            answers,
            ["Played", "Transcribed", "Both", "Valid turn"],
            reference=baseline,
        ),
        panel(
            "call_delay",
            "First audio",
            timing,
            ["Capped mean", "Median", "95th percentile", "After endpoint"],
            "seconds",
            baseline,
        ),
        panel(
            "call_errors",
            "Failures",
            errors,
            ["Unmatched", "Abstained", "Multiple", "Cue leak", "Run error", "Incomplete"],
            reference=baseline,
        ),
        panel("call_asr", "Word errors", recognition, ["Incoming", "Playback"], "wer", baseline),
        panel(
            "call_cost",
            "Compute",
            cost,
            ["Mean CPU", "CPU p95", "Mean elapsed"],
            "seconds",
            baseline,
        ),
        panel("call_readers", "Readers", readers, list(REGIONS.values()), reference=baseline),
    ]


def packet_panels(doc):
    if set(doc["arms"]) != {"small_temporal", "large_temporal"}:
        raise ValueError("Incomplete packet experiment")
    result = []
    for arm, width in (("small_temporal", "10M"), ("large_temporal", "18M")):
        result.extend(packet_model(doc, arm, width))
    return result


def packet_model(doc, arm, width):
    data = doc["arms"][arm]
    ami, sbc = data["test"]["metrics"], data["sbc"]["metrics"]
    methods = set(ami["2"]["scores"])
    if methods not in (set(ROUTES), set(ROUTES) - {"learned", "acoustic"}):
        raise ValueError("Unknown packet experiment")
    if arm == "small_temporal" and doc["primary"]["evaluated"] != ("learned" in methods):
        raise ValueError("Uniform precondition and primary result diverge")

    def chart(key, label, rows, measures, unit):
        section = panel(f"{key}_{width}", f"{width} · {label}", rows, measures, unit, "uniform4")
        return section | {"caption_key": key}

    def readings(which, deadlines):
        rows = []
        for key, label in ROUTES.items():
            if key not in methods:
                continue
            values = [which[d]["scores"][key]["macro"] for d in deadlines]
            item = entry(key, label, values, control=key != "learned")
            if key == "learned":
                intervals = []
                for value, d in zip(values, deadlines, strict=True):
                    diff = which[d]["vs"]["uniform4"]["macro"]
                    if not math.isclose(
                        value - which[d]["scores"]["uniform4"]["macro"], diff["delta"], abs_tol=1e-9
                    ):
                        raise ValueError("Changed packet comparison")
                    intervals.append(diff["interval"])
                item["paired"] = intervals
            rows.append(item)
        return rows

    def measurements(metric):
        rows = []
        for key, label in ROUTES.items():
            if key not in methods:
                continue
            observations = [data[k]["clock"][key] for k in ("test", "sbc")]
            values = [metric(x) for x in observations]
            detail = " · ".join(
                f"{x['packets']:,} packets / {x['ticks']:,} ticks" for x in observations
            )
            rows.append(entry(key, label, values, detail, key != "learned"))
        return rows

    tasks = readings(ami, ["2"])
    for item in tasks:
        record = ami["2"]["scores"][item["id"]]
        table = list(record["by_team"].values())
        if len(table) != 5 or any(len(x) != 2 for x in table):
            raise ValueError("Missing AMI teams")
        item["values"].extend(sum(pair[i] for pair in table) / len(table) for i in range(2))
        if not math.isclose(sum(item["values"][1:]) / 2, item["values"][0], abs_tol=1e-9):
            raise ValueError("Invalid cue macro average")
        item["intervals"].extend([None, None])
        if "paired" in item:
            item["paired"].extend(
                ami["2"]["vs"]["uniform4"][k]["interval"] for k in ("laugh", "filled_pause")
            )
    corpora = ["AMI", "Santa Barbara"]
    return [
        chart("packet_ami", "Cues", tasks, ["Mean AP", "Laughter", "Filled pause"], "ap"),
        chart(
            "packet_delay",
            "Deadline",
            readings(ami, ["0", "1", "2", "3", "aligned"]),
            ["+0 ms", "+80 ms", "+160 ms", "+240 ms", "Eventual"],
            "ap",
        ),
        chart(
            "packet_sbc",
            "Transfer",
            readings(sbc, ["delivered", "aligned"]),
            ["By end", "Eventual"],
            "ap",
        ),
        chart(
            "packet_wait", "Wait p95", measurements(lambda x: x["delay_ms"]["p95"]), corpora, "ms"
        ),
        chart(
            "packet_storage",
            "Payload",
            measurements(lambda x: x["bytes_per_second"] / 1024),
            corpora,
            "kib_s",
        ),
        chart(
            "packet_rate",
            "Rate",
            measurements(lambda x: x["packets_per_second"]),
            corpora,
            "packets_s",
        ),
        chart(
            "packet_error",
            "Distortion",
            measurements(lambda x: x["mean_squared_error"]),
            corpora,
            "loss",
        ),
    ]
