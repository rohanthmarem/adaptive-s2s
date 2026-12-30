import hashlib
import json
from statistics import median

if __package__:
    from .v6_delivery_receipt import MODES, ORIGINAL, PLAN, RECEIPT
    from .v6_perception_charts import entry, panel
else:
    from v6_delivery_receipt import MODES, ORIGINAL, PLAN, RECEIPT
    from v6_perception_charts import entry, panel


SUITES = {
    "Sentence preview on T4": ("d39b_ready", "d39b_pairs", "d39b_cost"),
    "Cold reply on M5": ("d42_stream", "d45_cold", "d46_seal"),
    "Warm reply on M5": ("d45_warm", "d47_paced"),
    "Paced reply on M5": ("d48_ready", "d49_ready", "d50_ready"),
    "Capture deadlines on M5": ("d48_deadlines", "d49_deadlines", "d50_deadlines"),
}
REPORTS = {
    "../decode/sentence_preview_b/summary": "b8ab39765006be40040d25a35d9fe46bb9fb69be07c4ada6465b4a3f4b8517b4",
    "../decode/d42/attempts": "3e7ca159826cf0a520a2168d57607955c6bc2553c6a30f41d3968a5d6ddf002d",
    "../decode/d45/result": "0dd120a04a7f0f2dee93d46b5bb7fadc92184410ad13a6ca6e6e5dc81f058733",
    "../decode/d46/result": "f447dd3b14a9f7dd27c722ef466b2d833dbf8fbc81246a50db235f84ff4ef444",
    "../decode/d47/result": "f83f21fe0601ae2bbb1930903381522459a70e9e43d88e7e287b367ec2871b76",
    "../decode/d48/result": "5c70d5fec2de222e2795d4291894d1d59c3598bb18aef49e7017f673314e143e",
    "../decode/d49/result": "989185a3f0c06ec08fa3a35fc87b699251a3fb3e34af4b133bff06cc84c841ae",
    "../decode/d50/result": "07dc6ab20ddf79b93c50e37f491e154c26e6ec346de97ab6c7cf2fd5adf2f113",
}
PCM = "09fd2139e4d147b08765747070514982ca50a216d5ae519bfa30e21a67bcb90b"
SIGNATURE = "538b013798c9c8bd5e8692ecc4991504d12744b4e15c8bd977969eecd3d77786"
LABELS = {"whole": "Whole reply", "split": "Sentence split", "preview": "Private preview"}
TRIPLES = [[1, 2, 3], [6, 5, 4]]
PAIRS = [[1, 2], [4, 3], [6, 5], [7, 8]]


def require(condition, study):
    if not condition:
        raise ValueError(f"Inconsistent delivery measurements for {study}")


def millis(ns):
    return ns / 1_000_000


def t4(data):
    require(
        data["receipt_sha256"] == RECEIPT and data["plan_sha256"] == PLAN
        and data["original_plan_sha256"] == ORIGINAL and data["origin"] == "fresh_stream_start"
        and data["device"] == "t4" and data["observed_playback"] is data["promotion"] is False
        and data["per_mode"] == {"accepted": 8, "incomplete": 3, "repeated_trigram": 1}
        and data["matched_accepted"] == data["matched_with_overlap"] == 8
        and data["trials"] == 3 * data["offered"] == 36, "D39B",
    )
    ready, costs, pairs = [], [], []
    for mode in MODES:
        row = data["modes"][mode]
        ready.append(entry(
            mode, LABELS[mode], row["ready_ms"] + row["projected_stall_ms"],
            f'8 matched triples · arm medians · overlap p50 {row["overlap_p50_ms"]:.0f} ms',
        ))
        costs.append(entry(
            mode, LABELS[mode],
            [row[k] / 1000 for k in ("all_wall_ms", "all_process_cpu_ms", "all_decision_ms", "tts_ms", "discarded_tts_ms")],
            f'8 accepted · 3 incomplete · 1 repeated trigram · {row["discarded_calls"]}/{row["native_calls"]} calls discarded',
        ))
    for new, old in (("preview", "split"), ("preview", "whole"), ("split", "whole")):
        contrast = new + "_minus_" + old
        row = data["paired"][contrast]
        n = data["matched_accepted"]
        pairs.append(entry(
            contrast, f"{new.title()} vs {old}", [row["earlier"] / n, row["extra_projected_stalls"] / n],
            f'{row["earlier"]}/{n} earlier · paired p50 {row["ready_p50_ms"]:+.1f} ms'
            f' · worst {row["ready_worst_ms"]:+.1f} ms · paired CPU p50 {row["cpu_p50_ms"]:+.1f} ms',
        ))
    return [
        panel("d39b_ready", "D39B · Stream start to PCM", ready,
              ["Ready p50 ↓", "Ready p95 ↓", "Projected stall p50 ↓", "Projected stall p95 ↓"], "ms", "split"),
        panel("d39b_pairs", "D39B · Matched outcomes", pairs,
              ["Earlier PCM ↑", "Longer projected stall ↓"], reference="preview_minus_split"),
        panel("d39b_cost", "D39B · All 12 attempts per mode", costs,
              ["Wall ↓", "Process CPU ↓", "Decision ↓", "Synthesis ↓", "Discarded synthesis ↓"], "seconds", "split"),
    ]


def interrupted(data):
    stream, stop = data["stream"], data["replay"]
    clocks = stream["timing"]
    capture = clocks["recognition"]
    require(
        data["status"] == "incomplete_replay_pressure_stop" and data["paired_timing_claim"] is False
        and stop["status"] == "guard_stop" and stop["reply_returned"] is False
        and stream["audio"]["pcm_sha256"] == PCM and clocks["origin"] == "after_recognition", "D42",
    )
    row = entry(
        "stream", "Stream only",
        [clocks[k] for k in ("first_nonzero_pcm_s", "first_token_s", "offer_s", "speech_return_s", "startup_s", "wall_s")],
        f'Replay stopped at {stop["elapsed_s"]:.2f} s · no reply · pressure {stop["pressure_from"]}→{stop["pressure_to"]}'
        f' · stream {capture["over_80ms"]}/{capture["blocks"]} pushes over 80 ms',
    )
    return [panel(
        "d42_stream", "D42 · Replay interrupted", [row],
        ["ASR end → PCM", "ASR end → token", "ASR end → offer", "ASR end → return", "Startup", "Total wall"],
        "seconds", "stream",
    )]


def cold(data):
    rows = []
    require(data["order"] == ["stream", "replay", "early"], "D45")
    for mode, label in (("stream", "Stream"), ("replay", "Listener replay")):
        run = data["runs"][mode]
        ns = run["ns"]
        rows.append(entry(
            mode, label, [millis(ns[key]) for key in (
                "published_from_recognition", "published_from_admission", "startup", "recognition",
                "first_nonzero_pcm", "wall",
            )],
            f'1 cold run · {run["over_80ms"]}/{run["blocks"]} pushes over 80 ms · max {millis(ns["max_push"]):.1f} ms',
        ))
    return panel(
        "d45_cold", "D45 · Serial stages", rows,
        ["ASR end → file ↓", "Admission → file ↓", "Startup ↓", "Recognition ↓", "ASR end → PCM ↓", "Total wall ↓"],
        "ms", "stream",
    )


def sealed(data):
    require(data["order"] == ["a1", "b1", "b2", "a2"] and data["screen"] is True, "D46")
    rows = []
    savings = []
    for pair in data["pairs"]:
        a, b = (data["runs"][pair[key]]["ns"]["published_from_recognition"] for key in ("reference", "sealed"))
        require(a - b == pair["reference_minus_sealed_ns"]["published_from_recognition"], "D46")
        savings.append(f"{millis(a - b):.1f}")
    for arm, label in (("reference", "Fresh reference"), ("sealed", "Sealed digests")):
        group = [r["ns"] for r in data["runs"].values() if r["arm"] == arm]
        require(len(group) == len(savings) == 2, "D46")
        detail = (f'First CPU reference {millis(data["initial_reference_ns"]):.1f} ms · {data["digest_table_bytes"]:,} bytes'
                  if arm == "reference" else f'ASR end → file savings by pair {" / ".join(savings)} ms')
        rows.append(entry(arm, label, [millis(median(r[key] for r in group)) for key in (
            "published_from_recognition", "published_from_admission", "internal_nonzero_from_recognition",
            "reference", "language_setup", "startup", "wall",
        )], detail))
    return [panel(
        "d46_seal", "D46 · Cold ABBA medians", rows,
        ["ASR end → file ↓", "Admission → file ↓", "ASR end → PCM ↓", "Reference ↓", "LM setup ↓", "Startup ↓", "Wall ↓"],
        "ms", "reference",
    )]


def triple_chart(data):
    paced = data["study"] == "D47"
    if paced:
        summary = data["summary"]
        trials = [summary["first"], *summary["warm"]]
        names = ("end_to_ready", "end_to_recognition", "cue", "end_to_last_release", "request_wall", "request_cpu")
        labels = ["End → queue ↓", "End → ASR ↓", "Cue work ↓", "End → last release ↓", "Request wall ↓", "Request CPU ↓"]
        first = (f'1st admission → queue {millis(data["first_admitted_to_ready_ns"]):.0f} ms'
                 f' · warm {data["warm_over_80ms"]}/{data["warm_pushes"]} pushes over 80 ms')
    else:
        summary = data["warm"]
        trials = summary["trials"]
        require(summary["origin"] == "fresh_generator_stream"
                and [r["warmup"] for r in trials] == [True] + [False] * 6, "D45")
        names = ("first_nonzero_ready", "decision", "decoder_overlap", "wall", "cpu")
        labels = ["Stream → PCM ↓", "Decision ↓", "Decoder overlap", "Request wall ↓", "Request CPU ↓"]
        first = f'Excluded warmup {millis(trials[0]["ns"]["first_nonzero_ready"]):.1f} ms to ready'
    require([r["mode"] for r in trials] == ["whole", *MODES, *reversed(MODES)]
            and [p["indices"] for p in summary["paired"]] == TRIPLES, data["study"])
    rows = []
    for mode in MODES:
        group = [r["ns"] for r in trials[1:] if r["mode"] == mode]
        scores = {k: median(row[k] for row in group) for k in names}
        if paced:
            require(all(summary["warm_median_ns"][mode][key] == value for key, value in scores.items()), "D47")
        else:
            require(summary["median_first_nonzero_ready_ns"][mode] == scores[names[0]], "D45")
        detail = first
        if mode != "whole":
            ref = "split" if mode == "preview" else "whole"
            pairs = [r[f"{mode}_minus_{ref}_ns"] for r in summary["paired"]]
            ready = " / ".join(f"{millis(p[names[0]]):+.1f}" for p in pairs)
            cpu = " / ".join(f"{millis(p[names[-1]]):+.1f}" for p in pairs)
            detail = f"Both pairs vs {ref} · ready {ready} ms · request CPU {cpu} ms"
        rows.append(entry(mode, LABELS[mode], [millis(v) for v in scores.values()], detail))
    if paced:
        return panel("d47_paced", "D47 · Scheduled input end · p50", rows, labels, "ms", "split")
    return panel("d45_warm", "D45 · Fresh generator · p50", rows, labels, "ms", "split")


def deadlines(data, arm, label, group):
    counts = data["warm_by_arm"][arm] if data["study"] == "D48" else data["summary"]["warm_counts"][arm]
    require(counts["next_deadlines"] == len(group) * data["deadline_count"] == 248
            and counts["pushes"] == 252 and data["strict_greater"] is True
            and data["tail_has_next_deadline"] is False, data["study"])
    missed = []
    tails = []
    for lane in ("foreground", "asr", "both"):
        key = lane + "_missed_next"
        count = sum(row["counts"][key] for row in group)
        require(count == counts[key] and 0 <= count <= 248, data["study"])
        missed.append(count)
        tails.append(f'{millis(median(r["ns"][lane + "_completion_p95"] for r in group)):.1f}')
    require(max(missed[:2]) <= missed[2] <= sum(missed[:2]), data["study"])
    detail = (f'Foreground / ASR / either · {" / ".join(map(str, missed))} of 248'
              f' · median per-turn p95 completion {" / ".join(tails)} ms')
    return entry(arm, label, [v / counts["next_deadlines"] for v in missed], detail)


def paired_charts(data):
    study, stats = data["study"], data["summary"]
    worker = study == "D48"
    key = "arm" if worker else "variant"
    arms = ("serial", "worker") if worker else ("control", "tiles")
    labels = {
        "D48": ("Serial capture", "ASR worker"),
        "D49": ("Stock voice", "Tiled voice"),
        "D50": ("Stock voice", "Affine + tiles"),
    }[study]
    old, new = arms
    warm = stats["warm"]
    require([stats["first"][key], *(r[key] for r in warm)] == data["order"]
            and [r["index"] for r in warm] == list(range(1, 9))
            and [p["indices"] for p in stats["paired"]] == PAIRS
            and all(warm[a - 1][key] == old and warm[b - 1][key] == new for a, b in PAIRS), study)
    deltas = [warm[b - 1]["ns"]["end_to_ready"] - warm[a - 1]["ns"]["end_to_ready"] for a, b in PAIRS]
    require(deltas == [p[f"{new}_minus_{old}_ns"]["end_to_ready"] for p in stats["paired"]]
            and median(deltas) == stats["paired_ready_median_ns"] and max(deltas) == stats["paired_ready_worst_ns"]
            and set(data["failed_gates"]) == {k for k, passed in stats["gates"].items() if not passed}, study)
    costs = stats["warm_total_ns"]
    budget = "turn_cpu" if worker else "request_cpu"
    extra = 100 * (costs[new][budget] / costs[old][budget] - 1)
    reference = f'Excluded first admission → queue {millis(data["first_admitted_to_ready_ns"]):.0f} ms'
    if study == "D50":
        reference += f' · separate graph setup {millis(data["offline_graph_setup"]["wall_ns"]):.1f} ms'
    change = (f'Paired ready p50 {millis(median(deltas)):+.1f} ms · worst {millis(max(deltas)):+.1f} ms'
              f' · {sum(v < 0 for v in deltas)}/4 earlier · {"turn" if worker else "request"} CPU {extra:+.2f}%')
    fields = ["end_to_ready", "end_to_recognition", "end_to_last_release", "request_wall", "request_cpu"]
    metrics = ["End → queue p50 ↓", "End → ASR p50 ↓", "End → last release p50 ↓", "Request wall p50 ↓", "Request CPU p50 ↓"]
    if worker:
        fields.append("max_full_tick_foreground")
        metrics.append("Foreground peak p50 ↓")
    else:
        metrics.append("4 requests CPU ↓")
    metrics.append("4 turns CPU ↓")
    rows, misses = [], []
    for arm, label in zip(arms, labels, strict=True):
        group = [r for r in warm if r[key] == arm]
        values = [median(row["ns"][k] for row in group) for k in fields]
        require(values == [stats["warm_median_ns"][arm][k] for k in fields], study)
        for name in (("turn_cpu",) if worker else ("request_cpu", "turn_cpu")):
            require(costs[arm][name] == sum(row["ns"][name] for row in group), study)
            values.append(costs[arm][name])
        rows.append(entry(arm, label, list(map(millis, values)), reference if arm == old else change))
        misses.append(deadlines(data, arm, label, group))
    return [
        panel(study.lower() + "_ready", f"{study} · Scheduled input end", rows, metrics, "ms", old),
        panel(study.lower() + "_deadlines", f"{study} · Missed next arrival", misses,
              ["Foreground ↓", "ASR ↓", "Either ↓"], reference=old),
    ]


def charts(data):
    study = data["study"]
    require(data["promotion"] is False, study)
    if study == "D39B":
        return t4(data)
    if study == "D42":
        return interrupted(data)
    require(data["live_latency_claim"] is False and data["matched"] is True and data["public_inputs"] == 1
            and data["signature_sha256"] == SIGNATURE and data["pcm_sha256"] == PCM
            and data["samples"] == 436896 and data["sample_rate"] == 24000, study)
    if study == "D45":
        return [cold(data), triple_chart(data)]
    if study == "D46":
        return sealed(data)
    require(data["origin"] == "scheduled_end_of_input" and data["ready"] == "queue_release"
            and data["input_end_ns"] == 4_980_000_000 and data["input_samples"] == 79680
            and data["playback"] is data["quality_claim"] is False, study)
    if study == "D47":
        return [triple_chart(data)]
    for previous in {"D48": [47], "D49": [48], "D50": [48, 49]}[study]:
        require(data[f"d{previous}_sha256"] == REPORTS[f"../decode/d{previous}/result"], study)
    return paired_charts(data)


def panels(root):
    pages = {}
    for key, digest in REPORTS.items():
        path = root / f"{key}.json"
        if not path.exists():
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Different chart source {key}")
        for page in charts(json.loads(raw)):
            require(page["id"] not in pages, key)
            pages[page["id"]] = page
    return [pages[k] for suite in SUITES.values() for k in suite if k in pages]
