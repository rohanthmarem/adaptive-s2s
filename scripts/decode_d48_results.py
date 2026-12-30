from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import median

from scripts import decode_d47_results as base
from scripts import decode_d48 as run
from scripts.decode_d45_results import RATE, difference, match, parse, preview, read
from scripts.reasoning_audio_repair.common import encoded, require, sha, write_once


PLAN_SHA = "2c264cdee363f8db1ce7f098929d8c7d313938825620f24d8a0c82b72a2c474c"
GUARD = Path("out/encoder_v6/voice_lane30.py")
GUARD_SHA = "1b95962f963c899d7579ca59613daeb122a6895df35f2eecaa433ff75c234f16"
RESULT = run.PLAN.with_name("result.json")
ARMS = ("serial", "worker")
ORDER = tuple(ARMS[i] for i in (0, 0, 1, 1, 0, 1, 0, 0, 1))
PAIRS = ([1, 2], [4, 3], [6, 5], [7, 8])
LIMIT = 80_000_000
SAMPLES = [1280] * 62 + [320]
DUE = [sum(SAMPLES[:i]) * 62500 for i in range(1, len(SAMPLES) + 1)]


def registration():
    contract = run.registration()
    require(contract.plan == PLAN_SHA and sha(read(GUARD)) == GUARD_SHA and base.DUE == DUE, "d48_seal")
    return contract


def lifecycle(trace, ns):
    lane = trace["lane"]
    stages = lane["stages"]
    names = ("load", "begin", "finish", "close")
    require(set(stages) == set(names), "owner_stages")
    for name, outside in zip(names, ("setup", "begin", "finish", "close"), strict=True):
        start, stop, cpu = stages[name]
        require(all(type(v) is int for v in (start, stop, cpu)) and cpu >= 0
                and 0 <= stop - start <= ns["api_" + outside], "owner_span")
        ns["owner_" + name] = stop - start
    preview.numbers(lane, "drain_begin_ns drained_ns")
    load, begin, finish, close = (stages[key] for key in names)
    times = [-ns["setup_to_capture"], *load[:2], *begin[:2], 0, trace["finish_begin_ns"],
             lane["drain_begin_ns"], lane["drained_ns"], *finish[:2], trace["recognized_ns"],
             trace["cue_ns"], *close[:2], trace["closed_ns"]]
    require(times == sorted(times), "terminal_drain_order")
    ns.update(
        terminal_drain=lane["drained_ns"] - lane["drain_begin_ns"],
        owner_active=ns["owner_push"] + sum(stop - start for start, stop, _ in stages.values()),
        owner_active_thread_cpu=ns["owner_push_thread_cpu"] + sum(s[2] for s in stages.values()),
    )


def packets(trace, pcm, ns):
    worker = trace["arm"] == "worker"
    lane = trace["lane"]
    match(lane, arm=trace["arm"], origin="capture", released=True, joined=worker, separate_thread=worker,
          pcm_sha256=pcm, completed=63)
    require(preview.digest(lane["words_sha256"]) and "failure" not in lane and len(lane["calls"]) == 63
            and preview.integer(lane["peak_reserved"], 1) and lane["peak_reserved"] <= (4 if worker else 1),
            "asr_lane")
    entries, finished, inflight, retained, slow = [], [], [], [], []
    misses = {name: [] for name in ("foreground", "asr", "both")}
    for i, (block, call) in enumerate(zip(trace["blocks"], lane["calls"], strict=True)):
        start, end, api = block
        issued, taken, done, cpu = call
        require(all(preview.integer(v) for v in call) and start <= issued <= end and issued <= taken <= done
                and (not finished or taken >= finished[-1]), "asr_event")
        require(worker or (done <= end and done - issued <= api), "serial_call")
        outstanding = [j for j, stamp in enumerate(finished) if stamp > issued] + [i]
        inflight.append(len(outstanding))
        retained.append(sum(SAMPLES[j] * 4 for j in outstanding))
        finished.append(done)
        entry = {
            "start_late": start - DUE[i], "foreground": end - start, "admission_from_due": issued - DUE[i],
            "asr_wait": taken - issued, "asr_call": done - taken, "asr_thread_cpu": cpu,
        }
        for name, stamp in (("foreground", end), ("asr", done), ("both", max(end, done))):
            entry[name + "_completion"] = stamp - DUE[i]
            if i < 62 and stamp > DUE[i + 1]:
                misses[name].append(i)
        entries.append(entry)
        if end - start > LIMIT:
            slow.append({"index": i, "push_ns": end - start, "asr_ns": done - taken, "api_ns": api,
                         "late_ns": start - DUE[i], "pending": sum(t <= end for t in DUE[i + 1:])})
    require(max(inflight) <= lane["peak_reserved"] and max(retained) <= 20480
            and finished[-1] <= lane["drained_ns"], "inflight_or_drain")
    counts = {
        "peak_inflight": max(inflight), "peak_inflight_pcm_bytes": max(retained), "peak_reserved": lane["peak_reserved"],
        "pending_at_drain": sum(end > lane["drain_begin_ns"] for end in finished),
    }
    series = {key: [e[key] for e in entries] for key in entries[0]}
    for key, values in series.items():
        ns["tail_" + key] = values[-1]
        if key not in ("asr_thread_cpu", "admission_from_due"):
            ranked = sorted(values)
            counts[key + "_over_80ms"] = sum(v > LIMIT for v in values)
            ns[key + "_p50"], ns[key + "_p95"], ns[key + "_max"] = ranked[31], ranked[59], ranked[62]
    for name, indices in misses.items():
        counts[name + "_missed_next"] = len(indices)
        offsets = series[name + "_completion"]
        ns[name + "_max_next_overrun"] = max((DUE[i] + offsets[i] - DUE[i + 1] for i in indices), default=0)
    ns.update(
        max_full_tick_foreground=max(series["foreground"][:-1]),
        final_call_outstanding=max(0, finished[-1] - trace["finish_begin_ns"]),
        owner_push=sum(series["asr_call"]), owner_push_thread_cpu=sum(series["asr_thread_cpu"]),
        foreground_thread_cpu=trace["foreground_thread_cpu_ns"], capture_wall=trace["closed_ns"],
        turn_wall=trace["turn_wall_ns"],
    )
    lifecycle(trace, ns)
    return counts, {
        "blocks": len(entries), "slow": slow, "missed_next": misses, "inflight": inflight, "per_block_ns": series,
        "asr_over_80ms": counts["asr_call_over_80ms"], "asr_p50_ns": ns["asr_call_p50"],
        "asr_p95_ns": ns["asr_call_p95"], "push_p50_ns": ns["foreground_p50"],
        "push_p95_ns": ns["foreground_p95"], "lateness_p50_ns": ns["start_late_p50"],
        "lateness_p95_ns": ns["start_late_p95"],
    }


def turn(trace, contract, wave, baseline):
    preview.numbers(trace, "turn_wall_ns foreground_thread_cpu_ns request_ns admitted_to_capture_ns verified_ns", 1)
    front, times, _ = base.arrivals(trace)
    actual, audio = base.delivery(trace, contract, wave)
    ns = {key.replace("asr_", "api_"): value for key, value in times.items()} | actual
    counts, queue = packets(trace, contract.baseline["input_pcm_sha256"], ns)
    require(front["over_80ms"] == counts["foreground_over_80ms"]
            and front["late_starts_over_80ms"] == counts["start_late_over_80ms"], "front_counts")
    for key in ("max_queued_behind_current", "max_pending_after_push"):
        counts[key] = front[key]
    require(ns["turn_cpu"] >= ns["capture_cpu"] + ns["request_cpu"]
            and trace["request_ns"] + ns["request_wall"] <= ns["turn_wall"] - ns["setup_to_capture"]
            <= trace["verified_ns"], "turn_extent")
    memory = trace["memory"]
    snapshots = {k: base.host(memory[k]) for k in ("asr_loaded", "asr_closed", "after_turn")}
    metal = base.cleared(memory["after_turn"])
    delta = metal["post_clear"]["active_bytes"] - baseline
    match(trace, retained_mlx_delta_bytes=delta)
    require(delta <= 67108864, "retained_mlx")
    identity = {"index": trace["index"], "arm": trace["arm"], "mode": trace["mode"]}
    return identity | {
        "offer_after": trace["delivery"]["offer_after"], "words_sha256": trace["lane"]["words_sha256"],
        "counts": counts, "ns": ns,
    }, identity | {
        "queue": queue, "audio": audio, "memory": snapshots, "mlx": metal, "retained_mlx_delta_bytes": delta,
        "released_streams": trace["released_streams"], "asr_closed": True, "joined": trace["lane"]["joined"],
    }


def summary(rows):
    pairs = []
    for indices in PAIRS:
        a, b = (rows[i] for i in indices)
        pairs.append({"indices": indices, "worker_minus_serial_ns": difference(b["ns"], a["ns"]),
                      "worker_minus_serial_counts": difference(b["counts"], a["counts"])})
    groups = {name: [r["ns"] for r in rows[1:] if r["arm"] == name] for name in ARMS}
    medians = {arm: {k: median(r[k] for r in values) for k in rows[0]["ns"]} for arm, values in groups.items()}
    totals = {arm: {k: sum(r[k] for r in values) for k in ("turn_cpu", "turn_wall", "capture_cpu", "capture_wall")}
              for arm, values in groups.items()}
    deltas = [rows[j]["ns"]["end_to_ready"] - rows[i]["ns"]["end_to_ready"] for i, j in PAIRS]
    gates = {
        "foreground": max(v["max_full_tick_foreground"] for v in groups["worker"]) <= LIMIT,
        "late_start": max(v["start_late_max"] for v in groups["worker"]) <= LIMIT,
        "lower_peak_lateness": all(rows[i]["ns"]["start_late_max"] > rows[j]["ns"]["start_late_max"] for i, j in PAIRS),
        "median_ready": median(deltas) <= 40_000_000, "worst_ready": max(deltas) <= LIMIT,
        "cpu": totals["worker"]["turn_cpu"] * 100 <= totals["serial"]["turn_cpu"] * 110,
        "stall": max(r["ns"]["projected_stall"] for r in rows) == 0,
    }
    return {
        "first": rows[0], "warm": rows[1:], "warm_median_ns": medians, "warm_total_ns": totals, "paired": pairs,
        "paired_ready_median_ns": median(deltas), "paired_ready_worst_ns": max(deltas),
        "gates": gates, "foreground_screen": all(gates.values()),
    }


def replay(model, contract, folder):
    match(model, study="D48", status="matched", plan_sha256=contract.plan, protocol_sha256=run.PROTOCOL_SHA,
          d47_sha256=run.PRIOR_SHA, runtime=contract.runtime, table_receipt_sha256=contract.anchor,
          signature_sha256=contract.signature, playback=False, promotion=False, quality_claim=False,
          live_latency_claim=False, external_guard_required=True)
    preview.numbers(model, "process_cpu_ns first_admitted_to_ready_ns wall_ns preflight_ns", 1)
    preview.numbers(model, "children_cpu_ns")
    require("error" not in model and len(model["runs"]) == 9, "incomplete_run")
    setup, points, metal = base.startup(model, contract)
    baseline = metal["before_turns"]["post_clear"]["active_bytes"]
    earliest = sum(setup[k] for k in ("input_read", "listener_setup", "language_setup", "voice_warm"))
    files = [folder / f"{i}-preview.wav" for i in range(9)]
    require(set(folder.iterdir()) == set(files) and len({p.stat().st_ino for p in files}) == 9, "wave_set")
    rows, evidence = [], []
    for i, (arm, trace, file) in enumerate(zip(ORDER, model["runs"], files, strict=True)):
        match(trace, index=i, arm=arm, mode="preview", signature_sha256=contract.signature,
              released_streams=i + 1, asr_closed=True)
        row, item = turn(trace, contract, file, baseline)
        require(trace["admitted_to_capture_ns"] >= earliest + row["ns"]["setup_to_capture"], "overlap")
        earliest = trace["admitted_to_capture_ns"] + trace["verified_ns"]
        require(not i or (rows[0]["words_sha256"] == row["words_sha256"]
                          and evidence[0]["audio"]["segments"] == item["audio"]["segments"]), "changed_speech")
        rows.append(row)
        evidence.append(item)
    require(earliest + model["preflight_ns"] <= model["wall_ns"]
            and sum(row["ns"]["turn_cpu"] for row in rows) <= model["process_cpu_ns"], "total_time")
    start = model["runs"][0]["admitted_to_capture_ns"]
    first = start + rows[0]["ns"]["capture_to_ready"]
    match(model, first_admitted_to_ready_ns=first)
    checked = summary(rows)
    require(encoded(checked) == encoded(model["summary"]), "summary_mismatch")
    warm = rows[1:]
    by_arm = {}
    for arm in ARMS:
        group = [r["counts"] for r in warm if r["arm"] == arm]
        by_arm[arm] = {k: sum(c[k] for c in group) for k in group[0] if k.endswith(("_missed_next", "_over_80ms"))}
        by_arm[arm].update(pushes=4 * 63, next_deadlines=4 * 62, peak_inflight=max(c["peak_inflight"] for c in group))
    return {
        "study": "D48", "matched": True, "order": list(ORDER), "mode": "preview", "public_inputs": 1, "turns": 9,
        "input_samples": contract.baseline["input_samples"], "input_rate": 16000, "input_end_ns": DUE[-1],
        "input_pcm_sha256": contract.baseline["input_pcm_sha256"], "arrival_ns": DUE,
        "primary_ns": "max_full_tick_foreground", "origin": "scheduled_end_of_input", "ready": "queue_release",
        "deadline_count": 62, "tail_has_next_deadline": False, "strict_greater": True,
        "playback": False, "promotion": False, "live_latency_claim": False, "quality_claim": False,
        "generated_count": contract.baseline["generated_count"], "prompt_tokens": contract.baseline["prompt_tokens"],
        "pcm_sha256": contract.baseline["pcm_sha256"], "sample_rate": RATE, "samples": contract.baseline["samples"],
        "signature_sha256": contract.signature, "plan_sha256": contract.plan, "protocol_sha256": run.PROTOCOL_SHA,
        "d47_sha256": run.PRIOR_SHA, "d47_turns": 7, "d47_pooled": False, "runtime_sha256": contract.runtime,
        "table_receipt_sha256": contract.anchor, "digest_table_sha256": contract.table,
        "digest_table_bytes": contract.table_bytes, "first_admitted_to_ready_ns": first,
        "startup_ns": setup | {"admitted_to_capture": start}, "memory": points, "mlx": metal,
        "total_ns": {k: model[k + "_ns"] for k in ("wall", "preflight", "process_cpu", "children_cpu")},
        "summary": checked, "evidence": evidence, "warm_by_arm": by_arm,
        "failed_gates": sorted(name for name, passed in checked["gates"].items() if not passed),
        "push_percentile_method": "nearest_rank_per_turn", "slow_threshold_ns": LIMIT,
        "warm_pushes": len(warm) * len(DUE),
        "warm_over_80ms": sum(row["counts"]["foreground_over_80ms"] for row in warm),
        "warm_asr_over_80ms": sum(row["counts"]["asr_call_over_80ms"] for row in warm),
        "warm_projected_stalls": sum(row["ns"]["projected_stall"] > 0 for row in warm),
        "warm_max_projected_stall_ns": max(row["ns"]["projected_stall"] for row in warm),
    }


def collect():
    contract = registration()
    root = run.OUTPUT / "pace"
    raw, proof = read(root / "model.json"), read(run.OUTPUT / "pace_guard.json")
    model = parse(raw)
    require(raw == encoded(model) + b"\n", "noncanonical_model")
    checked = base.guard(parse(proof), sha(raw), model["wall_ns"])
    return replay(model, contract, root / "replies") | {
        "receipt_sha256": sha(raw), "guard_sha256": sha(proof), "guard_source_sha256": GUARD_SHA,
        "guard": checked, "verifier_sha256": sha(read(Path(__file__))),
    }


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    os.chdir(run.ROOT)
    result = collect()
    raw = preview.encode(result)
    if args.write:
        write_once(RESULT, raw)
    require(read(RESULT) == raw, "aggregate_mismatch")
    print("D48 verified", sha(raw), "failed_gates", result["failed_gates"])


if __name__ == "__main__":
    main()
