from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from scripts import decode_d42 as d42
from scripts import decode_d45 as d45
from scripts import decode_d46 as d46
from scripts import v6_sentence_preview_record as preview
from scripts.reasoning_audio_repair.common import encoded, require, sha, write_once
from scripts.reasoning_audio_repair.weight_header import unique


NAMES = ("stream", "replay", "early")
ABBA = ("a1", "b1", "b2", "a2")
MODES = ("whole", "split", "preview")
CONTEXT = "0b9f682659ada1269e2b67e5ff0124a9d9b6165f3d6244bb17d284bb91154349"
LIMIT = 6144
GAP = 4320
RATE = 24000


def read(path, cap=2**20):
    path = path.absolute()
    require(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= cap, "artifact")
    return path.read_bytes()


def parse(raw):
    result = json.loads(raw, object_pairs_hook=unique)
    encoded(result)
    return result


def match(row, **expected):
    d45.exact(row, expected, expected)


def seconds(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "elapsed_seconds")
    return round(value * 1e9)


def difference(left, right):
    require(left.keys() == right.keys(), "metric_keys")
    return {key: left[key] - right[key] for key in left}


def audio(raw, signature):
    riff, size, form = struct.unpack_from("<4sI4s", raw)
    require((riff, size, form) == (b"RIFF", len(raw) - 8, b"WAVE"), "wave_envelope")
    chunks = {}
    pos = 12
    while pos < len(raw):
        kind, count = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        require(pos + count <= len(raw) and kind not in chunks, "wave_chunk")
        chunks[kind] = memoryview(raw)[pos:pos + count]
        pos += count + (count & 1)
    fmt = struct.pack("<HHIIHH", 3, 1, RATE, 4 * RATE, 4, 32)
    require(pos == len(raw) and bytes(chunks[b"fmt "]) in (fmt, fmt + bytes(2)), "float32_mono")
    data = chunks[b"data"]
    match(signature, samples=len(data) // 4, rate=RATE, pcm_sha256=sha(data))
    if b"fact" in chunks:
        require(bytes(chunks[b"fact"]) == struct.pack("<I", signature["samples"]), "wave_frames")
    pcm = np.frombuffer(data, "<f4")
    require(np.isfinite(pcm).all() and pcm.any(), "invalid_pcm")
    return pcm


def segments(record, pcm, expected):
    cursor = 0
    for index, (part, digest) in enumerate(zip(record["segments"], expected["sentence_sha256"], strict=True)):
        if index:
            require(pcm[cursor:cursor + GAP].tobytes() == bytes(GAP * 4), "changed_silence")
            cursor += GAP
        chunk = pcm[cursor:cursor + part["frames"]]
        require(chunk.any(), "empty_sentence")
        match(part, text=digest, pcm=sha(chunk), frames=len(chunk), leading_zeros=int(np.argmax(chunk != 0)))
        cursor += len(chunk)
    match(record, frames=len(pcm), pcm=expected["pcm_sha256"], nonzero=int(np.count_nonzero(pcm)),
          peak=float(np.max(np.abs(pcm))), leading_zeros=int(np.argmax(pcm != 0)))
    require(cursor == len(pcm) and math.isclose(record["rms"], float(np.sqrt(np.mean(pcm.astype("d") ** 2))),
                                              rel_tol=1e-12), "sentence_assembly")


def guard(proof, name, digest, wall):
    match(proof, status="pass", mode=name, receipt=digest, empty_group=True, return_code=0, limit=LIMIT)
    preview.numbers(proof, "samples concurrent rss physical combined", 1)
    require(proof["concurrent"] >= 2 and "reason" not in proof
            and max(proof["rss"], proof["physical"]) <= proof["combined"] <= LIMIT * 2**20, "guard_memory")
    elapsed = seconds(proof["elapsed"])
    require(wall <= elapsed <= 246 * 10**9, "guard_elapsed")
    initial, after = proof["initial"], proof["after"]
    swap, end = proof["swap_initial"], proof["swap_after"]
    for snapshot, (used, free, level), ram, backing in (
        (initial, swap, LIMIT + 3250, LIMIT + 250), (after, end, 3750, 2580),
    ):
        require(snapshot["ram"] >= ram and snapshot["diskpages"] >= backing and used >= 0 and free >= 810
                and level == 1 and preview.integer(snapshot["out"]), "guard_pressure")
    require(end[0] <= swap[0] and initial["out"] == after["out"], "guard_swap")
    return {
        "elapsed_ns": elapsed, "samples": proof["samples"], "max_processes": proof["concurrent"],
        "rss_bytes": proof["rss"], "physical_bytes": proof["physical"], "combined_bytes": proof["combined"],
        "limit_mib": LIMIT, "pressure": 1, "swap_growth_mib": 0, "new_swapouts": 0, "empty_group": True,
    }


def lifecycle(row, early):
    match(row, status="matched", mode="early" if early else "complete", playback=False, external_guard_required=True)
    preview.numbers(row, "started_ns admitted_ns startup_ns wall_ns coordinator_cpu_ns children_cpu_ns "
                         "published_after_recognition_ns", 1)
    stages = row["stages"]
    order = ("listen", "decode") if early else ("listen", "decode", "synthesize")
    require(stages.keys() == set(order), "stage_set")
    prior, ids, summary = row["admitted_ns"], set(), {}
    require(row["started_ns"] <= prior, "admission")
    for name in order:
        stage = stages[name]
        match(stage, exit_code=0)
        preview.numbers(stage, "pid launch_ns begin_ns end_ns reaped_ns process_cpu_ns "
                               "peak_rss_bytes peak_physical_bytes", 1)
        launch, begin, end, reap = (stage[k + "_ns"] for k in ("launch", "begin", "end", "reaped"))
        require(prior <= launch <= begin < end <= reap and stage["pid"] not in ids and "error" not in stage,
                "stage_overlap")
        require(max(stage["peak_rss_bytes"], stage["peak_physical_bytes"]) <= LIMIT * 2**20, "stage_memory")
        summary[name] = {
            "launch_to_begin_ns": begin - launch, "work_ns": end - begin, "reap_ns": reap - end,
            "cpu_ns": stage["process_cpu_ns"], "rss_bytes": stage["peak_rss_bytes"],
            "physical_bytes": stage["peak_physical_bytes"],
        }
        ids.add(stage["pid"])
        prior = reap
    heard = stages["listen"]
    publication = heard["recognized_ns"] + row["published_after_recognition_ns"]
    require(prior <= publication <= row["started_ns"] + row["wall_ns"], "publication_order")
    return summary


def recognition(row, signature, runtime):
    heard = row["stages"]["listen"]
    match(heard, runtime=runtime)
    cue, costs = heard["cue"], heard["recognition"]
    match(cue, tick_source="replay" if row["replay"] else "stream")
    d45.exact(cue, signature, ("input_samples", "input_pcm_sha256", "speech_sha256", "code", "asr_sha256"))
    preview.numbers(heard, "recognized_ns recognition_ns cue_ready_ns asr_setup_ns listener_setup_ns", 1)
    start = heard["recognized_ns"] - heard["recognition_ns"]
    match(row, startup_ns=start - row["admitted_ns"])
    match(costs, blocks=(signature["input_samples"] + 1279) // 1280)
    preview.numbers(costs, "over_80ms")
    push, peak, finish = (seconds(costs[k + "_s"]) for k in ("push", "max_push", "finish"))
    require(heard["begin_ns"] + heard["listener_setup_ns"] + heard["asr_setup_ns"] <= start
            and heard["recognized_ns"] + heard["cue_ready_ns"] <= heard["end_ns"]
            and seconds(cue["encoder_finish_s"]) <= heard["cue_ready_ns"]
            and 0 < peak <= push and push + finish <= heard["recognition_ns"]
            and costs["over_80ms"] <= costs["blocks"], "recognition_clocks")
    return {
        "startup": row["startup_ns"], "listener_setup": heard["listener_setup_ns"], "asr_setup": heard["asr_setup_ns"],
        "recognition": heard["recognition_ns"], "asr_push": push, "asr_finish": finish,
        "max_push": peak, "cue_ready": heard["cue_ready_ns"],
    }


def request(record, signature, decision):
    d45.exact(record, signature, ("prompt_sha256", "prompt_tokens", "code", "token_sha256", "generated_count",
                                 "status", "limited", "incomplete", *d45.IDENTITY[1:]))
    match(record, phrases=1, repeated_trigrams=0)
    values = {k: seconds(record[k + "_s"]) for k in (
        "first_token", "first_phrase", "decoder_setup", "decoder_active", "decoder_elapsed",
    )}
    require(0 < values["first_token"] <= values["first_phrase"] <= decision
            and 0 <= values["decoder_setup"] <= values["decoder_active"] <= values["decoder_elapsed"]
            <= values["first_phrase"], "decode_clocks")
    return values


def complete(row, signature, runtime):
    listen, decode, spoken = (row["stages"][name] for name in ("listen", "decode", "synthesize"))
    match(spoken, runtime=runtime, samples=signature["samples"], pcm_sha256=signature["pcm_sha256"])
    preview.numbers(decode, "decode_start_ns", 1)
    preview.numbers(spoken, "voice_warm_ns synthesis_start_ns pcm_verified_ns", 1)
    native = decode["request"]
    preview.numbers(native, "decision_ns", 1)
    measured = request(native, signature, native["decision_ns"])
    start, origin = decode["decode_start_ns"], listen["recognized_ns"]
    require(decode["begin_ns"] + decode["language_setup_ns"] <= start
            and start + native["decision_ns"] <= decode["end_ns"], "decision_order")
    delivery = spoken["delivery"]
    match(delivery, sample_rate=RATE, cancelled=False, backpressure=False, phrase_count=1, synth_count=1)
    generation, elapsed, offer, submit, synth, pcm, nonzero, wall, duration = (
        seconds(delivery[k + "_s"]) for k in (
            "generation", "first_elapsed", "first_offer", "first_submit", "first_synth", "first_pcm",
            "first_nonzero_pcm", "wall", "synthesis",
        )
    )
    voice = spoken["synthesis_start_ns"]
    require(generation == elapsed <= offer <= submit <= synth <= pcm == nonzero <= wall
            and abs(pcm - synth - duration) <= 1 and spoken["begin_ns"] + spoken["voice_warm_ns"] <= voice
            and voice + wall <= spoken["pcm_verified_ns"] <= spoken["end_ns"], "delivery_order")
    offsets = {
        "decode_start": start - origin, "first_token": start - origin + measured["first_token"],
        "offer": start - origin + measured["first_phrase"], "first_nonzero_pcm": voice - origin + nonzero,
    }
    require(encoded(offsets) == encoded(row["after_recognition_ns"]), "cold_offsets")
    return offsets | {
        "decision": start - origin + native["decision_ns"], "decoder_elapsed": measured["decoder_elapsed"],
        "decoder_active": measured["decoder_active"], "voice_warm": spoken["voice_warm_ns"],
        "synthesis": duration, "synthesis_start": voice - origin,
        "verified_pcm": spoken["pcm_verified_ns"] - origin,
    }


def trials(decode, signature, pcm):
    runs = decode["runs"]
    match(decode, output_run_index=3)
    preview.numbers(decode, "voice_warm_ns pcm_verified_ns", 1)
    require(len(runs) == len(d45.ORDER) and encoded(decode["request"]) == encoded(runs[3]["decoder"]),
            "exported_preview")
    prior = decode["begin_ns"] + decode["language_setup_ns"] + decode["voice_warm_ns"]
    result = []
    extra = {"warmup", "origin_ns", "private_first_nonzero_ns", "decoder"}
    for index, (trial, mode) in enumerate(zip(runs, d45.ORDER, strict=True)):
        match(trial, mode=mode, warmup=index == 0, status="accepted", terminal="stop",
              code=signature["code"], prompt=signature["prompt_sha256"], tokens=signature["token_sha256"],
              text=signature["text_sha256"], generated=signature["generated_count"])
        require("row" not in trial, "unexpected_request_index")
        native = {k: v for k, v in trial.items() if k not in extra}
        preview.check_trial(native | {"row": index}, (index, signature["code"], mode))
        measured = request(trial["decoder"], signature, trial["decision_ns"])
        preview.numbers(trial, "origin_ns private_first_nonzero_ns", 1)
        require(prior <= trial["origin_ns"] and trial["first_id_ns"] <= measured["first_token"], "warm_clock")
        prior = trial["origin_ns"] + trial["wall_ns"]
        audio_row, work = trial["audio"], trial["work"]
        segments(audio_row, pcm, signature)
        require(audio_row["segments"] == runs[0]["audio"]["segments"]
                and (trial["offer_after"] is not None) == (mode == "preview")
                and len(work) == (1 if mode == "whole" else len(signature["sentence_sha256"]))
                and work[0]["end_ns"] == trial["private_first_nonzero_ns"], "warm_synthesis")
        timing = {key: trial[key + "_ns"] for key in (
            "first_id", "decision", "private_first_nonzero", "decoder_step", "wall", "cpu",
        )}
        timing.update({key: audio_row[key + "_ns"] for key in (
            "first_nonzero_ready", "projected_first_nonzero", "projected_stall",
        )})
        timing.update({key: sum(w[key + "_ns"] for w in work) for key in (
            "create", "decoder_overlap", "thread_cpu",
        )})
        timing.update(measured)
        timing["release_after_decision"] = timing["first_nonzero_ready"] - timing["decision"]
        result.append({
            "mode": mode, "warmup": index == 0, "offer_after": trial["offer_after"], "ns": timing,
            "generated_frames": sum(w["generated_frames"] for w in work),
            "discards": sum(w["discard_ns"] is not None for w in work),
        })
    require(prior <= decode["pcm_verified_ns"] <= decode["end_ns"], "warm_publication")
    return result


def warm_summary(rows):
    pairs = []
    for indices in ([1, 2, 3], [6, 5, 4]):
        whole, split, early = (rows[index]["ns"] for index in indices)
        pairs.append({
            "indices": indices, "split_minus_whole_ns": difference(split, whole),
            "preview_minus_split_ns": difference(early, split), "preview_minus_whole_ns": difference(early, whole),
        })
    medians = {
        mode: median(row["ns"]["first_nonzero_ready"] for row in rows[1:] if row["mode"] == mode)
        for mode in MODES
    }
    return {
        "origin": "fresh_generator_stream", "warmup_excluded_index": 0, "exported_preview_index": 3,
        "trials": rows, "paired": pairs, "median_first_nonzero_ready_ns": medians,
    }


def loader(decode, authority):
    match(decode, context=CONTEXT)
    proof = decode["loader"]
    match(proof, study="D42", plan_sha256=sha(read(d42.PLAN)), slim_parity_blob=d42.PARITY,
          input_pcm_sha256=d42.SMOKE, limit_restored=True, cache_limit_bytes=d42.CACHE_BYTES)
    comparison = proof["comparison"]
    d45.exact(comparison, authority, d46.CHECKS)
    preview.numbers(comparison, "reference_ns load_and_compare_ns metal_peak_bytes", 1)
    preview.numbers(decode, "language_setup_ns", 1)
    match(proof["loaded"], peak_active_bytes=comparison["metal_peak_bytes"])
    for point in ("before_serving", "after_release", "after_clear"):
        preview.numbers(proof[point], "active_bytes cache_bytes peak_active_bytes")
        require(proof[point]["peak_active_bytes"] >= proof[point]["active_bytes"], "allocator_peak")
    require(comparison["reference_ns"] + comparison["load_and_compare_ns"] <= decode["language_setup_ns"],
            "loader_clocks")
    return {
        "language_setup": decode["language_setup_ns"], "reference": comparison["reference_ns"],
        "load_and_compare": comparison["load_and_compare_ns"],
    }


def run_summary(row, guard_report, signature, runtime, authority, pcm):
    early = row["mode"] == "early"
    stages = lifecycle(row, early)
    decode = row["stages"]["decode"]
    elapsed = recognition(row, signature, runtime) | loader(decode, authority)
    published = row["published_after_recognition_ns"]
    admitted_publish = published + row["stages"]["listen"]["recognized_ns"] - row["admitted_ns"]
    elapsed.update(
        published_from_recognition=published, published_from_admission=admitted_publish,
        published_from_start=admitted_publish + row["admitted_ns"] - row["started_ns"],
        coordinator_cpu=row["coordinator_cpu_ns"], children_cpu=row["children_cpu_ns"], wall=row["wall_ns"],
    )
    result = {
        "guard": guard_report, "stages": stages, "ns": elapsed,
        "blocks": row["stages"]["listen"]["recognition"]["blocks"],
        "over_80ms": row["stages"]["listen"]["recognition"]["over_80ms"],
        "metal_load_peak_bytes": decode["loader"]["comparison"]["metal_peak_bytes"],
        "mlx": {point: {key: decode["loader"][point][key] for key in ("active_bytes", "cache_bytes", "peak_active_bytes")}
                for point in ("before_serving", "after_release", "after_clear")},
    }
    if early:
        match(decode, runtime=runtime, pcm_sha256=signature["pcm_sha256"], samples=len(pcm))
        result["warm"] = warm_summary(trials(decode, signature, pcm))
        elapsed["voice_warm"] = decode["voice_warm_ns"]
    else:
        elapsed.update(complete(row, signature, runtime))
    return result


def verify_run(root, name, signature, runtime, authority):
    raw = read(root / name / "model.json")
    guard_raw = read(root / f"{name}_guard.json")
    row, digest = parse(raw), sha(raw)
    proof = guard(parse(guard_raw), name, digest, row["wall_ns"])
    require(encoded(row["signature"]) == encoded(signature), "changed_signature")
    wave = read(root / name / "reply.wav", 4 * signature["samples"] + 65536)
    summary = run_summary(row, proof, signature, runtime, authority, audio(wave, signature))
    summary.update(receipt_sha256=digest, guard_sha256=sha(guard_raw))
    return row, summary


def registration():
    d46_pin, d45_pin, baseline = d46.protocol()
    spec = parse(read(d45.PLAN))
    sources = parse(read(Path("experiments/decode/sentence_preview/plan.json")))["sources"]
    for name in ("scripts/v6_sentence_preview.py", "scripts/v6_sentence_preview_record.py"):
        require(sha(read(Path(name))) == sources[name], "preview_source")
    raw = read(Path("experiments/reasoning/audio_repair/slim_format_parity_result.json"))
    require(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == d42.PARITY, "slim_authority")
    authority = parse(raw)["guard"]["report"]
    original = parse(read(d42.PLAN))
    match(authority, checkpoint=original["checkpoint_sha256"], reference_pin=original["reference_pin"])
    runtime = spec["sources"]["experiments/encoder_v6/spoken_runtime.json"]
    return d45_pin, d46_pin, baseline, runtime, authority


def collect():
    d45_pin, d46_pin, baseline, runtime, authority = registration()
    anchor = read(d45.OUTPUT / "stream/model.json")
    args = SimpleNamespace(reference_sha256=sha(anchor), mode="complete")
    signature = d45.reference(anchor, args, d45_pin, baseline)
    match(signature, eligible=True)
    common = {
        "verifier_sha256": sha(read(Path(__file__))), "public_inputs": 1, "pcm_sha256": signature["pcm_sha256"],
        "samples": signature["samples"], "sample_rate": RATE, "signature_sha256": sha(encoded(signature)),
        "matched": True, "promotion": False, "live_latency_claim": False,
    }
    serial = common | {
        "study": "D45", "plan_sha256": d45_pin, "order": list(NAMES), "runs": {},
        "admission_holds": {"replay": 1, "measured": 0, "source": "operator_attestation"},
    }
    previous, original = None, None
    for name in NAMES:
        row, summary = verify_run(d45.OUTPUT, name, signature, runtime, authority)
        match(row, study="D45", plan_sha256=d45_pin, replay=name == "replay",
              reference_sha256=previous, mode="early" if name == "early" else "complete")
        if name == "stream":
            require(summary["receipt_sha256"] == args.reference_sha256, "changed_anchor")
            original = row["stages"]["decode"]
        previous = summary["receipt_sha256"]
        serial["runs"][name] = summary
    serial["replay_minus_stream_ns"] = difference(serial["runs"]["replay"]["ns"], serial["runs"]["stream"]["ns"])
    serial["warm"] = serial["runs"]["early"].pop("warm")
    return serial, abba(common, d46_pin, args.reference_sha256, original, signature, runtime, authority)


def abba(common, plan, anchor, original, signature, runtime, authority):
    table, previous, rows, runs, pairs = None, anchor, [], {}, []
    for i, (name, arm) in enumerate(zip(ABBA, d46.ORDER, strict=True)):
        row, summary = verify_run(d46.OUTPUT, name, signature, runtime, authority)
        match(row, study="D46", index=i, arm=arm, mode="complete", replay=False, plan_sha256=plan,
              d45_sha256=anchor, previous_sha256=previous)
        decode = row["stages"]["decode"]
        table = d46.audit(decode, original, arm, table)
        clocks = d46.clocks(row)
        require(encoded(clocks) == encoded(row["elapsed_ns"]), "D46_clocks")
        summary["ns"].update(clocks)
        summary.update(arm=arm, checkpoint_bytes=decode["checkpoint_bytes"],
                       cpu_reference_payload_bytes=decode["cpu_reference_payload_bytes"],
                       cpu_reference_postcast_bytes=decode["cpu_reference_postcast_bytes"])
        runs[name] = summary
        rows.append(row)
        previous = summary["receipt_sha256"]
        if i % 2:
            pair = d46.comparison(rows[i - 1], row, rows[0]["elapsed_ns"]["reference"])
            require(encoded(pair) == encoded(row["pair"]), "D46_pair")
            first, second = ("a1", "b1") if i == 1 else ("a2", "b2")
            delta = difference(runs[first]["ns"], runs[second]["ns"])
            d45.exact(delta, pair["reference_minus_sealed_ns"], clocks)
            memory = runs[first]["guard"]["combined_bytes"] - runs[second]["guard"]["combined_bytes"]
            pairs.append({
                "reference": first, "sealed": second, "reference_minus_sealed_ns": delta,
                "combined_peak_delta_bytes": memory,
                "uses_if_prep_charged_separately": pair["uses_if_prep_charged_separately"],
            })
        else:
            require("pair" not in row, "early_pair")
    return common | {
        "study": "D46", "plan_sha256": plan, "d45_sha256": anchor, "order": list(ABBA),
        "runs": runs, "pairs": pairs, "admission_holds": 0, "initial_reference_ns": runs["a1"]["ns"]["reference"],
        "digest_table_bytes": len(encoded(table)), "digest_table_sha256": sha(encoded(table)),
        "screen": all(pair["reference_minus_sealed_ns"][key] > 0 for pair in pairs
                      for key in ("published_from_recognition", "published_from_start")),
    }


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = cli.parse_args(argv)
    os.chdir(d45.ROOT)
    for plan, result in zip((d45.PLAN, d46.PLAN), collect(), strict=True):
        path = plan.with_name("result.json")
        raw = preview.encode(result)
        if args.write:
            write_once(path, raw)
        require(read(path) == raw, "aggregate_mismatch")
        print(result["study"], "verified", sha(raw))


if __name__ == "__main__":
    main()
