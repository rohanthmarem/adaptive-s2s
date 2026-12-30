from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import median

from scripts import decode_d45_results as audit
from scripts import decode_d47 as paced
from scripts.decode_d45_results import d42, d45, match, parse, preview, read
from scripts.reasoning_audio_repair.common import encoded, pin, require, sha, write_once


PLAN_SHA = "ec334602a25ba93970f2e16eb5785068c61909c3411f812f83f88a0975bda261"
GUARD = Path("out/encoder_v6/voice_pace30.py")
GUARD_SHA = "b6fab98d8647ca9c2f3d0acf52c6b9cd54d3990e14df47ae535ed648829b7577"
RESULT = paced.PLAN.with_name("result.json")
TICK = 80_000_000
DUE = [TICK * i for i in range(1, 63)] + [4_980_000_000]
ORDER = ("whole", "whole", "split", "preview", "preview", "split", "whole")
PAIRS = ([1, 2, 3], [6, 5, 4])


def registration():
    contract = paced.registration()
    require(contract.plan == PLAN_SHA and contract.baseline["input_samples"] == 79_680
            and d45.ORDER == ORDER and tuple(map(list, paced.PAIRS)) == PAIRS, "changed_protocol")
    require(sha(read(GUARD)) == GUARD_SHA, "changed_guard")
    return contract


def guard(proof, digest, wall):
    match(proof, mode="pace", receipt=digest, status="pass", return_code=0, empty_group=True, limit=6144)
    preview.numbers(proof, "samples concurrent rss physical combined", 1)
    elapsed = audit.seconds(proof["elapsed"])
    require("reason" not in proof and wall <= elapsed <= 246_000_000_000, "guard_elapsed")
    require(max(proof["rss"], proof["physical"]) <= proof["combined"] <= paced.CAP_BYTES, "guard_memory")
    before, after = proof["initial"], proof["after"]
    initial, final = proof["swap_initial"], proof["swap_after"]
    for host, (used, free, level), ram, backing in (
        (before, initial, 9394, 6394), (after, final, 3750, 2580),
    ):
        require(host["ram"] >= ram and host["diskpages"] >= backing and preview.integer(host["out"])
                and free >= 810 and used >= 0 and level == 1, "guard_pressure")
    require(final[0] <= initial[0] and after["out"] == before["out"], "guard_swap")
    return {
        "elapsed_ns": elapsed, "samples": proof["samples"], "max_processes": proof["concurrent"],
        "rss_bytes": proof["rss"], "physical_bytes": proof["physical"], "combined_bytes": proof["combined"],
        "limit_mib": 6144, "pressure": 1, "new_swapouts": 0, "swap_growth_mib": 0, "empty_group": True,
    }


def host(point):
    keys = ("rss", "physical", "peak_rss", "peak_physical")
    match(point, pressure=1)
    preview.numbers(point, " ".join(keys), 1)
    require(max(point[k] for k in keys) <= paced.CAP_BYTES, "process_cap")
    return {k: point[k] for k in keys}


def mlx(point):
    keys = ("active_bytes", "cache_bytes", "peak_active_bytes")
    preview.numbers(point, " ".join(keys))
    require(point["active_bytes"] <= point["peak_active_bytes"], "mlx_peak")
    return {k: point[k] for k in keys}


def cleared(point):
    before = mlx(point["mlx"])
    after = mlx(point["cleared"])
    match(after, cache_bytes=0)
    return {"pre_clear": before, "post_clear": after}


def startup(model, contract):
    setup = {k: model[k + "_ns"] for k in ("input_read", "listener_setup", "voice_warm")}
    preview.numbers(setup, " ".join(setup), 1)
    decode = model["decode"]
    match(decode, digest_table_bytes=contract.table_bytes, digest_table_sha256=contract.table,
          cpu_reference_payload_bytes=0, cpu_reference_postcast_bytes=0, checkpoint_bytes=1_746_942_600)
    setup.update(audit.loader(decode, contract.authority))
    preview.numbers(decode, "checkpoint_hash_ns", 1)
    setup["checkpoint_hash"] = decode["checkpoint_hash_ns"]
    require(setup["checkpoint_hash"] + setup["reference"] + setup["load_and_compare"] <= setup["language_setup"],
            "language_setup")
    resident = model["memory"]
    points = {k: host(resident[k]) for k in (
        "registered", "listener_loaded", "language_loaded", "before_turns", "released"
    )}
    metal = {k: mlx(decode["loader"][k]) for k in ("before_serving", "after_release", "after_clear")}
    match(metal["after_clear"], cache_bytes=0)
    require(metal["after_clear"]["active_bytes"] <= d42.CACHE_BYTES, "retained_decoder")
    metal["before_turns"] = cleared(resident["before_turns"])
    return setup, points, metal


def arrivals(trace):
    preview.numbers(trace, "asr_begin_ns asr_setup_ns asr_finish_ns asr_close_ns setup_to_capture_ns "
                           "finish_begin_ns recognized_ns cue_ns closed_ns capture_cpu_ns turn_cpu_ns")
    require(len(trace["blocks"]) == len(DUE), "block_count")
    previous = 0
    pushes, asr, late, queued, pending, slow = [], [], [], [], [], []
    for i, (due, (start, end, cost)) in enumerate(zip(DUE, trace["blocks"], strict=True)):
        require(all(preview.integer(v) for v in (start, end, cost)) and start >= max(previous, due)
                and start + cost <= end, "block_order")
        pushes.append(end - start)
        asr.append(cost)
        late.append(start - due)
        queued.append(sum(deadline <= start for deadline in DUE[i + 1:]))
        pending.append(sum(deadline <= end for deadline in DUE[i + 1:]))
        if end - start > TICK:
            slow.append({"index": i, "push_ns": end - start, "asr_ns": cost, "other_ns": end - start - cost,
                         "late_ns": start - due, "pending": pending[-1]})
        previous = end
    finish, recognized, cue, closed = (trace[k + "_ns"] for k in ("finish_begin", "recognized", "cue", "closed"))
    require(previous <= finish <= recognized <= cue <= closed <= trace["request_ns"]
            and trace["asr_finish_ns"] <= recognized - finish and trace["asr_close_ns"] <= closed - cue
            and trace["asr_setup_ns"] + trace["asr_begin_ns"] <= trace["setup_to_capture_ns"], "capture_clocks")
    counters = {
        "over_80ms": len(slow), "late_starts_over_80ms": sum(t > TICK for t in late),
        "max_queued_behind_current": max(queued), "max_pending_after_push": max(pending),
    }
    work = {k: trace[k + "_ns"] for k in (
        "asr_setup", "asr_begin", "asr_finish", "asr_close", "setup_to_capture", "capture_cpu", "turn_cpu"
    )}
    work.update(
        push=sum(pushes), asr_push=sum(asr), listener_and_dispatch=sum(pushes) - sum(asr),
        max_push=max(pushes), max_asr_push=max(asr), max_lateness=max(late), final_lateness=late[-1],
        backlog_at_end=previous - DUE[-1], finish=recognized - finish, end_to_recognition=recognized - DUE[-1],
        cue=cue - recognized, close=closed - cue, close_to_request=trace["request_ns"] - closed,
    )
    work["asr_total"] = sum(work[k] for k in ("asr_setup", "asr_begin", "asr_push", "asr_finish", "asr_close"))
    distribution = {"blocks": len(DUE), "slow": slow, "asr_over_80ms": sum(t > TICK for t in asr)}
    for name, values in (("push", pushes), ("asr", asr), ("lateness", late)):
        distribution[name + "_p50_ns"] = median(values)
        distribution[name + "_p95_ns"] = sorted(values)[(95 * len(values) - 1) // 100]
    return counters, work, distribution


def delivery(trace, contract, wave):
    cue, decoder, row = trace["cue"], trace["decoder"], trace["delivery"]
    signature = contract.baseline | {
        "asr_sha256": cue["asr_sha256"], **{k: decoder[k] for k in d45.IDENTITY[1:]},
    }
    require(pin(signature) == contract.signature, "response_signature")
    match(signature, eligible=True)
    match(cue, tick_source="stream")
    d45.exact(cue, signature, ("code", "input_samples", "input_pcm_sha256", "speech_sha256"))
    match(row, status="accepted", native_status="candidate", terminal="stop", prompt=signature["prompt_sha256"],
          tokens=signature["token_sha256"], text=signature["text_sha256"], generated=signature["generated_count"])
    index, mode = trace["index"], trace["mode"]
    preview.check_trial(row | {"row": index}, (index, signature["code"], mode))
    active = audit.request(decoder, signature, row["decision_ns"])
    jobs, audio = row["work"], row["audio"]
    require(len(jobs) == (1 if mode == "whole" else len(signature["sentence_sha256"]))
            and (row["offer_after"] is not None) == (mode == "preview")
            and row["first_id_ns"] <= active["first_token"], "wrong_route")
    raw = read(wave, cap=signature["samples"] * 4 + 65536)
    match(trace, wave_sha256=sha(raw))
    pcm = audit.audio(raw, signature)
    audit.segments(audio, pcm, signature)
    rendered = {
        "wave_sha256": sha(raw), "pcm_sha256": sha(pcm), "samples": len(pcm), "rate": audit.RATE,
        "segments": [{k: part[k] for k in ("pcm", "frames", "leading_zeros")} for part in audio["segments"]],
        "queue_releases_ns": list(audio["release_ns"]), "nonzero": audio["nonzero"],
    }
    origin = trace["request_ns"]
    release = origin + audio["release_ns"][0]
    decision = origin + row["decision_ns"]
    active.update(
        request_to_first_id=row["first_id_ns"], request_to_decision=row["decision_ns"],
        decision_to_ready=release - decision, request_to_ready=release - origin,
        request_to_private_pcm=jobs[0]["end_ns"], request_wall=row["wall_ns"], request_cpu=row["cpu_ns"],
        decoder_step=sum(end - start for start, end in row["steps_ns"]),
        create=sum(job["create_ns"] for job in jobs), tts_cpu=sum(job["thread_cpu_ns"] for job in jobs),
        decoder_overlap=sum(job["decoder_overlap_ns"] for job in jobs),
        recognition_to_ready=release - trace["recognized_ns"], capture_to_ready=release,
        setup_to_ready=release + trace["setup_to_capture_ns"], end_to_decision=decision - DUE[-1],
        end_to_ready=release - DUE[-1], projected_stall=audio["projected_stall_ns"],
        end_to_projected_first_nonzero=release - DUE[-1] + audio["leading_zeros"] * 10**9 // audit.RATE,
        end_to_last_release=origin + audio["release_ns"][-1] - DUE[-1],
    )
    return active, rendered


def summary(rows):
    pairs = []
    for indices in PAIRS:
        whole, split, previewed = [rows[i]["ns"] for i in indices]
        pairs.append({
            "indices": indices,
            "split_minus_whole_ns": audit.difference(split, whole),
            "preview_minus_whole_ns": audit.difference(previewed, whole),
            "preview_minus_split_ns": audit.difference(previewed, split),
        })
    medians = {}
    for mode in ("whole", "split", "preview"):
        a, b = [row["ns"] for row in rows[1:] if row["mode"] == mode]
        medians[mode] = {key: (a[key] + b[key]) / 2 for key in a}
    return {"first": rows[0], "warm": rows[1:], "warm_median_ns": medians, "paired": pairs}


def replay(model, contract, folder):
    match(model, study="D47", status="matched", plan_sha256=contract.plan, runtime=contract.runtime,
          table_receipt_sha256=contract.anchor, signature_sha256=contract.signature,
          playback=False, promotion=False, live_latency_claim=False, external_guard_required=True)
    preview.numbers(model, "process_cpu_ns first_admitted_to_ready_ns wall_ns preflight_ns", 1)
    preview.numbers(model, "children_cpu_ns")
    require("error" not in model and len(model["runs"]) == len(ORDER), "incomplete_run")
    setup, points, metal = startup(model, contract)
    base = metal["before_turns"]["post_clear"]["active_bytes"]
    earliest = sum(setup[k] for k in ("input_read", "listener_setup", "language_setup", "voice_warm"))
    files = [folder / f"{i}-{mode}.wav" for i, mode in enumerate(ORDER)]
    require(set(folder.iterdir()) == set(files) and len({p.stat().st_ino for p in files}) == len(files),
            "reply_files")
    rows, evidence = [], []
    for index, (trace, mode, path) in enumerate(zip(model["runs"], ORDER, files, strict=True)):
        match(trace, index=index, mode=mode, released_streams=index + 1, asr_closed=True,
              signature_sha256=contract.signature)
        preview.numbers(trace, "request_ns admitted_to_capture_ns verified_ns", 1)
        counters, elapsed, queue = arrivals(trace)
        timing, output = delivery(trace, contract, path)
        origin = trace["admitted_to_capture_ns"]
        require(origin >= earliest + trace["setup_to_capture_ns"]
                and trace["verified_ns"] >= trace["request_ns"] + timing["request_wall"]
                and elapsed["turn_cpu"] >= elapsed["capture_cpu"] + timing["request_cpu"], "turn_order")
        earliest = origin + trace["verified_ns"]
        memory = trace["memory"]
        snapshots = {k: host(memory[k]) for k in ("asr_loaded", "asr_closed", "after_turn")}
        retained = cleared(memory["after_turn"])
        delta = retained["post_clear"]["active_bytes"] - base
        match(trace, retained_mlx_delta_bytes=delta)
        require(delta <= d42.CACHE_BYTES, "retained_state")
        require(trace["delivery"]["audio"]["segments"] == model["runs"][0]["delivery"]["audio"]["segments"],
                "segment_identity")
        evidence.append({
            "index": index, "mode": mode, "queue": queue, "audio": output, "memory": snapshots,
            "mlx": retained, "retained_mlx_delta_bytes": delta, "released_streams": index + 1,
        })
        rows.append({
            "index": index, "mode": mode, "offer_after": trace["delivery"]["offer_after"],
            "ns": elapsed | timing, **counters,
        })
    require(earliest + model["preflight_ns"] <= model["wall_ns"]
            and sum(row["ns"]["turn_cpu"] for row in rows) <= model["process_cpu_ns"], "total_time")
    start = model["runs"][0]["admitted_to_capture_ns"]
    first = start + rows[0]["ns"]["capture_to_ready"]
    match(model, first_admitted_to_ready_ns=first)
    recalculated = summary(rows)
    require(encoded(recalculated) == encoded(model["summary"]), "summary_mismatch")
    clocks = {k: model[k + "_ns"] for k in ("wall", "preflight", "process_cpu", "children_cpu")}
    return {
        "study": "D47", "matched": True, "order": list(ORDER), "public_inputs": 1, "turns": len(rows),
        "input_samples": contract.baseline["input_samples"], "input_rate": 16000, "input_end_ns": DUE[-1],
        "primary_ns": "end_to_ready", "origin": "scheduled_end_of_input", "ready": "queue_release",
        "playback": False, "promotion": False, "live_latency_claim": False, "quality_claim": False,
        "generated_count": contract.baseline["generated_count"], "prompt_tokens": contract.baseline["prompt_tokens"],
        "pcm_sha256": contract.baseline["pcm_sha256"], "samples": contract.baseline["samples"],
        "sample_rate": audit.RATE, "signature_sha256": contract.signature,
        "plan_sha256": contract.plan, "runtime_sha256": contract.runtime, "table_receipt_sha256": contract.anchor,
        "digest_table_sha256": contract.table, "digest_table_bytes": contract.table_bytes,
        "first_admitted_to_ready_ns": first, "startup_ns": setup | {"admitted_to_capture": start},
        "total_ns": clocks, "summary": recalculated, "evidence": evidence, "memory": points, "mlx": metal,
        "push_percentile_method": "nearest_rank_per_turn", "slow_threshold_ns": TICK,
        "warm_pushes": len(DUE) * (len(rows) - 1),
        "warm_over_80ms": sum(row["over_80ms"] for row in rows[1:]),
        "warm_asr_over_80ms": sum(row["queue"]["asr_over_80ms"] for row in evidence[1:]),
        "warm_projected_stalls": sum(row["ns"]["projected_stall"] > 0 for row in rows[1:]),
        "warm_max_projected_stall_ns": max(row["ns"]["projected_stall"] for row in rows[1:]),
    }


def collect():
    contract = registration()
    root = paced.OUTPUT / "pace"
    raw, proof = read(root / "model.json"), read(paced.OUTPUT / "pace_guard.json")
    model = parse(raw)
    require(raw == encoded(model) + b"\n", "noncanonical_model")
    checked = guard(parse(proof), sha(raw), model["wall_ns"])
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
    os.chdir(paced.ROOT)
    raw = preview.encode(collect())
    if args.write:
        write_once(RESULT, raw)
    require(read(RESULT) == raw, "aggregate_mismatch")
    print("D47 verified", sha(raw))


if __name__ == "__main__":
    main()
