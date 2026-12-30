from __future__ import annotations

from scripts.decode_d55.audit import chronology, final_trace
from scripts.decode_d55.score import validate_identity
from scripts.reasoning_audio_repair.common import check_id

from . import ARMS, CAPACITIES, PERIOD, RATE, TICK, pin, protocol, require
from .score import endpoints


def cost(value):
    require(type(value) is int and value >= 0, "invalid CPU time")


def callbacks(row, finished):
    events, lane = row["updates"], row["lane"]
    updates = []
    previous = 0
    for i, packet in enumerate(row["packets"]):
        if "ready" in packet and packet["samples"] - previous >= RATE:
            previous = packet["samples"]
            updates.append((i, previous, False))
    if finished:
        updates.append((len(row["packets"]) - 1, row["samples"], True))
    require(len(events) == len(updates), "native cadence")
    for j, ((index, n, stop), event) in enumerate(zip(updates, events, strict=True), 1):
        require(event["samples"] == n and event["sequence"] == j and event["stop"] is stop, "watermark")
        lines = event["lines"]
        for text, complete in lines:
            check_id(text)
            require(complete is stop, "completion")
        cost(event["cpu"])
        if stop:
            begin, end, _ = lane["stages"]["finish"]
            chronology(begin, event["start"], event["end"], event["published"], end)
        else:
            _, begin, end, _ = lane["calls"][index]
            chronology(begin, event["start"], event["end"], end, event["published"],
                       row["packets"][index]["ready"])


def ownership(row, cap, completed):
    packets, log = row["packets"], row["lane"]
    calls = log["calls"]
    due = endpoints(row["samples"], row["origin"])
    require(0 < len(packets) <= len(due) and len(calls) == len(packets) - int(not completed)
            and (not completed or len(packets) == len(due)), "packet coverage")
    peak = 0
    prior_front = prior_service = retired = row["origin"]
    ready_prefix = 0
    for seq, p in enumerate(packets):
        last = seq == len(packets) - 1
        refused = last and not completed
        depth = p["depth"]
        start = seq - depth
        require(type(depth) is int and 0 <= depth <= min(cap, seq)
                and (p["seq"], p["slot"], p["oldest"]) == (seq, seq % (cap + 1), start if depth else None)
                and p["samples"] == min(row["samples"], (seq + 1) * TICK) and p["due"] == due[seq],
                "ticket or deadline")
        check_id(p["pcm"])
        chronology(max(prior_front, due[seq]), p["start"], p["check"], p["retired"], row["closed"])
        chronology(retired, p["retired"])
        retired = p["retired"]
        if seq > cap:
            chronology(packets[seq - cap - 1]["retired"], p["start"])
        if start:
            chronology(packets[start - 1]["retired"], p["check"])
        if depth:
            chronology(p["check"], packets[start]["retired"])
        saturated = depth == cap
        late_submit = saturated and row["arm"] == "listen"
        require(saturated == ("wait" in p) and (not refused or saturated), "pressure check")
        if saturated:
            wait, wake = p["wait"]
            cost(p["wait_cpu"])
            chronology(p["check"], wait, wake)
            if refused:
                chronology(wake, log["refused_ns"], log["closing"])
                chronology(due[seq] + PERIOD, log["refused_ns"])
            else:
                chronology(wake, p["submit"], due[seq] + PERIOD)
                chronology(packets[start]["ready"], packets[start]["retired"], p["submit"])
        if not refused or late_submit:
            chronology(p["check"], p["listener_begin"], p["listener"], p["retired"])
            if p["samples"] < row["samples"]:
                check_id(p["score"])
            else:
                require(p["score"] is None, "partial tail cue")
            if late_submit:
                chronology(p["listener"], wait)
            else:
                chronology(p["submit"], p["listener_begin"])
        else:
            require(not {"listener_begin", "listener", "score"}.intersection(p), "unexpected listener")
        if refused:
            require(not {"submit", "entered", "ready", "front"}.intersection(p), "refusal dispatched")
            continue
        chronology(p["check"], p["submit"], p["front"], p["retired"])
        chronology(p["listener"], p["front"])
        prior_front = p["front"]
        peak = max(peak, 1 + sum(old["retired"] > p["submit"] for old in packets[start:seq]))
        call = calls[seq]
        require(len(call) in (1, 4) and p["submit"] == call[0], "call record")
        if "entered" in p:
            chronology(p["submit"], p["entered"], p["retired"])
            if not completed:
                chronology(p["entered"], log["refused_ns"])
        if len(call) == 4:
            _, begin, end, cpu = call
            cost(cpu)
            chronology(max(prior_service, p["entered"]), begin, end, p["retired"])
            prior_service = end
        if "ready" in p:
            require(len(call) == 4 and seq == ready_prefix, "unpublished predecessor")
            chronology(call[2], p["ready"], p["retired"])
            prior_service = p["ready"]
            ready_prefix += 1
        else:
            require(not completed and p["retired"] >= log["refused_ns"], "lost owner work")
    require(1 <= peak == log["peak_reserved"] <= cap, "permits")
    return ready_prefix, prior_service


def inspect_capture(row, cap):
    log = row["lane"]
    stages = log["stages"]
    packets = row["packets"]
    ok = row["outcome"] == "complete"
    require(row["arm"] in ARMS and row["outcome"] in ("complete", "refused")
            and cap in CAPACITIES.values() and log["arm"] == "worker"
            and log["buffers"] == cap + 1 and log["bytes"] == 4 * TICK * (cap + 1)
            and all(log[k] is True for k in ("joined", "released", "separate_thread"))
            and log["occupied_after_close"] == 0, "owner integrity")
    require(set(stages) == {"load", "begin", "close"} | ({"finish"} if ok else set()), "owner stages")
    for begin, end, cpu in stages.values():
        chronology(begin, end)
        cost(cpu)
    chronology(row["start"], *stages["load"][:2], *stages["begin"][:2], row["origin"],
               log["closing"], *stages["close"][:2], log["closed"], row["closed"])
    count, last_service = ownership(row, cap, ok)
    callbacks(row, ok)
    last = packets[-1]
    if last["samples"] == row["samples"]:
        chronology(last["start"], row["sealed"], last["check"])
    else:
        require("sealed" not in row, "premature EOF")
    identity = row["identity"]
    check_id(identity["input"])
    if ok:
        require(count == log["completed"] == len(packets) and log["pcm_sha256"] == identity["input"]
                and log["suppressed"] == 0 and "refused_ns" not in log, "ASR coverage")
        chronology(last["front"], row["finish_begin"], log["drain_begin_ns"], last["retired"],
                   log["drained_ns"], *stages["finish"][:2], row["recognized"], row["cue_ready"], log["closing"])
        check_id(identity["final_asr"])
        check_id(identity["aligned_words"])
        if row["alignment"] == "ok":
            require("failure" not in log and identity["aligned_words"] == log["words_sha256"]
                    and row["word_count"] > 0 and type(identity["hard_code"]) is int
                    and 0 <= identity["hard_code"] < 4, "alignment")
            check_id(identity["listener_scores"])
        else:
            require(log["failure"] == "Declined" and row["alignment"] in {
                "empty", "over_window", "no_ticks", "unsupported", "no_path", "invalid"
            } and row["word_count"] == 0
                    and identity["listener_scores"] is identity["hard_code"] is None, "decline")
    else:
        require("failure" not in log and "finish_begin" not in row and "drained_ns" not in log
                and "cue_ready" not in row and identity["status"] == "asr_timeout"
                and row["alignment"] == "not_finalized" and row["word_count"] == 0
                and all(identity[k] is None for k in ("final_asr", "aligned_words", "listener_scores", "hard_code"))
                and 0 <= log["unfinished_at_cancel"] <= log["unretired_at_cancel"] <= cap
                and 0 <= log["suppressed"] <= 1, "refusal integrity")
        require(sum(p["retired"] > log["refused_ns"] for p in packets[:-1]) == log["unretired_at_cancel"],
                "refusal occupancy")
        chronology(last_service, stages["close"][0])
        if count:
            chronology(packets[count - 1]["ready"], log["refused_ns"])
        chronology(log["refused_ns"], log["closing"], last["retired"])


def memory(points, names):
    require(set(points) == set(names), "memory checkpoints")
    for name, p in points.items():
        require(p["pressure"] == 1 and all(type(p[k]) is int and 0 < p[k] <= 6144 << 20
                for k in ("rss", "physical", "peak_physical", "peak_rss")), "footprint")
        if name in ("before_turns", "after_turn"):
            require(p["cleared"]["cache_bytes"] == 0
                    and 0 < p["cleared"]["active_bytes"] <= p["cleared"]["peak_active_bytes"], "MLX clear")


def inspect_turn(row, cap, source, previous, baseline):
    require(row["samples"] == source["samples"] and row["identity"]["input"] == source["input"]
            and [p["pcm"] for p in row["packets"]] == source["chunks"][:len(row["packets"])], "PCM sequence")
    inspect_capture(row, cap)
    chronology(previous, row["start"], row["origin"], row["closed"], row["end"], row["settled"])
    for k in ("cpu", "capture_cpu", "foreground_cpu", "asr_setup"):
        cost(row[k])
    require(row["cpu"] >= row["capture_cpu"] > 0 and row["asr_setup"] <= row["origin"] - row["start"],
            "turn cost")
    memory(row["memory"], ("asr_loaded", "asr_closed", "after_turn"))
    delta = row["memory"]["after_turn"]["cleared"]["active_bytes"] - baseline
    require(delta == row["retained"] <= 64 << 20 and row["draft"] == {"streams": []}, "retained state")
    identity, reply = row["identity"], row["reply"]
    require(set(identity) == set(protocol()["parity"]["identity"]), "final fields")
    validate_identity(identity)
    generated = reply["request"] is not None
    if generated:
        require(row["alignment"] == "ok" and 1 <= len(reply["steps"]) <= 192
                and identity["status"] in {"accepted", "incomplete", "blocked", "repeated_trigram",
                                          "changed_head", "empty"}, "language job")
        chronology(reply["request"], *(s for pair in reply["steps"] for s in pair), reply["decision"])
        for key in ("prompt", "ordinary_ids", "native_ids", "route"):
            check_id(identity[key])
    else:
        status = ("asr_timeout",) if row["outcome"] == "refused" else (
            ("asr_" + row["alignment"],) if row["alignment"] != "ok" else ("invalid_input", "invalid_prompt"))
        require(identity["status"] in status and not reply["steps"] and not reply["work"]
                and all(identity[k] is None for k in ("prompt", "ordinary_ids", "native_ids", "route", "text", "terminal")),
                "decline route")
    if identity["status"] != "accepted":
        require(not reply["frames"] and not reply["releases"] and not any(w["released"] for w in reply["work"])
                and identity["pcm"] is identity["segments"] is None, "decline released audio")
    else:
        require(reply["frames"] and len(reply["frames"]) == len(reply["releases"]), "accepted coverage")
        chronology(reply["decision"], *reply["releases"], row["end"])
    final_trace(row)


def replay(report, stage, root, plan):
    from scripts.decode_d55.receipts import recover
    from . import ORDER, cohort

    cap = CAPACITIES[stage]
    sources = report["inputs"]
    require(report["order"] == list(map(list, ORDER)) and len(sources) == 4 and report["permits"] == cap,
            "schedule")
    for clip, source in zip(cohort(), sources, strict=True):
        require(source["id"] == clip["id"] and source["pcm"] == clip["pcm"]
                and source["samples"] == clip["stop"] - clip["start"]
                and len(source["chunks"]) == len(endpoints(source["samples"], 0)), "input manifest")
        for value in [source["input"], *source["chunks"]]:
            check_id(value)
    journal = recover(root, stage, plan, pin(sources), ORDER)
    turns = journal["rows"]
    require(journal["head"] == report["head"] and not journal["pending"] and len(turns) == len(ORDER)
            and report["released_leases"] == sum(t["leases"] for t in turns), "journal coverage")
    memory(report["memory"], ("registered", "listener_loaded", "language_loaded", "before_turns", "released"))
    baseline = report["memory"]["before_turns"]["cleared"]["active_bytes"]
    release = report["decode"]["loader"]["after_clear"]
    require(release["cache_bytes"] == 0 and release["active_bytes"] <= 64 << 20, "decoder retained")
    require(report["setup_wall_ns"] == report["prepared"] - report["admitted"] > 0
            and report["cpu"] >= report["setup_cpu_ns"] + sum(t["cpu"] for t in turns)
            and all(report[k] > 0 for k in ("listener_setup_ns", "input_read_ns", "voice_warm_ns")), "setup")
    previous = report["prepared"]
    for turn in turns:
        inspect_turn(turn, cap, sources[turn["slot"]], previous, baseline)
        previous = turn["settled"]
    chronology(previous, report["ended"])
    return turns
