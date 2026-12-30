from __future__ import annotations

from pathlib import Path
from statistics import median

from scripts.decode_d58.audit import CACHE, common, verify_release, verify_shadow
from scripts.decode_d58.policy import CLIP, VOCAB
from scripts.decode_d59.audio import describe
from scripts.reasoning_audio_repair.common import (
    Rejected,
    checkpoint,
    encoded,
    require,
    sha,
)

from .clause import clause_audio_check, segment_keys
from .contract import (
    ASR_CAPACITY,
    CACHE_LIMIT_BYTES,
    D56_CONTROL_MEDIAN_NS,
    D56_CONTROL_WARM_NS,
    FRAMES,
    FULL_TURN_BUDGET,
    LAST_RELEASE_LIMIT_NS,
    OFFER,
    ORDER,
    OUTPUT,
    PAIRED_CONTROL_LIMIT_NS,
    PAIRED_TILES_LIMIT_NS,
    PAIRS,
    RATE,
    RESULT,
    WARM_MEDIAN_LIMIT_NS,
    baseline,
    protocol,
    protocol_sha256,
    raw,
    save,
    source_digests,
)
from .mtp import full_turn_measured


def is_digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_wave_file(wave_path, expected_pcm_sha256, expected_frames, expected_rate=RATE, *, segments=None):
    from scripts import decode_d45_results as audit

    data = raw(Path(wave_path), cap=expected_frames * 4 + 65536)
    signature = {"samples": expected_frames, "rate": expected_rate, "pcm_sha256": expected_pcm_sha256}
    pcm = audit.audio(data, signature)
    info = {
        "wave_sha256": sha(data),
        "pcm_sha256": sha(pcm),
        "frames": len(pcm),
        "rate": expected_rate,
    }
    if segments is not None:
        info["audio_desc"] = describe(pcm, segments)
    return info


def _mtp_counts(turn):
    mtp = turn.get("mtp")
    if not isinstance(mtp, dict):
        return None
    if "counts" in mtp and isinstance(mtp["counts"], dict):
        counts = mtp["counts"]
        if all(k in counts for k in ("attempts", "hits", "matches", "post_natural_attempts")):
            return counts
    if all(
        k in mtp
        for k in (
            "steps_ns",
            "checks",
            "offer_ns",
            "decision_ns",
            "wall_ns",
            "cpu_ns",
            "identity_sha256",
            "trajectory_sha256",
        )
    ):
        return full_turn_measured(mtp, budget=FULL_TURN_BUDGET)
    return None


def _check_shadow(audit_turn):
    if not isinstance(audit_turn, dict):
        return False
    if audit_turn.get("audit") is not True or audit_turn.get("d63_arm") != "tiles_clip_clause":
        return False
    mtp = audit_turn.get("mtp")
    if (
        not isinstance(mtp, dict)
        or mtp.get("preview_retire_calls") != 0
        or mtp.get("budget") != FULL_TURN_BUDGET
        or mtp.get("full_turn") is not True
        or "shadow" not in mtp
    ):
        return False
    counts = _mtp_counts(audit_turn)
    if counts is None or counts.get("post_natural_attempts", 0) <= 0:
        return False
    try:
        verify_shadow(mtp["shadow"], counts)
        if "common" in mtp:
            common({"arm": "clip", "common": mtp["common"]}, counts)
    except (Rejected, ValueError, KeyError, TypeError):
        return False
    return True


def _check_wave_readback(turn, wave_path, expected_pcm, expected_frames):
    if turn.get("wav_readback") is not True or not is_digest(turn.get("wave_sha256")):
        return False, None
    if wave_path is None:
        return True, turn.get("audio_desc")
    try:
        info = verify_wave_file(
            wave_path,
            expected_pcm,
            expected_frames,
            RATE,
            segments=turn.get("segments"),
        )
    except (Rejected, ValueError, OSError, KeyError, TypeError):
        return False, None
    ok = (
        info["wave_sha256"] == turn["wave_sha256"]
        and info["pcm_sha256"] == expected_pcm
        and info["frames"] == expected_frames
    )
    if ok and "audio_desc" in info and isinstance(turn.get("audio_desc"), dict):
        ok = encoded(info["audio_desc"]) == encoded(turn["audio_desc"])
    return ok, info.get("audio_desc")


def _check_clause_selection(turn, native_sentences):
    sel = turn.get("selection")
    if not isinstance(sel, dict):
        return False
    prefix_after = sel.get("prefix_after")
    natural_after = sel.get("natural_after")
    pieces = sel.get("pieces_sha256")
    return (
        sel.get("route") == "clause"
        and sel.get("reason") == "clause"
        and type(prefix_after) is int
        and 0 < prefix_after < natural_after == OFFER
        and turn.get("offer_after") == prefix_after
        and isinstance(pieces, list)
        and len(pieces) == 5
        and all(is_digest(p) for p in pieces)
        and pieces[0] == sel.get("prefix_sha256")
        and sel.get("natural_sha256") == native_sentences[0]
        and pieces[2:] == native_sentences[1:]
    )


def evaluate_equivalence(audit_turn, timed_turns, expected=None, *, verify_files=False, run_root=None):
    spec = protocol()
    auth = spec["authority"]
    all_turns = [audit_turn, *timed_turns]
    expected_token = (expected or {}).get("token_sha256", auth["token_sha256"])
    expected_sig = (expected or {}).get("signature_sha256", auth["signature_sha256"])
    expected_native_pcm = (expected or {}).get("pcm_sha256", auth["pcm_sha256"])
    expected_text = (expected or {}).get("text_sha256", timed_turns[0].get("text_sha256") if timed_turns else None)
    expected_sentences = (expected or {}).get(
        "sentence_sha256", timed_turns[0].get("sentence_sha256") if timed_turns else None
    )

    order_ok = (
        len(timed_turns) == len(ORDER)
        and [t.get("d63_arm") for t in timed_turns] == list(ORDER)
        and [t.get("index") for t in timed_turns] == list(range(len(ORDER)))
    )
    token_ok = is_digest(expected_token) and all(t.get("token_sha256") == expected_token for t in all_turns)
    text_ok = is_digest(expected_text) and all(t.get("text_sha256") == expected_text for t in all_turns)
    sentence_ok = (
        isinstance(expected_sentences, list)
        and len(expected_sentences) == 4
        and all(is_digest(s) for s in expected_sentences)
        and all(t.get("sentence_sha256") == expected_sentences for t in all_turns)
    )
    sig_ok = is_digest(expected_sig) and all(t.get("signature_sha256") == expected_sig for t in all_turns)

    tiles_turns = [t for t in timed_turns if t.get("d63_arm") == "tiles"]
    clause_turns = [audit_turn, *(t for t in timed_turns if t.get("d63_arm") == "tiles_clip_clause")]

    native_pcm_ok = (
        bool(tiles_turns)
        and is_digest(expected_native_pcm)
        and all(
            t.get("pcm_sha256") == expected_native_pcm
            and t.get("frames") == FRAMES
            and t.get("sample_rate", RATE) == RATE
            and t.get("offer_after") == OFFER
            for t in tiles_turns
        )
    )

    audit_clause_pcm = audit_turn.get("pcm_sha256") if isinstance(audit_turn, dict) else None
    audit_clause_frames = audit_turn.get("frames") if isinstance(audit_turn, dict) else None
    audit_sel = audit_turn.get("selection") if isinstance(audit_turn, dict) else None
    clause_selection_ok = (
        sentence_ok
        and is_digest(audit_clause_pcm)
        and type(audit_clause_frames) is int
        and audit_clause_frames > 0
        and isinstance(audit_sel, dict)
        and all(
            _check_clause_selection(t, expected_sentences)
            and encoded(t.get("selection")) == encoded(audit_sel)
            and t.get("pcm_sha256") == audit_clause_pcm
            and t.get("frames") == audit_clause_frames
            and t.get("sample_rate", RATE) == RATE
            for t in clause_turns
        )
    )

    stall_ok = all(isinstance(t.get("ns"), dict) and t["ns"].get("projected_stall") == 0 for t in all_turns) and all(
        t.get("stall_without_new_pause_ns") == 0 for t in clause_turns
    )

    if verify_files and run_root is not None:
        root = Path(run_root)
        wave_paths = [
            root / "audit_replies/0-preview.wav",
            *(root / f"replies/{i}-preview.wav" for i in range(len(timed_turns))),
        ]
    else:
        wave_paths = [None] * len(all_turns)

    wav_ok = True
    readback_stock_desc = None
    readback_clause_desc = None
    for t, wp in zip(all_turns, wave_paths, strict=True):
        is_clause = t.get("d63_arm") == "tiles_clip_clause"
        exp_pcm = audit_clause_pcm if is_clause else expected_native_pcm
        exp_frames = audit_clause_frames if is_clause else FRAMES
        ok, desc = _check_wave_readback(t, wp, exp_pcm, exp_frames)
        if not ok:
            wav_ok = False
        elif is_clause and readback_clause_desc is None:
            readback_clause_desc = desc
        elif not is_clause and readback_stock_desc is None:
            readback_stock_desc = desc

    tail_ok = False
    if tiles_turns and clause_turns:
        native_segs = tiles_turns[0].get("segments")
        if isinstance(native_segs, list) and len(native_segs) == 4:
            expected_tail = segment_keys(native_segs[1:])
            tail_ok = all(
                isinstance(t.get("segments"), list)
                and len(t["segments"]) == 4
                and segment_keys(t["segments"]) == segment_keys(native_segs)
                for t in tiles_turns
            ) and all(
                isinstance(t.get("segments"), list)
                and len(t["segments"]) == 5
                and segment_keys(t["segments"][2:]) == expected_tail
                for t in clause_turns
            )

    audio_check = None
    audio_quality_ok = False
    stock_desc = readback_stock_desc if readback_stock_desc is not None else (
        tiles_turns[0].get("audio_desc") if tiles_turns else None
    )
    clause_desc = readback_clause_desc if readback_clause_desc is not None else (
        audit_turn.get("audio_desc") if isinstance(audit_turn, dict) else None
    )
    if isinstance(stock_desc, dict) and isinstance(clause_desc, dict):
        descs_consistent = all(
            isinstance(t.get("audio_desc"), dict) and encoded(t["audio_desc"]) == encoded(stock_desc)
            for t in tiles_turns
        ) and all(
            isinstance(t.get("audio_desc"), dict) and encoded(t["audio_desc"]) == encoded(clause_desc)
            for t in clause_turns
        )
        try:
            audio_check = clause_audio_check(stock_desc, clause_desc, spec)
            audio_quality_ok = bool(audio_check["passed"]) and descs_consistent
        except (Rejected, ValueError, KeyError, TypeError):
            audio_quality_ok = False

    shadow_ok = _check_shadow(audit_turn)
    audit_traj = (audit_turn.get("mtp") or {}).get("trajectory_sha256") if isinstance(audit_turn, dict) else None
    mtp_ok = is_digest(audit_traj)
    for t in timed_turns:
        mtp = t.get("mtp")
        if not isinstance(mtp, dict):
            mtp_ok = False
            break
        if t.get("d63_arm") == "tiles_clip_clause":
            counts = _mtp_counts(t)
            if (
                t.get("audit") is not False
                or "shadow" in mtp
                or mtp.get("preview_retire_calls") != 0
                or mtp.get("budget") != FULL_TURN_BUDGET
                or mtp.get("full_turn") is not True
                or mtp.get("trajectory_sha256") != audit_traj
                or counts is None
                or counts.get("attempts", 0) > FULL_TURN_BUDGET
                or counts.get("post_natural_attempts", 0) <= 0
            ):
                mtp_ok = False
                break
        elif t.get("d63_arm") == "tiles" and (
            mtp.get("preview_retire_calls", 0) != 0 or mtp.get("paired_calls", 0) != 0
        ):
            mtp_ok = False
            break

    checks = {
        "order": order_ok,
        "token_sha256": token_ok,
        "text_sha256": text_ok,
        "sentence_sha256": sentence_ok,
        "signature_sha256": sig_ok,
        "native_tiles_pcm": native_pcm_ok,
        "clause_selection_no_forced_cuts": clause_selection_ok,
        "tail_sentences_exact": tail_ok,
        "clause_audio_quality": audio_quality_ok,
        "wav_readback": wav_ok,
        "projected_stall": stall_ok,
        "verify_shadow": shadow_ok,
        "full_turn_mtp": mtp_ok,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed": sorted(k for k, v in checks.items() if not v),
        "audio_check": audio_check,
        "anchor": {
            "token_sha256": expected_token,
            "text_sha256": expected_text,
            "sentence_sha256": expected_sentences,
            "signature_sha256": expected_sig,
            "native_pcm_sha256": expected_native_pcm,
            "native_frames": FRAMES,
            "clause_pcm_sha256": audit_clause_pcm,
            "clause_frames": audit_clause_frames,
            "clause_offer_after": audit_sel.get("prefix_after") if isinstance(audit_sel, dict) else None,
            "natural_offer_after": OFFER,
            "trajectory_sha256": audit_traj,
        },
    }


def assess(audit_turn, timed_turns, *, d56_control_ns=None, expected=None, verify_files=False, run_root=None):
    require(len(timed_turns) == len(ORDER), "incomplete_panel")
    equivalence = evaluate_equivalence(
        audit_turn, timed_turns, expected=expected, verify_files=verify_files, run_root=run_root
    )
    control_ref = tuple(D56_CONTROL_WARM_NS if d56_control_ns is None else d56_control_ns)
    require(len(control_ref) == len(PAIRS) and all(v > 0 for v in control_ref), "control_reference")

    pairs = []
    tiles_ready = []
    cand_ready = []
    tiles_decision = []
    cand_decision = []
    tiles_d2r = []
    cand_d2r = []
    deltas_vs_tiles = []
    deltas_vs_control = []
    deltas_decision = []
    deltas_d2r = []
    last_release_deltas = []
    for slot, (a, b) in enumerate(PAIRS):
        base_turn, cand_turn = timed_turns[a], timed_turns[b]
        require(base_turn["d63_arm"] == "tiles" and cand_turn["d63_arm"] == "tiles_clip_clause", "pair_arms")
        t_ready = base_turn["ns"]["end_to_ready"]
        c_ready = cand_turn["ns"]["end_to_ready"]
        t_dec = base_turn["ns"]["end_to_decision"]
        c_dec = cand_turn["ns"]["end_to_decision"]
        t_d2r = base_turn["ns"]["decision_to_ready"]
        c_d2r = cand_turn["ns"]["decision_to_ready"]
        t_last = base_turn["ns"]["end_to_last_release"]
        c_last = cand_turn["ns"]["end_to_last_release"]
        d_tiles = c_ready - t_ready
        d_ctrl = c_ready - control_ref[slot]
        d_dec = c_dec - t_dec
        d_d2r = c_d2r - t_d2r
        d_last = c_last - t_last
        tiles_ready.append(t_ready)
        cand_ready.append(c_ready)
        tiles_decision.append(t_dec)
        cand_decision.append(c_dec)
        tiles_d2r.append(t_d2r)
        cand_d2r.append(c_d2r)
        deltas_vs_tiles.append(d_tiles)
        deltas_vs_control.append(d_ctrl)
        deltas_decision.append(d_dec)
        deltas_d2r.append(d_d2r)
        last_release_deltas.append(d_last)
        pairs.append(
            {
                "slot": slot,
                "indices": [a, b],
                "tiles_end_to_ready_ns": t_ready,
                "tiles_clip_clause_end_to_ready_ns": c_ready,
                "d56_control_end_to_ready_ns": control_ref[slot],
                "delta_vs_tiles_ns": d_tiles,
                "delta_vs_control_ns": d_ctrl,
                "tiles_end_to_decision_ns": t_dec,
                "tiles_clip_clause_end_to_decision_ns": c_dec,
                "delta_end_to_decision_vs_tiles_ns": d_dec,
                "tiles_decision_to_ready_ns": t_d2r,
                "tiles_clip_clause_decision_to_ready_ns": c_d2r,
                "delta_decision_to_ready_vs_tiles_ns": d_d2r,
                "tiles_end_to_last_release_ns": t_last,
                "tiles_clip_clause_end_to_last_release_ns": c_last,
                "delta_last_release_vs_tiles_ns": d_last,
            }
        )

    tiles_median = median(tiles_ready)
    cand_median = median(cand_ready)
    ctrl_median = median(control_ref)
    tiles_decision_median = median(tiles_decision)
    cand_decision_median = median(cand_decision)
    tiles_d2r_median = median(tiles_d2r)
    cand_d2r_median = median(cand_d2r)
    all_earlier_count = sum(d < 0 for d in deltas_vs_tiles)
    paired_median_vs_tiles = median(deltas_vs_tiles)
    paired_worst_vs_tiles = max(deltas_vs_tiles)
    paired_median_vs_control = median(deltas_vs_control)
    paired_worst_vs_control = max(deltas_vs_control)
    median_delta_vs_control = cand_median - ctrl_median
    worst_last_release_delta = max(last_release_deltas)

    latency_gates = {
        "all_earlier": all_earlier_count == len(PAIRS),
        "paired_vs_tiles": paired_median_vs_tiles <= PAIRED_TILES_LIMIT_NS,
        "paired_vs_control": paired_median_vs_control <= PAIRED_CONTROL_LIMIT_NS,
        "warm_median": cand_median < WARM_MEDIAN_LIMIT_NS,
    }
    latency_passed = all(latency_gates.values())

    under_1200_count = sum(v < WARM_MEDIAN_LIMIT_NS for v in cand_ready)
    strict_sub_1200ms = {
        "threshold_ns": WARM_MEDIAN_LIMIT_NS,
        "warm_median_under_1200ms": cand_median < WARM_MEDIAN_LIMIT_NS,
        "turns_under_1200ms": under_1200_count,
        "all_four_under_1200ms": under_1200_count == len(PAIRS),
        "gap_to_1200ms_ns": cand_median - WARM_MEDIAN_LIMIT_NS,
        "end_to_decision_median_ns": cand_decision_median,
        "decision_to_ready_median_ns": cand_d2r_median,
    }

    latency = {
        "passed": latency_passed,
        "gates": latency_gates,
        "failed": sorted(k for k, v in latency_gates.items() if not v),
        "all_earlier_count": all_earlier_count,
        "all_earlier_total": len(PAIRS),
        "tiles_warm_median_ns": tiles_median,
        "tiles_clip_clause_warm_median_ns": cand_median,
        "tiles_end_to_decision_median_ns": tiles_decision_median,
        "tiles_clip_clause_end_to_decision_median_ns": cand_decision_median,
        "tiles_decision_to_ready_median_ns": tiles_d2r_median,
        "tiles_clip_clause_decision_to_ready_median_ns": cand_d2r_median,
        "paired_median_end_to_decision_vs_tiles_ns": median(deltas_decision),
        "paired_median_decision_to_ready_vs_tiles_ns": median(deltas_d2r),
        "d56_control_median_ns": ctrl_median,
        "d56_control_registered_median_ns": D56_CONTROL_MEDIAN_NS,
        "paired_median_vs_tiles_ns": paired_median_vs_tiles,
        "paired_worst_vs_tiles_ns": paired_worst_vs_tiles,
        "paired_median_vs_control_ns": paired_median_vs_control,
        "paired_worst_vs_control_ns": paired_worst_vs_control,
        "median_delta_vs_control_ns": median_delta_vs_control,
        "paired_last_release_worst_ns": worst_last_release_delta,
        "last_release_within_80ms": worst_last_release_delta <= LAST_RELEASE_LIMIT_NS,
        "tiles_warm_ready_ns": tiles_ready,
        "tiles_clip_clause_warm_ready_ns": cand_ready,
        "deltas_vs_tiles_ns": deltas_vs_tiles,
        "deltas_vs_control_ns": deltas_vs_control,
        "all_four_under_1200ms": strict_sub_1200ms["all_four_under_1200ms"],
    }

    passed = equivalence["passed"] and latency_passed
    if not equivalence["passed"]:
        decision = "equivalence_fail"
    elif passed and strict_sub_1200ms["all_four_under_1200ms"]:
        decision = "pass_strict"
    elif passed:
        decision = "pass"
    else:
        decision = "latency_fail"

    return {
        "first": timed_turns[0],
        "pairs": pairs,
        "equivalence": equivalence,
        "latency": latency,
        "strict_sub_1200ms": strict_sub_1200ms,
        "gates": {
            "equivalence": equivalence["passed"],
            **latency_gates,
        },
        "failed": sorted(
            [
                *(f"equivalence.{k}" for k in equivalence["failed"]),
                *(f"latency.{k}" for k in latency["failed"]),
            ]
        ),
        "passed": passed,
        "decision": decision,
    }


def _d56_control_warm():
    d56 = baseline()
    warm = d56["summary"]["warm"]
    values = [warm[i - 1]["ns"]["end_to_ready"] for i, _ in PAIRS]
    require(tuple(values) == D56_CONTROL_WARM_NS, "d56_control_warm")
    return values


def collect(history, report, *, write_result=True, output_root=None, result_path=None):
    base = OUTPUT if output_root is None else Path(output_root)
    target = RESULT if result_path is None else Path(result_path)
    spec = protocol()
    run_record, run_proof = history["run"]
    synth_record, synth_proof = history["synthetic"]
    require(
        run_record["asr_queue_capacity"] == ASR_CAPACITY
        and run_record["mtp_setup"]["clip_vocab"] == CLIP
        and run_record["mtp_setup"]["target_vocab"] == VOCAB
        and run_record["mtp_setup"]["budget"] == FULL_TURN_BUDGET
        and run_record["mtp_setup"]["full_turn"] is True,
        "run_scope",
    )
    retained = [run_record["audit_turn"]["retained_mlx_delta_bytes"]] + [
        t["retained_mlx_delta_bytes"] for t in run_record["timed_turns"]
    ]
    require(all(type(v) is int and v <= CACHE_LIMIT_BYTES for v in retained), "retained_mlx_limit")
    verify_release(run_record["allocator"], retained)
    require(run_record["allocator"]["cache_limit_bytes"] == CACHE, "allocator_cache_limit")

    summary = assess(
        run_record["audit_turn"],
        run_record["timed_turns"],
        d56_control_ns=_d56_control_warm(),
        expected={
            "token_sha256": spec["authority"]["token_sha256"],
            "signature_sha256": spec["authority"]["signature_sha256"],
            "pcm_sha256": spec["authority"]["pcm_sha256"],
        },
        verify_files=True,
        run_root=base / "run",
    )
    require(encoded(summary) == encoded(run_record["summary"]), "summary_replay_mismatch")

    stages = ("synthetic", "run")
    costs = ("wall_ns", "process_cpu_ns", "children_cpu_ns", "peak_rss_bytes", "peak_child_rss_bytes")
    result = {
        "study": "D63",
        "protocol_sha256": protocol_sha256(),
        "sources": source_digests(),
        "authority": spec["authority"],
        "asr_queue_capacity": ASR_CAPACITY,
        "mtp_budget": FULL_TURN_BUDGET,
        "mtp_full_turn": True,
        "frozen_d48_modified": False,
        "order": list(ORDER),
        "pairs": list(map(list, PAIRS)),
        "audit_before_timed": True,
        "playback": False,
        "production_changed": False,
        "tests": synth_record["tests"],
        "receipt_sha256": {
            "synthetic": synth_proof["receipt"],
            "run": run_proof["receipt"],
        },
        "guard_sha256": {s: checkpoint(base / s / "guard.json") for s in stages},
        "cost": {s: {k: history[s][0][k] for k in costs} for s in stages},
        "combined_peak_bytes": {s: history[s][1]["combined"] for s in stages},
        "mtp_setup": run_record["mtp_setup"],
        "post_clear_bytes": run_record["allocator"]["after_clear"]["active_bytes"],
        "retained_peak_bytes": max(retained),
        "audit_turn": run_record["audit_turn"],
        "timed_turns": run_record["timed_turns"],
        "summary": summary,
        "passed": summary["passed"],
        "decision": summary["decision"],
    }
    payload = encoded(result) + b"\n"
    if write_result:
        save(target, result)
    require(raw(target) == payload, "result_mismatch")
    report.update(
        result_sha256=sha(payload),
        decision=summary["decision"],
        passed=summary["passed"],
        equivalence_passed=summary["equivalence"]["passed"],
        latency_passed=summary["latency"]["passed"],
    )
    return result
