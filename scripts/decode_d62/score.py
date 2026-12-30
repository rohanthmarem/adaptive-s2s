from __future__ import annotations

from pathlib import Path
from statistics import median

from scripts.decode_d58.audit import CACHE, common, verify_release, verify_shadow
from scripts.decode_d58.policy import CLIP, VOCAB
from scripts.decode_d58.score import OFFER as D58_OFFER
from scripts.decode_d58.score import measured as mtp_measured
from scripts.reasoning_audio_repair.common import checkpoint, encoded, require, sha

from .contract import (
    ASR_CAPACITY,
    CACHE_LIMIT_BYTES,
    D56_CONTROL_MEDIAN_NS,
    D56_CONTROL_WARM_NS,
    FRAMES,
    LAST_RELEASE_LIMIT_NS,
    OFFER,
    ORDER,
    OUTPUT,
    PAIRED_CONTROL_LIMIT_NS,
    PAIRED_TILES_LIMIT_NS,
    PAIRS,
    RATE,
    RESULT,
    STRICT_REFERENCE_NS,
    WARM_MEDIAN_LIMIT_NS,
    baseline,
    protocol,
    protocol_sha256,
    raw,
    save,
    source_digests,
)


def is_digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_wave_file(wave_path, expected_pcm_sha256, expected_frames=FRAMES, expected_rate=RATE):
    from scripts import decode_d45_results as audit

    data = raw(Path(wave_path), cap=expected_frames * 4 + 65536)
    signature = {"samples": expected_frames, "rate": expected_rate, "pcm_sha256": expected_pcm_sha256}
    pcm = audit.audio(data, signature)
    return {
        "wave_sha256": sha(data),
        "pcm_sha256": sha(pcm),
        "frames": len(pcm),
        "rate": expected_rate,
    }


def _mtp_counts(turn):
    mtp = turn.get("mtp")
    if not isinstance(mtp, dict):
        return None
    if "counts" in mtp and isinstance(mtp["counts"], dict):
        counts = mtp["counts"]
        if all(k in counts for k in ("attempts", "hits", "matches")):
            return counts
    if all(k in mtp for k in ("steps_ns", "checks", "offer_ns", "decision_ns", "wall_ns", "cpu_ns",
                              "identity_sha256", "trajectory_sha256")):
        return mtp_measured(mtp)
    checks = mtp.get("checks")
    if isinstance(checks, list) and checks:
        return {
            "attempts": len(checks),
            "hits": sum(bool(c.get("used")) for c in checks),
            "matches": sum(bool(c.get("match")) for c in checks),
        }
    return None


def _check_shadow(audit_turn):
    if not isinstance(audit_turn, dict):
        return False
    if audit_turn.get("audit") is not True or audit_turn.get("d62_arm") != "tiles_clip":
        return False
    mtp = audit_turn.get("mtp")
    if not isinstance(mtp, dict) or mtp.get("retire_count") != 1 or "shadow" not in mtp:
        return False
    counts = _mtp_counts(audit_turn)
    if counts is None:
        return False
    try:
        verify_shadow(mtp["shadow"], counts)
        if "common" in mtp:
            common({"arm": "clip", "common": mtp["common"]}, counts)
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _check_wave_readback(turn, wave_path, expected_pcm):
    if turn.get("wav_readback") is not True or not is_digest(turn.get("wave_sha256")):
        return False
    if wave_path is None:
        return True
    try:
        info = verify_wave_file(wave_path, expected_pcm, FRAMES, RATE)
    except (ValueError, OSError, KeyError):
        return False
    return (info["wave_sha256"] == turn["wave_sha256"]
            and info["pcm_sha256"] == expected_pcm
            and info["frames"] == FRAMES)


def evaluate_equivalence(audit_turn, timed_turns, expected=None, *, verify_files=False, run_root=None):
    auth = protocol()["authority"]
    all_turns = [audit_turn, *timed_turns]
    expected_token = (expected or {}).get("token_sha256", auth["token_sha256"])
    expected_sig = (expected or {}).get("signature_sha256", auth["signature_sha256"])
    expected_pcm = (expected or {}).get("pcm_sha256", auth["pcm_sha256"])
    expected_text = (expected or {}).get("text_sha256", timed_turns[0].get("text_sha256") if timed_turns else None)
    expected_sentences = (expected or {}).get(
        "sentence_sha256", timed_turns[0].get("sentence_sha256") if timed_turns else None
    )

    order_ok = (len(timed_turns) == len(ORDER)
                and [t.get("d62_arm") for t in timed_turns] == list(ORDER)
                and [t.get("index") for t in timed_turns] == list(range(len(ORDER))))
    token_ok = is_digest(expected_token) and all(t.get("token_sha256") == expected_token for t in all_turns)
    text_ok = is_digest(expected_text) and all(t.get("text_sha256") == expected_text for t in all_turns)
    sentence_ok = (isinstance(expected_sentences, list) and len(expected_sentences) == 4
                   and all(is_digest(s) for s in expected_sentences)
                   and all(t.get("sentence_sha256") == expected_sentences for t in all_turns))
    offer_ok = all(t.get("offer_after") == OFFER == D58_OFFER for t in all_turns)
    sig_ok = is_digest(expected_sig) and all(t.get("signature_sha256") == expected_sig for t in all_turns)
    pcm_ok = is_digest(expected_pcm) and all(t.get("pcm_sha256") == expected_pcm for t in all_turns)
    frames_ok = all(t.get("frames") == FRAMES and t.get("sample_rate", RATE) == RATE for t in all_turns)
    stall_ok = all(isinstance(t.get("ns"), dict) and t["ns"].get("projected_stall") == 0 for t in all_turns)

    if verify_files and run_root is not None:
        root = Path(run_root)
        wave_paths = [root / "audit_replies/0-preview.wav", *(root / f"replies/{i}-preview.wav" for i in range(len(timed_turns)))]
    else:
        wave_paths = [None] * len(all_turns)
    wav_ok = all(_check_wave_readback(t, wp, expected_pcm) for t, wp in zip(all_turns, wave_paths, strict=True))

    shadow_ok = _check_shadow(audit_turn)
    audit_traj = (audit_turn.get("mtp") or {}).get("trajectory_sha256") if isinstance(audit_turn, dict) else None
    mtp_ok = is_digest(audit_traj)
    for t in timed_turns:
        mtp = t.get("mtp")
        if not isinstance(mtp, dict):
            mtp_ok = False
            break
        if t.get("d62_arm") == "tiles_clip":
            if (t.get("audit") is not False or "shadow" in mtp or mtp.get("retire_count") != 1
                    or mtp.get("trajectory_sha256") != audit_traj):
                mtp_ok = False
                break
        elif t.get("d62_arm") == "tiles" and mtp.get("retire_count", 0) != 0:
            mtp_ok = False
            break

    checks = {
        "order": order_ok,
        "token_sha256": token_ok,
        "text_sha256": text_ok,
        "sentence_sha256": sentence_ok,
        "offer_after": offer_ok,
        "signature_sha256": sig_ok,
        "pcm_sha256": pcm_ok,
        "frames": frames_ok,
        "wav_readback": wav_ok,
        "projected_stall": stall_ok,
        "verify_shadow": shadow_ok,
        "mtp_retirement_and_trajectory": mtp_ok,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed": sorted(k for k, v in checks.items() if not v),
        "anchor": {
            "token_sha256": expected_token,
            "text_sha256": expected_text,
            "sentence_sha256": expected_sentences,
            "signature_sha256": expected_sig,
            "pcm_sha256": expected_pcm,
            "frames": FRAMES,
            "offer_after": OFFER,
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
    clip_ready = []
    deltas_vs_tiles = []
    deltas_vs_control = []
    last_release_deltas = []
    for slot, (a, b) in enumerate(PAIRS):
        base_turn, cand_turn = timed_turns[a], timed_turns[b]
        require(base_turn["d62_arm"] == "tiles" and cand_turn["d62_arm"] == "tiles_clip", "pair_arms")
        t_ready = base_turn["ns"]["end_to_ready"]
        c_ready = cand_turn["ns"]["end_to_ready"]
        t_last = base_turn["ns"]["end_to_last_release"]
        c_last = cand_turn["ns"]["end_to_last_release"]
        d_tiles = c_ready - t_ready
        d_ctrl = c_ready - control_ref[slot]
        d_last = c_last - t_last
        tiles_ready.append(t_ready)
        clip_ready.append(c_ready)
        deltas_vs_tiles.append(d_tiles)
        deltas_vs_control.append(d_ctrl)
        last_release_deltas.append(d_last)
        pairs.append({
            "slot": slot,
            "indices": [a, b],
            "tiles_end_to_ready_ns": t_ready,
            "tiles_clip_end_to_ready_ns": c_ready,
            "d56_control_end_to_ready_ns": control_ref[slot],
            "delta_vs_tiles_ns": d_tiles,
            "delta_vs_control_ns": d_ctrl,
            "tiles_end_to_last_release_ns": t_last,
            "tiles_clip_end_to_last_release_ns": c_last,
            "delta_last_release_vs_tiles_ns": d_last,
        })

    tiles_median = median(tiles_ready)
    clip_median = median(clip_ready)
    ctrl_median = median(control_ref)
    all_earlier_count = sum(d < 0 for d in deltas_vs_tiles)
    paired_median_vs_tiles = median(deltas_vs_tiles)
    paired_worst_vs_tiles = max(deltas_vs_tiles)
    paired_median_vs_control = median(deltas_vs_control)
    paired_worst_vs_control = max(deltas_vs_control)
    median_delta_vs_control = clip_median - ctrl_median
    worst_last_release_delta = max(last_release_deltas)

    latency_gates = {
        "all_earlier": all_earlier_count == len(PAIRS),
        "paired_vs_tiles": paired_median_vs_tiles <= PAIRED_TILES_LIMIT_NS,
        "paired_vs_control": paired_median_vs_control <= PAIRED_CONTROL_LIMIT_NS,
        "warm_median": clip_median <= WARM_MEDIAN_LIMIT_NS,
    }
    latency_passed = all(latency_gates.values())

    under_1200_count = sum(v < STRICT_REFERENCE_NS for v in clip_ready)
    strict_reference = {
        "threshold_ns": STRICT_REFERENCE_NS,
        "warm_median_under_1200ms": clip_median < STRICT_REFERENCE_NS,
        "turns_under_1200ms": under_1200_count,
        "all_four_under_1200ms": under_1200_count == len(PAIRS),
        "gap_to_1200ms_ns": clip_median - STRICT_REFERENCE_NS,
    }

    latency = {
        "passed": latency_passed,
        "gates": latency_gates,
        "failed": sorted(k for k, v in latency_gates.items() if not v),
        "all_earlier_count": all_earlier_count,
        "all_earlier_total": len(PAIRS),
        "tiles_warm_median_ns": tiles_median,
        "tiles_clip_warm_median_ns": clip_median,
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
        "tiles_clip_warm_ready_ns": clip_ready,
        "deltas_vs_tiles_ns": deltas_vs_tiles,
        "deltas_vs_control_ns": deltas_vs_control,
    }

    passed = equivalence["passed"] and latency_passed
    if not equivalence["passed"]:
        decision = "equivalence_fail"
    elif passed and strict_reference["all_four_under_1200ms"]:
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
        "strict_reference": strict_reference,
        "gates": {
            "equivalence": equivalence["passed"],
            **latency_gates,
        },
        "failed": sorted([
            *(f"equivalence.{k}" for k in equivalence["failed"]),
            *(f"latency.{k}" for k in latency["failed"]),
        ]),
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
    require(run_record["asr_queue_capacity"] == ASR_CAPACITY
            and run_record["mtp_setup"]["clip_vocab"] == CLIP
            and run_record["mtp_setup"]["target_vocab"] == VOCAB, "run_scope")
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
        "study": "D62",
        "protocol_sha256": protocol_sha256(),
        "sources": source_digests(),
        "authority": spec["authority"],
        "asr_queue_capacity": ASR_CAPACITY,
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
        "guard_sha256": {
            s: checkpoint(base / s / "guard.json") for s in stages
        },
        "cost": {
            s: {k: history[s][0][k] for k in costs} for s in stages
        },
        "combined_peak_bytes": {
            s: history[s][1]["combined"] for s in stages
        },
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
