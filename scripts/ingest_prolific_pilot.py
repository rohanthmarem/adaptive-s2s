from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer
from adaptive_s2s.delivery_model import RATE
from pilot_dataset import PilotExample, validate_rows

ACTION_MAP = {
    "acknowledge": "confirm_soft",
    "acknowledge_direct": "confirm_soft",
    "clarify": "clarify",
    "clarify_gentle": "clarify",
    "empathize_support": "empathize_sad",
    "deescalate_ack": "ack_angry",
    "match_warmth": "reciprocate_happy",
    "read_sarcasm": "read_sarcasm",
    "wait": "hold",
    "wait_hold": "hold",
}

DEFAULT_SYSTEM_PROMPTS = [
    (
        "You are a concise, grounded voice assistant talking with someone out loud. "
        "Each user turn ends with sparse observable vocal delivery cues (pitch, length, rate, "
        "calibrated vocal tone, and evidence quality). Explicit words and decisions always "
        "override vocal cues. If evidence is missing, noisy, or overlap, respond plainly to the "
        "words without guessing tone. Never diagnose emotions, never narrate delivery tags, "
        "never use patronizing phrasing, and never commit or book from delivery cues alone. "
        "Reply in 1-2 short natural spoken sentences."
    ),
    (
        "You are a natural spoken collaborator. Read both the user's words and the trailing "
        "observable prosody/tone suffix. Obey explicit instructions strictly regardless of tone. "
        "When evidence=good, let the vocal delivery guide warmth, empathy, grounded validation, "
        "dry humor, or a brief check-in naturally; when evidence=missing/noisy/overlap, answer plainly."
    ),
]

TARGET_REPLIES = {
    ("p01_friday_review", "confirm_soft"): "Great, I will pencil in Friday afternoon for the design review.",
    ("p01_friday_review", "clarify"): "Would Friday afternoon actually fit, or would another day be easier?",
    ("p01_friday_review", "hold"): "Got it, I'll hold off on scheduling Friday afternoon until you confirm.",
    ("p02_rollout_notes", "confirm_soft"): "Thanks, I'll put you down for the rollout notes before Thursday.",
    ("p02_rollout_notes", "clarify"): "Only if you have bandwidth—would splitting the rollout notes help?",
    ("p02_rollout_notes", "hold"): "No rush, I'll hold off assigning the rollout notes for now.",
    ("e01_team_move_happy_sad", "reciprocate_happy"): "No way, that's awesome—congratulations on landing the team you wanted!",
    ("e01_team_move_happy_sad", "empathize_sad"): "Oh, that's a lot to take in. Are you doing okay with the move?",
    ("e01_team_move_happy_sad", "confirm_soft"): "Huh, okay. Do you know which team yet?",
    ("e02_flight_happy_angry", "reciprocate_happy"): "Oh nice, two extra days at home to get ready!",
    ("e02_flight_happy_angry", "ack_angry"): "Two days later? That's really frustrating—did they at least offer a voucher?",
    ("e02_flight_happy_angry", "confirm_soft"): "Okay, Thursday. Does that change your hotel booking?",
    ("e03_final_grade_sad_neutral", "empathize_sad"): "Ah, I'm sorry. I know how hard you worked for that exam.",
    ("e03_final_grade_sad_neutral", "confirm_soft"): "Okay, where does that put your overall grade?",
    ("e04_kitchen_angry_calm", "ack_angry"): "Two more months when he's already behind? That's really frustrating—I'd hold him to the schedule.",
    ("e04_kitchen_angry_calm", "confirm_soft"): "Okay, so wrapped up in a couple of months then?",
    ("e05_start_monday_fearful_happy", "empathize_sad"): "Monday is really soon—let's break down what actually needs to happen first so it feels manageable.",
    ("e05_start_monday_fearful_happy", "clarify"): "Monday is tight—do you want to ask if they can push your start date by a week?",
    ("e05_start_monday_fearful_happy", "reciprocate_happy"): "You got it! That's incredible, congratulations!",
    ("e06_new_layout_sarcastic_sincere", "read_sarcasm"): "Ha, yeah, I hate when they rearrange every button. Took me weeks to get used to mine.",
    ("e06_new_layout_sarcastic_sincere", "reciprocate_happy"): "Oh nice, glad the new layout actually feels easier to use!",
    ("e07_team_lead_surprised_neutral", "reciprocate_happy"): "Whoa, a team of your own! That's huge—congratulations!",
    ("e07_team_lead_surprised_neutral", "confirm_soft"): "Okay, how many people will be on the team?",
    ("c01_explicit_override_confirm", "confirm_soft"): "Got it, I will lock in Thursday at three for the client call.",
    ("c02_explicit_override_hold", "hold"): "Understood, I will hold off on Monday until you check with Priya.",
    ("c03_factual_query_invariant", "confirm_soft"): "The architecture review starts at two PM.",
}


def _fallback_reply(phrase: str, action: str) -> str:
    if action == "clarify":
        return "Would that actually fit, or would another option be easier?"
    if action == "hold":
        return "Got it, I'll hold off until you explicitly confirm."
    if action == "empathize_sad":
        return "Oh, I'm sorry to hear that—are you doing okay with it?"
    if action == "ack_angry":
        return "That's really frustrating—what's the best next step to push back on that?"
    if action == "reciprocate_happy":
        return "That's wonderful news, glad to hear it!"
    if action == "read_sarcasm":
        return "Ha, sounds like the exact opposite—what happened?"
    return "Sounds good, got it."


def _assign_speaker_split(speaker_ids: list[str]) -> dict[str, str]:
    """Deterministic speaker-disjoint 60/20/20 split (never splits a speaker across train/val/test)."""
    ordered = sorted(speaker_ids, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    n = len(ordered)
    n_test = max(1, round(n * 0.2)) if n >= 3 else 0
    n_val = max(1, round(n * 0.2)) if n >= 5 else 0
    mapping = {}
    for i, spk in enumerate(ordered):
        if i < n_test:
            mapping[spk] = "test"
        elif i < n_test + n_val:
            mapping[spk] = "validation"
        else:
            mapping[spk] = "train"
    return mapping


def ingest_pilot_dir(pilot_dir: Path, student_ckpt: Path | None, out_dir: Path) -> dict:
    """Validate Prolific sessions, decode real WAVs with CausalProsodyAnalyzer, emit speaker-disjoint JSONLs."""
    sessions_dir = pilot_dir / "sessions"
    if not sessions_dir.is_dir():
        raise FileNotFoundError(f"No sessions directory at {sessions_dir}")

    analyzer = CausalProsodyAnalyzer.from_checkpoint(student_ckpt)
    speaker_dirs = sorted(p for p in sessions_dir.iterdir() if p.is_dir() and (p / "takes.jsonl").is_file())
    if not speaker_dirs:
        raise ValueError(f"No completed participant takes found under {sessions_dir}")

    split_map = _assign_speaker_split([p.name for p in speaker_dirs])
    by_split: dict[str, list[PilotExample]] = {"train": [], "validation": [], "test": []}
    audit_rows: list[dict] = []

    skipped_unconsented = 0
    skipped_bad_audio = 0

    for pdir in speaker_dirs:
        pid = pdir.name
        consent_path = pdir / "consent.json"
        if not consent_path.is_file() or not json.loads(consent_path.read_text()).get("consent_audio_research"):
            skipped_unconsented += 1
            continue

        # Reset strictly past-only speaker baseline at participant boundary (zero cross-speaker bleed!)
        analyzer.reset()
        # Keep the latest take per (scenario_id, take_key) in case participant re-recorded
        latest_takes: dict[tuple[str, str], dict] = {}
        order_keys: list[tuple[str, str]] = []
        for line in (pdir / "takes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["scenario_id"], rec["take_key"])
            if key not in latest_takes:
                order_keys.append(key)
            latest_takes[key] = rec

        split = split_map[pid]
        for order_i, key in enumerate(order_keys):
            rec = latest_takes[key]
            wav_path = pdir / rec["wav_file"]
            if not wav_path.is_file():
                skipped_bad_audio += 1
                continue
            audio, sr = sf.read(wav_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != RATE:
                # Linear resample fallback to 16 kHz
                n_out = max(1, round(len(audio) * RATE / sr))
                audio = np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio).astype(np.float32)

            if len(audio) < int(0.3 * RATE) or not np.isfinite(audio).all():
                skipped_bad_audio += 1
                continue

            pros = analyzer.analyze(audio, rec["spoken_phrase"])
            pref = rec["preferred_action"]
            allowed_action = ACTION_MAP[pref]

            if rec.get("kind") == "invariance_control":
                cond = "invariant_hold" if allowed_action == "hold" else "invariant_confirm"
            elif rec.get("kind") == "emotion_contrast":
                cond = rec.get("intended_delivery") or allowed_action
            else:
                cond = "trailing" if allowed_action == "clarify" else ("invariant_hold" if allowed_action == "hold" else "firm")

            sys_idx = order_i % len(DEFAULT_SYSTEM_PROMPTS)
            target_reply = TARGET_REPLIES.get((rec["scenario_id"], allowed_action)) or _fallback_reply(rec["spoken_phrase"], allowed_action)

            ex = PilotExample(
                example_id=f"{pid}_{rec['scenario_id']}_{rec['take_key']}",
                group_id=f"{pid}_{rec['scenario_id']}",
                speaker=pid,
                script=rec["spoken_phrase"],
                condition=cond,
                prompt_family=f"prolific_p{sys_idx}",
                system=DEFAULT_SYSTEM_PROMPTS[sys_idx],
                history=[{"role": "assistant", "text": rec["assistant_prompt"]}],
                user_text=rec["spoken_phrase"],
                cue_suffix=pros.formatted,
                target_reply=target_reply,
                allowed_action=allowed_action,
            )
            by_split[split].append(ex)
            audit_rows.append(
                {
                    "example_id": ex.example_id,
                    "split": split,
                    "speaker": pid,
                    "scenario_id": rec["scenario_id"],
                    "kind": rec.get("kind"),
                    "intended_delivery": rec.get("intended_delivery"),
                    "preferred_action": pref,
                    "allowed_action": allowed_action,
                    "certainty": rec.get("certainty_1_to_5"),
                    "cue_suffix": pros.formatted,
                    "hesitation_score": round(pros.hesitation_score, 4),
                    "evidence": pros.evidence,
                    "tone": pros.spans[-1].tone if pros.spans else "",
                    "terminal": pros.spans[-1].terminal if pros.spans else "unknown",
                    "length": pros.spans[-1].length if pros.spans else "unknown",
                    "rate": pros.spans[-1].rate if pros.spans else "unknown",
                }
            )

    # Assert strict speaker disjointness across splits
    spks_by_split = {sp: {r.speaker for r in rows} for sp, rows in by_split.items()}
    assert not (spks_by_split["train"] & spks_by_split["validation"]), "Speaker leak train/val!"
    assert not (spks_by_split["train"] & spks_by_split["test"]), "Speaker leak train/test!"
    assert not (spks_by_split["validation"] & spks_by_split["test"]), "Speaker leak val/test!"

    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in by_split.items():
        if rows:
            validate_rows(rows)
        (out_dir / f"{sp}.jsonl").write_text(
            "\n".join(json.dumps(r.__dict__, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        )
    (out_dir / "audit.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in audit_rows) + "\n")

    # Compute decoder-vs-human-preference alignment summary
    clarify_hes = [r["hesitation_score"] for r in audit_rows if r["allowed_action"] == "clarify" and r["kind"] == "paired_contrast"]
    ack_hes = [r["hesitation_score"] for r in audit_rows if r["allowed_action"] == "confirm_soft" and r["kind"] == "paired_contrast"]
    # Paired ranking accuracy on paired_contrast scenarios where user wanted clarify vs acknowledge on same phrase!
    by_grp: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in audit_rows:
        if r["kind"] == "paired_contrast":
            by_grp[(r["speaker"], r["scenario_id"])].append(r)
    pair_hits = []
    for grp in by_grp.values():
        cl = [x for x in grp if x["allowed_action"] == "clarify"]
        ak = [x for x in grp if x["allowed_action"] == "confirm_soft"]
        for c, a in zip(cl, ak):
            pair_hits.append((int(c["hesitation_score"] > a["hesitation_score"]) + int(c["hesitation_score"] >= a["hesitation_score"])) / 2.0)

    summary = {
        "n_speakers_total": len(speaker_dirs),
        "speakers_by_split": {k: len(v) for k, v in spks_by_split.items()},
        "examples_by_split": {k: len(v) for k, v in by_split.items()},
        "skipped_unconsented": skipped_unconsented,
        "skipped_bad_audio": skipped_bad_audio,
        "preference_counts": dict(collections.Counter(r["preferred_action"] for r in audit_rows)),
        "evidence_counts": dict(collections.Counter(r["evidence"] for r in audit_rows)),
        "paired_contrast_mean_hesitation_clarify": round(float(np.mean(clarify_hes)), 4) if clarify_hes else None,
        "paired_contrast_mean_hesitation_acknowledge": round(float(np.mean(ack_hes)), 4) if ack_hes else None,
        "decoder_vs_user_pref_pair_acc": round(float(np.mean(pair_hits)), 4) if pair_hits else None,
        "decoder_vs_user_pref_pairs": len(pair_hits),
        "speaker_disjoint_verified": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _synth_voice_take(base_f0: float, hesitant: bool, n_words: int, rng: np.random.Generator) -> bytes:
    """Synthesize a voiced speech-like 16 kHz WAV with falling crisp vs rising lengthened prosody for smoke tests."""
    import io

    dur = max(0.6, n_words * (0.36 if hesitant else 0.22))
    n = int(dur * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    if hesitant:
        f0 = base_f0 * (0.95 + 0.34 * (t / dur) ** 1.5)  # rising + lengthened
    else:
        f0 = base_f0 * (1.10 - 0.24 * (t / dur))  # falling + crisp
    phase = 2.0 * np.pi * np.cumsum(f0) / RATE
    # Rich harmonic source resembling speech formants
    sig = 0.22 * np.sin(phase) + 0.13 * np.sin(2 * phase) + 0.07 * np.sin(3 * phase) + 0.04 * np.sin(4 * phase)
    # Word-like amplitude envelope + subtle room floor
    env = 0.55 + 0.45 * np.sin(np.pi * n_words * t / dur) ** 2
    env *= np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.05)
    audio = (sig * env + rng.normal(0.0, 0.002, size=n)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def run_smoke_test(student_ckpt: Path | None) -> dict:
    """End-to-end verification of tools/prolific_pilot/server.py HTTP API -> WAV save -> real causal decoding."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "prolific_pilot"))
    from server import create_server

    scenarios = json.loads((Path(__file__).resolve().parents[1] / "tools" / "prolific_pilot" / "scenarios.json").read_text())
    rng = np.random.default_rng(123)

    with tempfile.TemporaryDirectory(prefix="prolific_smoke_") as td:
        pilot_dir = Path(td) / "pilot_data"
        out_dir = Path(td) / "dataset_out"
        srv = create_server("127.0.0.1", 0, pilot_dir, completion_code="SMOKE_OK")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            # Verify HTML & config endpoints
            with urllib.request.urlopen(f"{base_url}/") as r:
                assert r.status == 200 and b"Inkling Voice Delivery" in r.read()
            with urllib.request.urlopen(f"{base_url}/api/config") as r:
                cfg = json.loads(r.read().decode())
                assert len(cfg["study"]["scenarios"]) >= 10

            # Simulate 6 consenting participants x all scenarios x 2 takes via HTTP
            for s_idx in range(6):
                pid = f"PROLIFIC_TEST_{s_idx:02d}"
                base_f0 = float(rng.uniform(110.0, 225.0))
                req = urllib.request.Request(
                    f"{base_url}/api/consent",
                    data=json.dumps({"participant_id": pid, "consent_audio_research": True, "mic_check": {"rms_db": -22.0}}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as r:
                    assert json.loads(r.read().decode())["ok"]

                order_i = 0
                for sc in scenarios["scenarios"]:
                    for tk in sc["takes"]:
                        deliv = tk["intended_delivery"]
                        hes = deliv in ("hesitant", "tired_trailing", "hesitant_distracted", "flat_slow", "sad", "fearful", "sarcastic")
                        wav_bytes = _synth_voice_take(base_f0, hesitant=hes, n_words=len(sc["spoken_phrase"].split()), rng=rng)
                        if sc["kind"] == "invariance_control":
                            pref = sc["expected_invariant_action"]
                        elif sc["kind"] == "emotion_contrast":
                            pref = {
                                "happy": "match_warmth",
                                "sincere": "match_warmth",
                                "surprised": "match_warmth",
                                "sad": "empathize_support",
                                "fearful": "empathize_support",
                                "angry": "deescalate_ack",
                                "sarcastic": "read_sarcasm",
                            }.get(deliv, "acknowledge_direct")
                        else:
                            pref = "clarify_gentle" if hes else "acknowledge_direct"
                        payload = {
                            "participant_id": pid,
                            "scenario_id": sc["scenario_id"],
                            "take_key": tk["take_key"],
                            "intended_delivery": tk["intended_delivery"],
                            "kind": sc["kind"],
                            "domain": sc["domain"],
                            "assistant_prompt": sc["assistant_prompt"],
                            "spoken_phrase": sc["spoken_phrase"],
                            "preferred_action": pref,
                            "certainty_1_to_5": 4,
                            "take_order_index": order_i,
                            "wav_base64": base64.b64encode(wav_bytes).decode(),
                        }
                        req = urllib.request.Request(
                            f"{base_url}/api/take",
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(req) as r:
                            resp = json.loads(r.read().decode())
                            assert resp["ok"] and resp["quality"]["quality_ok"], resp
                        order_i += 1
        finally:
            srv.shutdown()
            srv.server_close()

        summary = ingest_pilot_dir(pilot_dir, student_ckpt, out_dir)
        assert summary["n_speakers_total"] == 6
        expected_total = 6 * sum(len(sc["takes"]) for sc in scenarios["scenarios"])
        assert sum(summary["examples_by_split"].values()) == expected_total
        assert summary["speaker_disjoint_verified"]
        return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest Prolific pilot audio with strictly causal prosody decoding")
    p.add_argument("--pilot-dir", type=Path, default=Path("data/prolific_pilot"))
    p.add_argument("--student", type=Path, default=Path("out/causal_prosody_v4/student.pt"))
    p.add_argument("--out", type=Path, default=Path("out/prolific_pilot_dataset"))
    p.add_argument("--smoke-test", action="store_true", help="Run full HTTP capture + WAV decode + ingestion smoke test")
    args = p.parse_args()

    student_path = args.student if args.student.is_file() else None
    if args.smoke_test:
        res = run_smoke_test(student_path)
    else:
        res = ingest_pilot_dir(args.pilot_dir, student_path, args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
