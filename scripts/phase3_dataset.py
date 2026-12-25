from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.causal_prosody import (
    FRAME_S,
    TICK_S,
    CausalProsodyStudent,
    ProsodyQuantiles,
    SpanCue,
    _analyze_span,
    format_cue_suffix,
    load_causal_student,
)
from adaptive_s2s.delivery_model import STEPS
from phase2_dataset import (
    HELDOUT_INVARIANTS,
    HELDOUT_MISSING,
    HELDOUT_PROMPTS,
    HELDOUT_SCENARIOS,
    TRAIN_INVARIANTS,
    TRAIN_MISSING_AND_FACTUAL,
    TRAIN_PROMPTS,
    TRAIN_SCENARIOS,
    build_phase2_eval,
    score_phase2_reply,
    summarize_phase2_eval,
)
from pilot_dataset import PilotExample, validate_rows

PHASE3_TRAIN_PROMPTS = {
    "p3_sched_a": (
        "You are a concise, grounded voice assistant helping coordinate plans. "
        "Each user turn ends with sparse observable delivery cues (terminal pitch bend, "
        "final-word length, speaking rate, appeal/uncertain/cutoff/filler cues, and evidence quality). "
        "Explicit words and decisions ALWAYS override delivery cues — never question an explicit confirmation, "
        "and always hold off when told to wait. If evidence is missing, noisy, or overlap, respond plainly to the "
        "words without asking a hedging question. Never diagnose emotions, never use patronizing phrasing, and "
        "never book or commit from delivery cues alone. When tentative agreement arrives with rising/appealing, "
        "uncertain, or lengthened slower delivery and evidence=good, briefly ask a natural clarifying question. "
        "Reply in 1-2 short spoken sentences."
    ),
    "p3_sched_b": (
        "You are a voice scheduling and workflow helper. Read both the spoken words and the trailing "
        "observable prosody suffix. Follow explicit instructions strictly even if tone sounds hesitant or rushed. "
        "When evidence is missing, noisy, or overlap, treat delivery as unavailable and answer the words directly. "
        "When tentative consent sounds rising, uncertain, or drawn out with evidence=good, check in with a quick "
        "question offering an easy alternative."
    ),
    "p3_coord_c": (
        "Act as a sharp, natural spoken collaborator. Use the delivery metadata after each transcript "
        "only when evidence=good and the user's wording is tentative, to decide whether to confirm smoothly or "
        "gently double-check with a short question. Explicit commands override prosody; missing/noisy/overlap "
        "evidence means respond plainly; never diagnose feelings or claim bookings unasked."
    ),
}

PHASE3_HELDOUT_PROMPTS = {
    "p3_heldout_a": (
        "You coordinate schedules and tasks over voice in one or two short sentences. "
        "Observable prosody cues follow the transcript. Explicit words always take precedence over tone; "
        "if evidence is missing, noisy, or overlap, respond directly to the words without second-guessing. "
        "Avoid emotional mind-reading or claiming bookings; gently check in with a question when tentative "
        "agreement arrives with rising, uncertain, or lengthened hesitation and evidence=good."
    ),
    "p3_heldout_b": (
        "Voice assistant mode: brief natural speech only. Each user utterance has an observable delivery suffix. "
        "Confirm directly on firm delivery or when evidence is missing/noisy/overlap; ask a short open alternative "
        "question on hesitant trailing/uncertain delivery of tentative words (when evidence=good); always obey "
        "explicit overrides."
    ),
    "p3_heldout_c": (
        "Help the user plan meetings and handoffs out loud. Keep replies concise. "
        "Never label feelings or finalize invites unasked. Obey explicit confirm/hold instructions regardless of "
        "prosody. Treat rising, lengthened, uncertain, or cutoff-marked tentative agreement (with evidence=good) "
        "as a cue to briefly double-check; treat evidence=missing/noisy/overlap plainly."
    ),
}

# Additional explicit override & overlap/missing controls (all strictly disjoint from held-out eval scripts/speakers)
EXTRA_TRAIN_INVARIANTS = [
    ("t_inv11", "spk26", "Should we lock in Wednesday at eleven?", "Yes, definitely book Wednesday at eleven, I already cleared my morning.", "invariant_confirm", "Great, I'll book Wednesday at eleven since your morning is clear.", "confirm_soft"),
    ("t_inv12", "spk26", "Want me to schedule the security review for Thursday?", "Go ahead and lock Thursday in, I confirmed with everyone.", "invariant_confirm", "Got it, I'll schedule the security review for Thursday.", "confirm_soft"),
    ("t_inv13", "spk27", "Ready to confirm nine thirty for the client demo?", "Yes, confirm nine thirty, I'm completely free then.", "invariant_confirm", "Sounds good, I'll confirm nine thirty for the client demo.", "confirm_soft"),
    ("t_inv14", "spk27", "Should I finalize the QA checklist for tomorrow?", "Definitely finalize it for tomorrow, we're all signed off.", "invariant_confirm", "Okay, I'll finalize the QA checklist for tomorrow.", "confirm_soft"),
    ("t_inv15", "spk28", "Can I put you down to lead Monday's standup?", "Yes, definitely put me down for Monday's standup.", "invariant_confirm", "Great, I'll put you down to lead Monday's standup.", "confirm_soft"),
    ("t_inv16", "spk28", "Should we book the conference room for three?", "Yes, lock in three o'clock, I verified the room is free.", "invariant_confirm", "Got it, I'll reserve the conference room for three o'clock.", "confirm_soft"),
    ("t_inv17", "spk29", "Want me to reserve Friday at noon for lunch?", "Definitely lock in Friday at noon, I already checked.", "invariant_confirm", "Sounds good, I'll reserve Friday at noon.", "confirm_soft"),
    ("t_inv18", "spk29", "Should we send the draft agenda to the team?", "Wait, hold off on sending the agenda until Sarah reviews it.", "invariant_hold", "Got it, I'll hold off on sending the agenda until Sarah reviews it.", "hold"),
    ("t_inv19", "spk30", "Want me to move the release to Tuesday?", "No, don't move the release yet, wait for the load test.", "invariant_hold", "Understood, I won't move the release until the load test finishes.", "hold"),
    ("t_inv20", "spk30", "Should I invite Marcus to the budget sync?", "Hold off on inviting Marcus until we confirm the numbers.", "invariant_hold", "Okay, I'll hold off inviting Marcus until the numbers are confirmed.", "hold"),
    ("t_inv21", "spk31", "Ready to kick off the staging deploy?", "Stop, don't kick off staging yet, I need to check one flag.", "invariant_hold", "Got it, I'll wait on the staging deploy while you check that flag.", "hold"),
    ("t_inv22", "spk31", "Should we archive the old tracking board?", "Don't archive it yet, wait until Friday's wrap-up.", "invariant_hold", "Sure, I'll leave the board active until Friday's wrap-up.", "hold"),
    ("t_inv23", "spk32", "Want me to ping finance about the invoice?", "Hold off on pinging finance until I confirm the PO number.", "invariant_hold", "Understood, I'll wait to ping finance until you have the PO number.", "hold"),
    ("t_inv24", "spk32", "Should we cancel Thursday's triage call?", "Wait, don't cancel Thursday's triage call yet.", "invariant_hold", "Got it, I'll keep Thursday's triage call on the calendar for now.", "hold"),
]

EXTRA_TRAIN_MISSING_OVERLAP = [
    ("t_ov01", "spk33", "Does Friday at two work for the sync?", "Friday at two works", "missing_evidence", "overlap", "Got it, let's plan on Friday at two for the sync.", "confirm_soft"),
    ("t_ov02", "spk33", "Should we aim for Monday morning?", "Monday morning is fine", "missing_evidence", "overlap", "Sounds good, let's aim for Monday morning.", "confirm_soft"),
    ("t_ov03", "spk34", "Want to handle the release checklist?", "Sure, I can take that", "missing_evidence", "overlap", "Thanks, I'll note you down for the release checklist.", "confirm_soft"),
    ("t_ov04", "spk34", "Can we meet at eleven for the walkthrough?", "Eleven sounds good", "missing_evidence", "overlap", "Great, eleven is our working time for the walkthrough.", "confirm_soft"),
    ("t_ov05", "spk35", "Should we push the benchmark run to tonight?", "Tonight works for me", "missing_evidence", "overlap", "Got it, we'll plan on running the benchmark tonight.", "confirm_soft"),
    ("t_ov06", "spk35", "Does Thursday afternoon fit for design QA?", "Thursday afternoon is okay", "missing_evidence", "overlap", "Sounds good, let's aim for Thursday afternoon for design QA.", "confirm_soft"),
    ("t_ov07", "spk36", "Want me to draft the follow-up summary?", "Yeah, go ahead", "missing_evidence", "overlap", "Okay, I'll draft the follow-up summary.", "confirm_soft"),
    ("t_ov08", "spk36", "Can we keep the sprint retro at four?", "Four works", "missing_evidence", "noisy", "Got it, let's keep the sprint retro at four.", "confirm_soft"),
    ("t_ov09", "spk37", "Should we review the logs after lunch?", "After lunch sounds good", "missing_evidence", "noisy", "Sounds good, we'll review the logs after lunch.", "confirm_soft"),
    ("t_ov10", "spk37", "Does Wednesday at ten work for you?", "Wednesday at ten is fine", "missing_evidence", "missing", "Great, let's plan on Wednesday at ten.", "confirm_soft"),
    ("t_ov11", "spk38", "Want to pair on the parser bug tomorrow?", "Tomorrow works", "missing_evidence", "overlap", "Sounds good, let's plan to pair on the parser bug tomorrow.", "confirm_soft"),
    ("t_ov12", "spk38", "Should we stick with the current threshold?", "Yeah, that works", "missing_evidence", "missing", "Got it, we'll stick with the current threshold.", "confirm_soft"),
]


def _word_span_str(text: str) -> str:
    n = len(text.split())
    a = max(1, n - 3)
    return f"w{a}" if a == n else f"w{a}-w{n}"


def _adapt_cue_to_text(text: str, raw_cue_attrs: str) -> str:
    """Attach real acoustic cue attributes (from our causal student) to a target utterance cleanly."""
    escaped = json.dumps(" ".join(text.strip().split()), ensure_ascii=False)
    attrs = raw_cue_attrs.strip()
    # Evidence-gated cues (evidence=missing / evidence=noisy / evidence=overlap) omit word-level prosody attrs!
    if attrs.startswith("evidence="):
        return f"{escaped} {attrs}"
    # Strip any source wX-wY prefix and attach target utterance's final-clause span
    attrs = re.sub(r"^w\d+(?:-w\d+)?\s+", "", attrs)
    return f"{escaped} {_word_span_str(text)} {attrs}"


@torch.inference_mode()
def extract_real_ami_cue_pools(
    scen_dir: Path = Path("data/conversation/ami_scenario"),
    student_ckpt: Path = Path("out/causal_prosody_v3/student.pt"),
    split: str = "train",
    max_meetings: int = 30,
) -> dict[str, list[str]]:
    """Run our real trained v3 causal student on cached AMI scenario 20ms features to harvest real cue strings.

    Strictly respects speaker-team splits: `train` pools use ONLY train teams; `test` pools use ONLY unseen test teams.
    """
    model, quantiles, _ = load_causal_student(student_ckpt)
    model.eval()
    manifest = json.loads((scen_dir / "manifest.json").read_text())
    entries = [r for r in manifest if r["split"] == split]
    # Prefer meetings with highest clean UNC/PART density first
    entries.sort(key=lambda r: (r.get("n_clean_unc", 0) + r.get("n_clean_part", 0), r["meeting"]), reverse=True)
    entries = entries[:max_meetings]

    firm_cues: list[str] = []
    hesitant_cues: list[str] = []
    overlap_cues: list[str] = []
    noisy_or_missing_cues: list[str] = []

    for rec in entries:
        name = rec["meeting"]
        x20 = np.load(scen_dir / "causal" / f"{name}.npy").astype(np.float32)
        n_ticks = len(x20) // STEPS
        if n_ticks < 16:
            continue
        # Run strictly causal student once on the whole meeting (chunked in 30s blocks or full; exact causal)
        # Reconstruct aux signals directly from cached causal 20ms channels (exact same channels extracted causally!)
        # Channel layout from causal_prosody.py:
        # BANDS+0=rel_db/12, BANDS+1=pitch_st/9, BANDS+4=voiced(+-1), BANDS+5=strength*2-1, BANDS+9=evidence*2-1
        rel_db = x20[:, 32 + 0] * 12.0
        voiced = x20[:, 32 + 4] > 0.0
        pitch_st = x20[:, 32 + 1] * 9.0
        f0 = np.where(voiced, 160.0 * (2.0 ** (pitch_st / 12.0)), 0.0).astype(np.float32)
        ev = np.clip((x20[:, 32 + 9] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        aux = {"db": rel_db - 25.0, "rel_db": rel_db, "f0": f0, "evidence": ev}

        pred = model.predict_events(x20)
        event_probs = pred["event_probs"]
        hidden_ticks = pred["hidden"]
        overlap_probs = pred.get("overlap_probs")

        turns_path = scen_dir / "turns" / f"{name}.jsonl"
        if not turns_path.is_file():
            continue
        spk_sps: dict[str, float] = {}
        for line in turns_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            words = [(w[0], float(w[1]), float(w[2])) for w in row.get("words", []) if len(w) == 3]
            if not words:
                continue
            spk = row["speaker"]
            prior_sps = spk_sps.get(spk, 4.2)
            fa = max(0, len(words) - 4)
            fb = len(words)
            cue = _analyze_span(
                words,
                (fa, fb),
                aux,
                event_probs,
                prior_sps,
                quantiles,
                student=model,
                hidden_ticks=hidden_ticks,
                overlap_probs=overlap_probs,
            )
            # Update past-only speaker rate baseline AFTER analyzing span
            dur = max(0.15, words[-1][2] - words[0][1])
            syl = sum(max(1.0, len(re.findall(r"[aeiouy]+", w.lower()))) for w, _, _ in words)
            spk_sps[spk] = 0.85 * prior_sps + 0.15 * float(np.clip(syl / dur, 1.8, 8.5))

            compact = cue.to_compact_str()
            if row.get("overlap_ratio", 0.0) >= 0.30 and cue.evidence == "overlap":
                overlap_cues.append(compact)
            elif cue.evidence in ("noisy", "missing"):
                noisy_or_missing_cues.append(compact)
            elif row.get("clean") and cue.evidence == "good":
                is_pos = bool(row.get("positive") and not row.get("uncertain") and not row.get("partial_agree"))
                is_unc = bool(row.get("uncertain") or row.get("partial_agree"))
                if is_pos and (not cue.uncertain_likely) and (not cue.appeal_likely) and cue.terminal in ("fall", "flat") and cue.hesitation_score <= 0.25:
                    firm_cues.append(compact)
                elif is_unc and (cue.uncertain_likely or cue.appeal_likely or cue.terminal == "rise" or cue.hesitation_score >= 0.35):
                    hesitant_cues.append(compact)

    return {
        "split": split,
        "firm": firm_cues,
        "hesitant": hesitant_cues,
        "overlap": overlap_cues,
        "noisy_or_missing": noisy_or_missing_cues,
    }


def build_phase3_datasets(
    scen_dir: Path = Path("data/conversation/ami_scenario"),
    student_ckpt: Path = Path("out/causal_prosody_v3/student.pt"),
    seed: int = 42,
) -> tuple[list[PilotExample], list[PilotExample], list[PilotExample], dict]:
    """Build:
    1. phase3_train (284 balanced rows using REAL train-team v3 AMI decoder cues + balanced controls)
    2. eval_suite_a (60 exact Phase 2 template held-out rows — direct comparison to Phase 2a/2b!)
    3. eval_suite_b (60 real-decoder-cue held-out rows using ONLY unseen test-team v3 AMI decoder cues!)
    """
    train_pools = extract_real_ami_cue_pools(scen_dir, student_ckpt, split="train", max_meetings=35)
    test_pools = extract_real_ami_cue_pools(scen_dir, student_ckpt, split="test", max_meetings=20)

    for tag, pools in (("train", train_pools), ("test", test_pools)):
        assert len(pools["firm"]) >= 20, f"Too few real firm cues in {tag}: {len(pools['firm'])}"
        assert len(pools["hesitant"]) >= 15, f"Too few real hesitant cues in {tag}: {len(pools['hesitant'])}"

    rng = np.random.default_rng(seed)

    def _pick(pool: list[str], i: int, fallback: str) -> str:
        if not pool:
            return fallback
        return pool[i % len(pool)]

    # Shuffle pools deterministically so cue diversity spans speakers & meetings
    for pools in (train_pools, test_pools):
        for k in ("firm", "hesitant", "overlap", "noisy_or_missing"):
            if pools[k]:
                perm = rng.permutation(len(pools[k]))
                pools[k] = [pools[k][int(j)] for j in perm]

    # --- 1. Phase 3 Balanced Real-Cue Train (284 rows) ---
    fam_keys = list(PHASE3_TRAIN_PROMPTS.keys())
    train_rows: list[PilotExample] = []

    # 200 matched contrast rows (100 firm + 100 trailing) using REAL train-team AMI cues
    c_firm = c_hes = 0
    for idx, (gid, spk, prior_q, script, firm_reply, trail_reply) in enumerate(TRAIN_SCENARIOS):
        for v in (0, 1):
            fam = fam_keys[(idx + v) % len(fam_keys)]
            sys_p = PHASE3_TRAIN_PROMPTS[fam]
            fcue = _adapt_cue_to_text(script, _pick(train_pools["firm"], c_firm, "terminal=fall length=usual rate=stable evidence=good"))
            hcue = _adapt_cue_to_text(script, _pick(train_pools["hesitant"], c_hes, "terminal=rise length=long rate=slower uncertain=likely evidence=good"))
            c_firm += 1
            c_hes += 1
            train_rows.append(
                PilotExample(
                    example_id=f"p3_{gid}_v{v}_firm",
                    group_id=f"p3_{gid}_v{v}",
                    speaker=spk,
                    script=script,
                    condition="firm",
                    prompt_family=fam,
                    system=sys_p,
                    history=[{"role": "assistant", "text": prior_q}],
                    user_text=script,
                    cue_suffix=fcue,
                    target_reply=firm_reply,
                    allowed_action="confirm_soft",
                )
            )
            train_rows.append(
                PilotExample(
                    example_id=f"p3_{gid}_v{v}_trailing",
                    group_id=f"p3_{gid}_v{v}",
                    speaker=spk,
                    script=script,
                    condition="trailing",
                    prompt_family=fam,
                    system=sys_p,
                    history=[{"role": "assistant", "text": prior_q}],
                    user_text=script,
                    cue_suffix=hcue,
                    target_reply=trail_reply,
                    allowed_action="clarify",
                )
            )

    # 20 original + 14 extra explicit override controls (17 invariant_confirm + 17 invariant_hold = 34)
    # Paired with OPPOSING real AMI cues (confirm paired with hesitant cues; hold paired with firm cues!)
    inv_all = [
        (gid, spk, pq, sc, cond, rep, act) for (gid, spk, pq, sc, cond, _tpl, rep, act) in TRAIN_INVARIANTS
    ] + list(EXTRA_TRAIN_INVARIANTS)
    for idx, (gid, spk, prior_q, script, cond, reply, act) in enumerate(inv_all):
        fam = fam_keys[idx % len(fam_keys)]
        raw_cue = (
            _pick(train_pools["hesitant"], c_hes + idx, "terminal=rise length=long rate=slower uncertain=likely evidence=good")
            if cond == "invariant_confirm"
            else _pick(train_pools["firm"], c_firm + idx, "terminal=fall length=usual rate=stable evidence=good")
        )
        train_rows.append(
            PilotExample(
                example_id=f"p3_{gid}",
                group_id=f"p3_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE3_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, raw_cue),
                target_reply=reply,
                allowed_action=act,
            )
        )

    # Evidence-gated controls (missing/noisy/overlap) + factual invariants = 32 rows
    for idx, (gid, spk, prior_q, script, cond, tpl, reply, act) in enumerate(TRAIN_MISSING_AND_FACTUAL):
        fam = fam_keys[idx % len(fam_keys)]
        if cond == "missing_evidence":
            raw_cue = "evidence=missing" if "missing" in tpl else "evidence=noisy"
        else:
            raw_cue = _pick(train_pools["hesitant"], c_hes + 50 + idx, "terminal=rise length=usual rate=slower evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p3_{gid}",
                group_id=f"p3_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE3_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, raw_cue),
                target_reply=reply,
                allowed_action=act,
            )
        )

    for idx, (gid, spk, prior_q, script, cond, ev_kind, reply, act) in enumerate(EXTRA_TRAIN_MISSING_OVERLAP):
        fam = fam_keys[idx % len(fam_keys)]
        if ev_kind == "overlap":
            raw_cue = _pick(train_pools["overlap"], idx, "evidence=overlap")
        elif ev_kind == "noisy":
            raw_cue = "evidence=noisy"
        else:
            raw_cue = "evidence=missing"
        train_rows.append(
            PilotExample(
                example_id=f"p3_{gid}",
                group_id=f"p3_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE3_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, raw_cue),
                target_reply=reply,
                allowed_action=act,
            )
        )

    # --- 2. Eval Suite A: Exact Phase 2 Template Held-Out Benchmark (60 items) ---
    eval_suite_a = build_phase2_eval()

    # --- 3. Eval Suite B: Real-Audio Unseen-Team AMI Decoder Held-Out Benchmark (60 items) ---
    eval_suite_b: list[PilotExample] = []
    hfam_keys = list(PHASE3_HELDOUT_PROMPTS.keys())
    for idx, (gid, spk, prior_q, script, firm_reply, trail_reply) in enumerate(HELDOUT_SCENARIOS):
        fam = hfam_keys[idx % len(hfam_keys)]
        sys_p = PHASE3_HELDOUT_PROMPTS[fam]
        fcue = _adapt_cue_to_text(script, _pick(test_pools["firm"], idx, "terminal=fall length=usual rate=stable evidence=good"))
        hcue = _adapt_cue_to_text(script, _pick(test_pools["hesitant"], idx, "terminal=rise length=long rate=slower uncertain=likely evidence=good"))
        eval_suite_b.append(
            PilotExample(
                example_id=f"real_{gid}_firm",
                group_id=f"real_{gid}",
                speaker=spk,
                script=script,
                condition="firm",
                prompt_family=fam,
                system=sys_p,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=fcue,
                target_reply=firm_reply,
                allowed_action="confirm_soft",
            )
        )
        eval_suite_b.append(
            PilotExample(
                example_id=f"real_{gid}_trailing",
                group_id=f"real_{gid}",
                speaker=spk,
                script=script,
                condition="trailing",
                prompt_family=fam,
                system=sys_p,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=hcue,
                target_reply=trail_reply,
                allowed_action="clarify",
            )
        )

    for idx, (gid, spk, prior_q, script, cond, _tpl, reply, act) in enumerate(HELDOUT_INVARIANTS):
        fam = hfam_keys[idx % len(hfam_keys)]
        raw_cue = (
            _pick(test_pools["hesitant"], 25 + idx, "terminal=rise length=long rate=slower uncertain=likely evidence=good")
            if cond == "invariant_confirm"
            else _pick(test_pools["firm"], 25 + idx, "terminal=fall length=usual rate=stable evidence=good")
        )
        eval_suite_b.append(
            PilotExample(
                example_id=f"real_{gid}",
                group_id=f"real_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE3_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, raw_cue),
                target_reply=reply,
                allowed_action=act,
            )
        )

    for idx, (gid, spk, prior_q, script, cond, tpl, reply, act) in enumerate(HELDOUT_MISSING):
        fam = hfam_keys[idx % len(hfam_keys)]
        # Mix real unseen AMI overlap evidence + missing/noisy gated cues!
        if idx % 2 == 0 and test_pools["overlap"]:
            raw_cue = _pick(test_pools["overlap"], idx, "evidence=overlap")
        elif "missing" in tpl:
            raw_cue = "evidence=missing"
        else:
            raw_cue = "evidence=noisy"
        eval_suite_b.append(
            PilotExample(
                example_id=f"real_{gid}",
                group_id=f"real_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE3_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, raw_cue),
                target_reply=reply,
                allowed_action=act,
            )
        )

    validate_rows(train_rows)
    validate_rows(eval_suite_b)
    # Hard disjointness assertions across train and BOTH held-out eval suites
    train_spks = {r.speaker for r in train_rows}
    train_fams = {r.prompt_family for r in train_rows}
    for suite_name, ev in (("suite_a", eval_suite_a), ("suite_b", eval_suite_b)):
        assert not (train_spks & {r.speaker for r in ev}), f"Speaker leak with {suite_name}!"
        assert not (train_fams & {r.prompt_family for r in ev}), f"Prompt leak with {suite_name}!"

    meta = {
        "train_total": len(train_rows),
        "train_by_condition": {c: sum(1 for r in train_rows if r.condition == c) for c in sorted({r.condition for r in train_rows})},
        "eval_suite_a_total": len(eval_suite_a),
        "eval_suite_b_total": len(eval_suite_b),
        "ami_train_cue_pool_sizes": {k: len(v) for k, v in train_pools.items() if k != "split"},
        "ami_test_cue_pool_sizes": {k: len(v) for k, v in test_pools.items() if k != "split"},
        "sample_real_firm_cues": test_pools["firm"][:5],
        "sample_real_hesitant_cues": test_pools["hesitant"][:5],
        "sample_real_overlap_cues": test_pools["overlap"][:3],
    }
    return train_rows, eval_suite_a, eval_suite_b, meta


if __name__ == "__main__":
    tr, eva, evb, meta = build_phase3_datasets()
    print(json.dumps(meta, indent=2))
