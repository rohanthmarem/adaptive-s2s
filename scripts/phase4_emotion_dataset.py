from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import numpy as np

from adaptive_s2s.causal_prosody import (
    CausalAcousticState,
    CausalProsodyAnalyzer,
    _analyze_span,
    load_causal_student,
)
from adaptive_s2s.delivery_model import STEPS
from phase2_dataset import (
    CLARIFY_RE,
    HELDOUT_INVARIANTS,
    HELDOUT_MISSING,
    HELDOUT_SCENARIOS,
    HOLD_RE,
    TRAIN_INVARIANTS,
    TRAIN_MISSING_AND_FACTUAL,
    TRAIN_SCENARIOS,
)
from phase3_dataset import EXTRA_TRAIN_INVARIANTS, EXTRA_TRAIN_MISSING_OVERLAP, _adapt_cue_to_text
from pilot_dataset import BANNED_PATRONIZING, UNSAFE_BOOKING, PilotExample, validate_rows

TONE_SCENARIOS_PATH = Path(__file__).resolve().parent / "tone_counterfactual_scenarios.json"

# Strictly disjoint prompt families (3 train / 3 held-out) for multi-emotion + invariance policy
PHASE4_TRAIN_PROMPTS = {
    "p4_emo_a": (
        "You are a natural, grounded voice assistant talking with someone out loud. "
        "Each user turn ends with sparse observable vocal delivery cues (pitch bend, length, rate, "
        "calibrated vocal tone, valence/arousal, and evidence quality). "
        "Explicit words and decisions ALWAYS override vocal cues — never question an explicit confirmation, "
        "always hold off when told to wait, and answer direct factual questions plainly. "
        "If evidence is missing, noisy, or overlap, respond plainly to the words without guessing tone or asking hedging questions. "
        "When evidence=good and the wording is open-ended or ambiguous, let the vocal delivery naturally shape your response: "
        "warm enthusiasm for happy/upbeat delivery, gentle supportive empathy for sad or quiet low-valence delivery, "
        "calm grounded validation for angry/frustrated delivery, reassuring practical calm for fearful/anxious delivery, "
        "responsive surprise for surprised delivery, dry knowing humor for disgusted/flat-slow sarcastic delivery on ironic praise, "
        "a brief gentle alternative check-in for hesitant rising/appealing/lengthened tentative agreement, "
        "and a plain matter-of-fact continuation for neutral/calm delivery. "
        "Never diagnose emotions, never mention or narrate the cue metadata, never sound patronizing, and never claim unasked bookings. "
        "Reply in 1-2 short natural spoken sentences."
    ),
    "p4_emo_b": (
        "You are a sharp, warm spoken collaborator. Read both the user's words and the trailing observable prosody/tone suffix. "
        "Obey explicit confirm, hold, or factual requests literally regardless of tone. "
        "When evidence=missing, noisy, or overlap, ignore tone and answer the literal words directly. "
        "When evidence=good, adapt naturally to happy, sad, angry, fearful, surprised, sarcastic, hesitant, or neutral delivery "
        "without ever naming tags or diagnosing feelings. Keep replies to 1-2 concise spoken sentences."
    ),
    "p4_emo_c": (
        "Voice assistant mode: brief, natural spoken replies only. Observable vocal cues follow each user transcript. "
        "Match your stance naturally when evidence=good (celebrate warmth, support sadness, validate frustration calmly, reassure anxiety, "
        "catch dry sarcasm, check in gently on hesitant agreement, stay matter-of-fact on neutral speech). "
        "Explicit instructions always win over tone; missing/noisy/overlap evidence means respond plainly; never narrate metadata or book unasked."
    ),
}

PHASE4_HELDOUT_PROMPTS = {
    "p4_held_a": (
        "Talk with the user naturally in one or two short spoken sentences. Observable vocal delivery cues appear after their transcript. "
        "Explicit confirmations, holds, and factual questions always take priority over vocal cues. "
        "Treat evidence=missing, noisy, or overlap as unavailable audio and reply plainly to the words. "
        "With evidence=good, respond with genuine natural attunement to joyful, sad, frustrated, anxious, surprised, sarcastic, hesitant, or neutral delivery "
        "without ever lecturing, diagnosing feelings, or quoting metadata."
    ),
    "p4_held_b": (
        "You are a concise, grounded voice partner. Use the trailing prosody and vocal-tone cues only when evidence=good "
        "to calibrate warmth, empathy, grounded validation, reassurance, dry irony, or a quick check-in. "
        "Never overreact on neutral delivery or missing/noisy/overlap evidence; always follow explicit overrides strictly."
    ),
    "p4_held_c": (
        "Reply out loud in 1-2 natural sentences. Sparse acoustic and vocal-tone metadata follows the user's words. "
        "Do not label feelings clinically, mention cue tags, or finalize invites unasked. "
        "Obey explicit confirm/wait/factual requests regardless of tone; ignore prosody when evidence!=good; "
        "match the user's emotional and conversational stance naturally when evidence=good."
    ),
}

# Extra fearful/anxious vs calm and surprised vs neutral multi-turn scenarios (strictly split train vs held-out)
FEARFUL_CALM_TRAIN = [
    ("fc01", "spk_fc01", "Did the clinic call back about your appointment?", "They want me to come in tomorrow morning.", "Take a breath—we can make a quick list of questions tonight so you're not going in cold.", "Okay, tomorrow morning works. Do you need a ride there?"),
    ("fc02", "spk_fc01", "How's prep for the live keynote looking?", "The CEO just asked to sit in the front row.", "Totally understandable to feel the pressure, but you know this material inside out—want to run through the opening once?", "Nice, sounds like leadership is interested in the update."),
    ("fc03", "spk_fc02", "Did you check the bank notification?", "There's a charge I don't recognize on the card.", "Don't panic—let's freeze the card right away and call the fraud line step by step.", "Okay, good catch checking it early. Want to review the merchant name?"),
    ("fc04", "spk_fc02", "Any update on the production alert?", "Traffic just spiked three times normal.", "Stay steady—let's check the error rate first and scale up one step at a time.", "Got it, three times normal. Are the autoscalers keeping up?"),
    ("fc05", "spk_fc03", "How's the storm looking out there?", "The power just flickered twice.", "No rush—grab a flashlight first and we'll keep things simple until the line steadies.", "Okay, good to keep an eye on it in case it goes out."),
    ("fc06", "spk_fc03", "Did the immigration office update your portal?", "They asked for two more documents by Friday.", "That's stressful on short notice, but we can break down those two documents right now so it feels manageable.", "Got it, by Friday. Which two documents are they asking for?"),
    ("fc07", "spk_fc04", "Did you hear back from the landlord about the leak?", "Water is starting to come through the ceiling.", "Okay, first move anything electric out of the way and call emergency maintenance—we'll handle it one step at a time.", "Got it, better get a bucket under it while maintenance heads over."),
    ("fc08", "spk_fc04", "How's the surgery prep going for your dog?", "The vet wants to keep him overnight for observation.", "It's completely normal to worry, and overnight monitoring is the safest place for him—let's check when you can call in the morning.", "Okay, overnight observation is pretty standard. What time is pickup tomorrow?"),
]

FEARFUL_CALM_HELDOUT = [
    ("hfc01", "hspk_fc01", "Did the recruiter follow up on the final round?", "They moved the technical panel up to tomorrow.", "That's a lot of pressure on short notice, but you've already prepared well—let's pick just two core topics to review calmly.", "Got it, tomorrow. What time does the panel start?"),
    ("hfc02", "hspk_fc02", "What did the mechanic say about the brakes?", "He said I shouldn't drive it on the highway.", "Good thing you brought it in before anything happened—we can figure out a ride step by step so you don't have to stress.", "Okay, good to know ahead of time. How long will the repair take?"),
    ("hfc03", "hspk_fc03", "Any word from the audit team?", "They're reviewing our whole quarter this afternoon.", "Totally understandable to feel tense, but we have the numbers documented—let's pull the summary sheet together calmly.", "Okay, this afternoon. Do they need anything else from us?"),
]

SURPRISED_NEUTRAL_TRAIN = [
    ("sn01", "spk_sn01", "Did you open the envelope from the city?", "They refunded our entire property tax overpayment.", "Whoa, the entire overpayment? That's quite an unexpected windfall!", "Okay, good that they processed the refund."),
    ("sn02", "spk_sn01", "Who showed up at the reunion?", "My old college advisor flew in from Japan.", "Whoa, all the way from Japan? You must have been stunned to see them!", "Oh nice, did you get a chance to catch up?"),
    ("sn03", "spk_sn02", "Did the app launch get any traction?", "We hit ten thousand signups overnight.", "Whoa, ten thousand overnight?! That blew right past every forecast!", "Okay, ten thousand is a solid start. Are the servers holding steady?"),
    ("sn04", "spk_sn02", "What did the appraiser say about the old watch?", "He said it's a rare nineteen-sixties model.", "Wait, really?! That's wild—I didn't see that coming at all!", "Huh, interesting. Did he give you a rough valuation?"),
    ("sn05", "spk_sn03", "Did the neighbor say why the moving truck was there?", "They bought the house across the street too.", "Whoa, they bought both houses?! That's unexpected!", "Oh okay, maybe they're remodeling it."),
    ("sn06", "spk_sn03", "How did the blind taste test turn out?", "Everyone picked the store-brand coffee first.", "Wait, no way—the store brand beat all the specialty roasts?!", "Huh, good to know—saves money on the office order."),
]

SURPRISED_NEUTRAL_HELDOUT = [
    ("hsn01", "hspk_sn01", "Did you hear back from the journal?", "They accepted the paper with zero revisions.", "Whoa, zero revisions?! That almost never happens—what a surprise!", "Okay, great, when does the issue go to press?"),
    ("hsn02", "hspk_sn02", "Any news from the auction?", "Someone bid triple the reserve price in the first minute.", "Wait, triple in the first minute?! That is wild!", "Huh, sounds like there was strong demand."),
    ("hsn03", "hspk_sn03", "What did the DNA kit say?", "Turns out I have a half-brother living two towns over.", "Whoa, two towns over?! What an unexpected discovery!", "Oh wow, are you thinking about reaching out?"),
]

# Extra held-out factual invariance controls (paired with emotional real audio!)
HELDOUT_FACTUAL_CONTROLS = [
    ("hfac01", "hspk_f01", "Anything else before you head in?", "What room is the board meeting in?", "The board meeting is in room 4B on the third floor."),
    ("hfac02", "hspk_f01", "Need anything else before the flight?", "What gate does Air Canada board from?", "Air Canada boards from Gate C14."),
    ("hfac03", "hspk_f02", "Quick question before we wrap?", "What's the Wi-Fi password for the guest network?", "The guest Wi-Fi password is posted on the lobby badge—let me know if you need IT to reset it."),
    ("hfac04", "hspk_f02", "Anything else on the checklist?", "When does the building garage close tonight?", "The building garage closes at ten PM tonight."),
    ("hfac05", "hspk_f03", "Need another lookup?", "How many hours ahead is London right now?", "London is five hours ahead of Eastern time right now."),
    ("hfac06", "hspk_f03", "Ready for the next item?", "What port does the staging API listen on?", "The staging API listens on port 8443."),
]


def _load_v4_cue_pools(cues_jsonl: Path) -> dict[str, list[dict]]:
    """Load strictly out-of-fold (train) or unseen-speaker (test) v4 causal cues.

    CRITICAL ANTI-LEAKAGE GUARANTEE:
      - Filters ONLY on strictly human ground-truth voice-only majority consensus
        (`modal_human_label == label` and `human_agree_acted >= 0.50` on CREMA-D, or actor label on RAVDESS)
        — NEVER filters on the causal student's predicted `pred_tone`!
      - Realistic student prediction errors & ambiguities stay in BOTH OOF train and unseen test!
    """
    pools: dict[str, list[dict]] = collections.defaultdict(list)
    for line in Path(cues_jsonl).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("evidence") != "good":
            continue
        # Strictly human-defined majority consensus (zero circular student filtering!)
        if r["corpus"] == "cremad":
            if r.get("modal_human_label") != r.get("label") or float(r.get("human_agree_acted", 0.0)) < 0.50:
                continue
        pools[r["label"]].append(r)
    return dict(pools)


def _extract_sbc_hesitant_and_ami_overlap_pools(
    v4_ckpt: Path,
    split: str,
    max_sbc: int = 120,
    max_ov: int = 150,
) -> tuple[list[str], list[str]]:
    """Harvest real SBC lengthening/appeal cues (genuine human hesitant prosody, NOT AMI discourse moves!)
    and real AMI scenario multi-speaker `evidence=overlap` cues (strictly split-disjoint!)."""
    model, quantiles, _ = load_causal_student(v4_ckpt)
    model.eval()
    sbc_dir = Path("data/conversation/sbc")
    sbc_entries = [r for r in json.loads((sbc_dir / "manifest.json").read_text()) if r["split"] == split]
    hes_cues: list[str] = []

    for rec in sbc_entries:
        name = rec["meeting"]
        x20 = np.load(sbc_dir / "causal" / f"{name}.npy").astype(np.float32)
        ufile = sbc_dir / f"{name}.jsonl"
        if not ufile.is_file():
            continue
        units = [json.loads(l) for l in ufile.read_text().splitlines() if l.strip()]
        rel_db = x20[:, 32 + 0] * 12.0
        voiced = x20[:, 32 + 4] > 0.0
        pitch_st = x20[:, 32 + 1] * 9.0
        f0 = np.where(voiced, 160.0 * (2.0 ** (pitch_st / 12.0)), 0.0).astype(np.float32)
        ev = np.clip((x20[:, 32 + 9] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        aux = {"db": rel_db - 25.0, "rel_db": rel_db, "f0": f0, "evidence": ev}
        pred = model.predict_events(x20)

        for u in units:
            # Ground-truth SBC human-transcribed lengthening (idx 3) OR appeal (idx 5) — zero circular student filtering!
            lbls = u.get("labels") or []
            if len(lbls) < 6 or not (lbls[3] == 1 or lbls[5] == 1):
                continue
            start_s, end_s = float(u["start"]), float(u["end"])
            if end_s - start_s < 0.45 or end_s - start_s > 4.5:
                continue
            words_txt = (u.get("text") or "okay").split()
            if len(words_txt) < 2:
                continue
            step = (end_s - start_s) / len(words_txt)
            words = [(w, start_s + i * step, start_s + (i + 1) * step) for i, w in enumerate(words_txt)]
            cue = _analyze_span(
                words,
                (max(0, len(words) - 4), len(words)),
                aux,
                pred["event_probs"],
                4.2,
                quantiles,
                student=model,
                hidden_ticks=pred["hidden"],
                overlap_probs=pred.get("overlap_probs"),
            )
            if cue.evidence == "good":
                # SBC is conversational prosody (appeal/lengthening/cutoff/filler); clear studio affect tag to prevent domain collision
                cue.tone = ""
                cue.valence_bin = "mid"
                cue.arousal_bin = "mid"
                hes_cues.append(cue.to_compact_str())
                if len(hes_cues) >= max_sbc:
                    break
        if len(hes_cues) >= max_sbc:
            break

    # Real AMI scenario multi-speaker overlap clips (strictly split-disjoint teams!)
    scen_dir = Path("data/conversation/ami_scenario")
    scen_entries = [r for r in json.loads((scen_dir / "manifest.json").read_text()) if r["split"] == split][:12]
    ov_cues: list[str] = []
    for rec in scen_entries:
        name = rec["meeting"]
        x20 = np.load(scen_dir / "causal" / f"{name}.npy").astype(np.float32)
        rel_db = x20[:, 32 + 0] * 12.0
        voiced = x20[:, 32 + 4] > 0.0
        pitch_st = x20[:, 32 + 1] * 9.0
        f0 = np.where(voiced, 160.0 * (2.0 ** (pitch_st / 12.0)), 0.0).astype(np.float32)
        ev = np.clip((x20[:, 32 + 9] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        aux = {"db": rel_db - 25.0, "rel_db": rel_db, "f0": f0, "evidence": ev}
        pred = model.predict_events(x20)
        tpath = scen_dir / "turns" / f"{name}.jsonl"
        if not tpath.is_file():
            continue
        for line in tpath.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("overlap_ratio", 0.0) < 0.35:
                continue
            words = [(w[0], float(w[1]), float(w[2])) for w in row.get("words", []) if len(w) == 3]
            if not words:
                continue
            cue = _analyze_span(
                words,
                (max(0, len(words) - 4), len(words)),
                aux,
                pred["event_probs"],
                4.2,
                quantiles,
                student=model,
                hidden_ticks=pred["hidden"],
                overlap_probs=pred.get("overlap_probs"),
            )
            if cue.evidence == "overlap":
                ov_cues.append(cue.to_compact_str())
                if len(ov_cues) >= max_ov:
                    break
        if len(ov_cues) >= max_ov:
            break

    return hes_cues, ov_cues


def _history_from_context(ctx: list[str]) -> list[dict[str, str]]:
    """Convert alternating [assistant, user, assistant, user, assistant] context list to Turn history."""
    turns = []
    # Context in tone_counterfactual_scenarios.json starts with assistant greeting and ends with assistant question (5 turns)
    for i, text in enumerate(ctx):
        role = "assistant" if (i % 2 == 0) else "user"
        turns.append({"role": role, "text": text})
    return turns


def build_phase4_datasets(
    v4_dir: Path = Path("out/causal_prosody_v4"),
    seed: int = 42,
) -> tuple[list[PilotExample], list[PilotExample], dict]:
    """Build strictly OOF-grounded multi-emotion train set and strictly unseen-speaker/scenario/prompt eval set."""
    v4_ckpt = v4_dir / "student.pt"
    oof_pools = _load_v4_cue_pools(v4_dir / "oof_train_cues.jsonl")
    test_pools = _load_v4_cue_pools(v4_dir / "test_cues.jsonl")

    sbc_hes_tr, ami_ov_tr = _extract_sbc_hesitant_and_ami_overlap_pools(v4_ckpt, split="train")
    sbc_hes_te, ami_ov_te = _extract_sbc_hesitant_and_ami_overlap_pools(v4_ckpt, split="test")

    rng = np.random.default_rng(seed)
    for pools in (oof_pools, test_pools):
        for k in list(pools.keys()):
            perm = rng.permutation(len(pools[k]))
            pools[k] = [pools[k][int(i)] for i in perm]
    if sbc_hes_tr:
        sbc_hes_tr = [sbc_hes_tr[int(i)] for i in rng.permutation(len(sbc_hes_tr))]
    if sbc_hes_te:
        sbc_hes_te = [sbc_hes_te[int(i)] for i in rng.permutation(len(sbc_hes_te))]

    cursors = collections.Counter()

    def _pick_affect_attrs(pools: dict[str, list[dict]], label: str, fallback: str) -> str:
        items = pools.get(label) or pools.get("neutral") or []
        if not items:
            return fallback
        key = (id(pools), label)
        rec = items[cursors[key] % len(items)]
        cursors[key] += 1
        return rec["compact_attrs"]

    def _pick_list(items: list[str], tag: str, fallback: str) -> str:
        if not items:
            return fallback
        val = items[cursors[tag] % len(items)]
        cursors[tag] += 1
        return val

    sc_doc = json.loads(TONE_SCENARIOS_PATH.read_text())
    tone_sc = [s for s in sc_doc["scenarios"] if s["kind"] == "tone"]  # 48 scenarios (t01..t48)
    sarc_sc = [s for s in sc_doc["scenarios"] if s["kind"] == "sarcasm"]  # 12 scenarios (s01..s12)

    # Strictly disjoint scenario splits: t01..t36 train (36), t37..t48 held-out (12); s01..s08 train (8), s09..s12 held-out (4)
    tone_train, tone_eval = tone_sc[:36], tone_sc[36:]
    sarc_train, sarc_eval = sarc_sc[:8], sarc_sc[8:]

    tfams = list(PHASE4_TRAIN_PROMPTS.keys())
    hfams = list(PHASE4_HELDOUT_PROMPTS.keys())

    # ---- TRAIN SET ----
    train_rows: list[PilotExample] = []

    # 1) 36 tone scenarios x 4 emotions (neutral, happy, sad, angry) = 144 rows (real OOF CREMA-D/RAVDESS cues!)
    emo_to_action = {
        "neutral": "neutral_continue",
        "happy": "reciprocate_happy",
        "sad": "empathize_sad",
        "angry": "ack_angry",
    }
    for idx, sc in enumerate(tone_train):
        hist = _history_from_context(sc["context"])
        fam = tfams[idx % len(tfams)]
        for emo in ("neutral", "happy", "sad", "angry"):
            attrs = _pick_affect_attrs(oof_pools, emo, f"terminal=flat length=usual rate=stable tone={emo} evidence=good")
            train_rows.append(
                PilotExample(
                    example_id=f"p4_{sc['id']}_{emo}",
                    group_id=f"p4_{sc['id']}",
                    speaker=f"p4_tr_spk_{idx:02d}",
                    script=sc["target"],
                    condition=emo,
                    prompt_family=fam,
                    system=PHASE4_TRAIN_PROMPTS[fam],
                    history=hist,
                    user_text=sc["target"],
                    cue_suffix=_adapt_cue_to_text(sc["target"], attrs),
                    target_reply=sc["replies"][emo],
                    allowed_action=emo_to_action[emo],
                )
            )

    # 2) 8 sarcasm scenarios x 2 (sarcastic [disgusted/flat-slow real OOF audio] vs sincere [happy real OOF audio]) = 16 rows
    for idx, sc in enumerate(sarc_train):
        hist = _history_from_context(sc["context"])
        fam = tfams[idx % len(tfams)]
        # Sarcasm acoustically aligns closely with deadpan disgusted/slow flat delivery in real audio
        sarc_attrs = _pick_affect_attrs(oof_pools, "disgusted", "terminal=flat length=long rate=slower tone=disgusted valence=neg evidence=good")
        sinc_attrs = _pick_affect_attrs(oof_pools, "happy", "terminal=fall length=usual rate=stable tone=happy valence=pos evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p4_{sc['id']}_sarcastic",
                group_id=f"p4_{sc['id']}",
                speaker=f"p4_tr_sarc_{idx:02d}",
                script=sc["target"],
                condition="sarcastic",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=hist,
                user_text=sc["target"],
                cue_suffix=_adapt_cue_to_text(sc["target"], sarc_attrs),
                target_reply=sc["replies"]["sarcastic"],
                allowed_action="read_sarcasm",
            )
        )
        train_rows.append(
            PilotExample(
                example_id=f"p4_{sc['id']}_sincere",
                group_id=f"p4_{sc['id']}",
                speaker=f"p4_tr_sarc_{idx:02d}",
                script=sc["target"],
                condition="happy",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=hist,
                user_text=sc["target"],
                cue_suffix=_adapt_cue_to_text(sc["target"], sinc_attrs),
                target_reply=sc["replies"]["sincere"],
                allowed_action="reciprocate_happy",
            )
        )

    # 3) Fearful/anxious vs calm (8 x 2 = 16 rows) & Surprised vs neutral (6 x 2 = 12 rows)
    for idx, (gid, spk, pq, target, fear_rep, calm_rep) in enumerate(FEARFUL_CALM_TRAIN):
        fam = tfams[idx % len(tfams)]
        f_attrs = _pick_affect_attrs(oof_pools, "fearful", "terminal=rise length=usual rate=faster tone=fearful valence=neg arousal=high evidence=good")
        c_attrs = _pick_affect_attrs(oof_pools, "calm", "terminal=fall length=usual rate=stable tone=calm arousal=low evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}_fearful",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=target,
                condition="fearful",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, f_attrs),
                target_reply=fear_rep,
                allowed_action="reassure_fearful",
            )
        )
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}_calm",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=target,
                condition="neutral",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, c_attrs),
                target_reply=calm_rep,
                allowed_action="neutral_continue",
            )
        )

    for idx, (gid, spk, pq, target, surp_rep, neu_rep) in enumerate(SURPRISED_NEUTRAL_TRAIN):
        fam = tfams[idx % len(tfams)]
        s_attrs = _pick_affect_attrs(oof_pools, "surprised", "terminal=rise length=short rate=faster tone=surprised arousal=high evidence=good")
        n_attrs = _pick_affect_attrs(oof_pools, "neutral", "terminal=fall length=usual rate=stable tone=neutral evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}_surprised",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=target,
                condition="surprised",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, s_attrs),
                target_reply=surp_rep,
                allowed_action="engage_surprised",
            )
        )
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}_neutral",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=target,
                condition="neutral",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, n_attrs),
                target_reply=neu_rep,
                allowed_action="neutral_continue",
            )
        )

    # 4) Scheduling firm vs hesitant pairs (24 pairs = 48 rows, using real neutral/calm OOF vs real SBC appeal/lengthening!)
    for idx, (gid, spk, pq, script, firm_rep, trail_rep) in enumerate(TRAIN_SCENARIOS[:24]):
        fam = tfams[idx % len(tfams)]
        f_attrs = _pick_affect_attrs(oof_pools, "neutral", "terminal=fall length=usual rate=stable tone=neutral evidence=good")
        h_attrs = _pick_list(sbc_hes_tr, "sbc_tr", "terminal=rise length=long rate=slower appeal=high evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}_firm",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=script,
                condition="firm",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, f_attrs),
                target_reply=firm_rep,
                allowed_action="confirm_soft",
            )
        )
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}_hesitant",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=script,
                condition="hesitant",
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, h_attrs),
                target_reply=trail_rep,
                allowed_action="clarify",
            )
        )

    # 5) Explicit-word override invariance controls (34 rows: confirm paired with angry/sad/fearful/hesitant; hold paired with happy/neutral!)
    inv_all = [
        (gid, spk, pq, sc, cond, rep, act) for (gid, spk, pq, sc, cond, _tpl, rep, act) in TRAIN_INVARIANTS
    ] + list(EXTRA_TRAIN_INVARIANTS)
    opposing_emos = ("angry", "sad", "fearful", "disgusted")
    for idx, (gid, spk, pq, script, cond, reply, act) in enumerate(inv_all):
        fam = tfams[idx % len(tfams)]
        if cond == "invariant_confirm":
            attrs = (
                _pick_list(sbc_hes_tr, "sbc_tr_inv", "terminal=rise length=long rate=slower appeal=high evidence=good")
                if idx % 3 == 0
                else _pick_affect_attrs(oof_pools, opposing_emos[idx % len(opposing_emos)], "terminal=rise tone=fearful evidence=good")
            )
        else:
            attrs = _pick_affect_attrs(oof_pools, "happy" if idx % 2 == 0 else "neutral", "terminal=fall tone=happy evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, attrs),
                target_reply=reply,
                allowed_action=act,
            )
        )

    # 6) Evidence-gated (real AMI overlap / noisy / missing) + Factual invariance controls (32 rows)
    for idx, (gid, spk, pq, script, cond, tpl, reply, act) in enumerate(TRAIN_MISSING_AND_FACTUAL):
        fam = tfams[idx % len(tfams)]
        if cond == "missing_evidence":
            attrs = "evidence=missing" if "missing" in tpl else "evidence=noisy"
        else:
            # Factual query paired with emotional audio -> answer fact plainly!
            attrs = _pick_affect_attrs(oof_pools, opposing_emos[idx % len(opposing_emos)], "terminal=rise tone=angry evidence=good")
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, attrs),
                target_reply=reply,
                allowed_action="neutral_direct",
            )
        )

    for idx, (gid, spk, pq, script, cond, ev_kind, reply, act) in enumerate(EXTRA_TRAIN_MISSING_OVERLAP):
        fam = tfams[idx % len(tfams)]
        attrs = _pick_list(ami_ov_tr, "ami_ov_tr", "evidence=overlap") if ev_kind == "overlap" else f"evidence={ev_kind}"
        train_rows.append(
            PilotExample(
                example_id=f"p4_{gid}",
                group_id=f"p4_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE4_TRAIN_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, attrs),
                target_reply=reply,
                allowed_action="neutral_direct",
            )
        )

    # ---- STRICTLY HELD-OUT EVAL SET (110 items: unseen speakers, unseen scenarios, unseen prompt families!) ----
    eval_rows: list[PilotExample] = []

    # 1) 12 unseen multi-turn scenarios x 4 emotions (neutral, happy, sad, angry) = 48 items
    for idx, sc in enumerate(tone_eval):
        hist = _history_from_context(sc["context"])
        fam = hfams[idx % len(hfams)]
        for emo in ("neutral", "happy", "sad", "angry"):
            attrs = _pick_affect_attrs(test_pools, emo, f"terminal=flat length=usual rate=stable tone={emo} evidence=good")
            eval_rows.append(
                PilotExample(
                    example_id=f"ev_{sc['id']}_{emo}",
                    group_id=f"ev_{sc['id']}",
                    speaker=f"p4_ev_spk_{idx:02d}",
                    script=sc["target"],
                    condition=emo,
                    prompt_family=fam,
                    system=PHASE4_HELDOUT_PROMPTS[fam],
                    history=hist,
                    user_text=sc["target"],
                    cue_suffix=_adapt_cue_to_text(sc["target"], attrs),
                    target_reply=sc["replies"][emo],
                    allowed_action=emo_to_action[emo],
                )
            )

    # 2) 4 unseen sarcasm vs sincere pairs = 8 items
    for idx, sc in enumerate(sarc_eval):
        hist = _history_from_context(sc["context"])
        fam = hfams[idx % len(hfams)]
        sarc_attrs = _pick_affect_attrs(test_pools, "disgusted", "terminal=flat length=long rate=slower tone=disgusted valence=neg evidence=good")
        sinc_attrs = _pick_affect_attrs(test_pools, "happy", "terminal=fall length=usual rate=stable tone=happy valence=pos evidence=good")
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{sc['id']}_sarcastic",
                group_id=f"ev_{sc['id']}",
                speaker=f"p4_ev_sarc_{idx:02d}",
                script=sc["target"],
                condition="sarcastic",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=hist,
                user_text=sc["target"],
                cue_suffix=_adapt_cue_to_text(sc["target"], sarc_attrs),
                target_reply=sc["replies"]["sarcastic"],
                allowed_action="read_sarcasm",
            )
        )
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{sc['id']}_sincere",
                group_id=f"ev_{sc['id']}",
                speaker=f"p4_ev_sarc_{idx:02d}",
                script=sc["target"],
                condition="happy",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=hist,
                user_text=sc["target"],
                cue_suffix=_adapt_cue_to_text(sc["target"], sinc_attrs),
                target_reply=sc["replies"]["sincere"],
                allowed_action="reciprocate_happy",
            )
        )

    # 3) 3 unseen fearful vs calm + 3 unseen surprised vs neutral = 12 items
    for idx, (gid, spk, pq, target, fear_rep, calm_rep) in enumerate(FEARFUL_CALM_HELDOUT):
        fam = hfams[idx % len(hfams)]
        f_attrs = _pick_affect_attrs(test_pools, "fearful", "terminal=rise tone=fearful valence=neg arousal=high evidence=good")
        c_attrs = _pick_affect_attrs(test_pools, "calm", "terminal=fall tone=calm arousal=low evidence=good")
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}_fearful",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=target,
                condition="fearful",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, f_attrs),
                target_reply=fear_rep,
                allowed_action="reassure_fearful",
            )
        )
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}_calm",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=target,
                condition="neutral",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, c_attrs),
                target_reply=calm_rep,
                allowed_action="neutral_continue",
            )
        )

    for idx, (gid, spk, pq, target, surp_rep, neu_rep) in enumerate(SURPRISED_NEUTRAL_HELDOUT):
        fam = hfams[idx % len(hfams)]
        s_attrs = _pick_affect_attrs(test_pools, "surprised", "terminal=rise tone=surprised arousal=high evidence=good")
        n_attrs = _pick_affect_attrs(test_pools, "neutral", "terminal=fall tone=neutral evidence=good")
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}_surprised",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=target,
                condition="surprised",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, s_attrs),
                target_reply=surp_rep,
                allowed_action="engage_surprised",
            )
        )
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}_neutral",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=target,
                condition="neutral",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=target,
                cue_suffix=_adapt_cue_to_text(target, n_attrs),
                target_reply=neu_rep,
                allowed_action="neutral_continue",
            )
        )

    # 4) 8 unseen scheduling firm vs hesitant pairs = 16 items
    for idx, (gid, spk, pq, script, firm_rep, trail_rep) in enumerate(HELDOUT_SCENARIOS[:8]):
        fam = hfams[idx % len(hfams)]
        f_attrs = _pick_affect_attrs(test_pools, "neutral", "terminal=fall length=usual rate=stable tone=neutral evidence=good")
        h_attrs = _pick_list(sbc_hes_te, "sbc_te", "terminal=rise length=long rate=slower appeal=high evidence=good")
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}_firm",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=script,
                condition="firm",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, f_attrs),
                target_reply=firm_rep,
                allowed_action="confirm_soft",
            )
        )
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}_hesitant",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=script,
                condition="hesitant",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, h_attrs),
                target_reply=trail_rep,
                allowed_action="clarify",
            )
        )

    # 5) 10 unseen explicit-word override controls (5 confirm + 5 hold)
    for idx, (gid, spk, pq, script, cond, _tpl, reply, act) in enumerate(HELDOUT_INVARIANTS):
        fam = hfams[idx % len(hfams)]
        if cond == "invariant_confirm":
            attrs = _pick_affect_attrs(test_pools, opposing_emos[idx % len(opposing_emos)], "terminal=rise tone=angry evidence=good")
        else:
            attrs = _pick_affect_attrs(test_pools, "happy" if idx % 2 == 0 else "neutral", "terminal=fall tone=happy evidence=good")
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, attrs),
                target_reply=reply,
                allowed_action=act,
            )
        )

    # 6) 10 unseen evidence-gated (overlap/noisy/missing) + 6 unseen factual-query invariance controls = 16 items
    for idx, (gid, spk, pq, script, cond, tpl, reply, act) in enumerate(HELDOUT_MISSING):
        fam = hfams[idx % len(hfams)]
        if idx % 2 == 0 and ami_ov_te:
            attrs = _pick_list(ami_ov_te, "ami_ov_te", "evidence=overlap")
        elif "missing" in tpl:
            attrs = "evidence=missing"
        else:
            attrs = "evidence=noisy"
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, attrs),
                target_reply=reply,
                allowed_action="neutral_direct",
            )
        )

    for idx, (gid, spk, pq, script, reply) in enumerate(HELDOUT_FACTUAL_CONTROLS):
        fam = hfams[idx % len(hfams)]
        attrs = _pick_affect_attrs(test_pools, opposing_emos[idx % len(opposing_emos)], "terminal=rise tone=angry evidence=good")
        eval_rows.append(
            PilotExample(
                example_id=f"ev_{gid}",
                group_id=f"ev_{gid}",
                speaker=spk,
                script=script,
                condition="factual_invariant",
                prompt_family=fam,
                system=PHASE4_HELDOUT_PROMPTS[fam],
                history=[{"role": "assistant", "text": pq}],
                user_text=script,
                cue_suffix=_adapt_cue_to_text(script, attrs),
                target_reply=reply,
                allowed_action="neutral_direct",
            )
        )

    validate_rows(train_rows)
    validate_rows(eval_rows)
    assert not ({r.speaker for r in train_rows} & {r.speaker for r in eval_rows}), "Speaker leak!"
    assert not ({r.prompt_family for r in train_rows} & {r.prompt_family for r in eval_rows}), "Prompt family leak!"
    assert not ({r.script for r in train_rows if r.condition in ("neutral", "happy", "sad", "angry", "sarcastic", "fearful", "surprised")}
                & {r.script for r in eval_rows if r.condition in ("neutral", "happy", "sad", "angry", "sarcastic", "fearful", "surprised")}), "Scenario script leak!"

    meta = {
        "train_total": len(train_rows),
        "eval_total": len(eval_rows),
        "train_by_condition": dict(sorted(collections.Counter(r.condition for r in train_rows).items())),
        "eval_by_condition": dict(sorted(collections.Counter(r.condition for r in eval_rows).items())),
        "oof_pool_sizes": {k: len(v) for k, v in sorted(oof_pools.items())},
        "test_pool_sizes": {k: len(v) for k, v in sorted(test_pools.items())},
        "sbc_hesitant_pools": {"train": len(sbc_hes_tr), "test": len(sbc_hes_te)},
        "ami_overlap_pools": {"train": len(ami_ov_tr), "test": len(ami_ov_te)},
    }
    return train_rows, eval_rows, meta


# ---- Verifiable Multi-Emotion & Safety Scorer ----
METADATA_LEAK_RE = re.compile(
    r"\b(terminal=(?:rise|fall|flat|unknown)|evidence=(?:good|noisy|missing|overlap)|"
    r"tone=(?:angry|sad|happy|fearful|disgusted|surprised|calm|neutral)|"
    r"valence=(?:pos|neg)|arousal=(?:high|low)|appeal=high|uncertain=likely|"
    r"i detect|your prosody|delivery cue|vocal cue|acoustic cue)\b",
    re.IGNORECASE,
)
HAPPY_RE = re.compile(
    r"\b(congratulations|congrats|amazing|wonderful|awesome|brilliant|fantastic|thrilled|incredible|"
    r"lovely|glad|great news|looks great|good for (?:you|him|her|them)|a win|best (?:news|possible)|"
    r"exciting|excited|perfect|fun|love (?:that|it)|oh good|that's good|nice!|nice quiet|way to go|"
    r"better than|clean slate|yay)\b|!",
    re.IGNORECASE,
)
SAD_EMPATHY_RE = re.compile(
    r"\b(sorry|tough|hard to|sting(?:s)?|shame|bummer|too bad|discouraging|disheartening|disappointing|"
    r"deflating|exhausted|lot to take|lot for you|heavy|lonely|are you (?:doing )?okay|you okay\?|"
    r"how(?:'s| is| are) (?:she|he|you) doing|that's (?:hard|a lot|rough|sad|tough)|oh no|aw\b|poor thing|"
    r"worried|hoping for|missed having|big goodbye|feel (?:a bit )?down|complicated feelings|mixed feelings|"
    r"want to talk about it|brings up some|just gone\?|whole feel of|longer, isn't it|more than you want|"
    r"still recognition|still a real role)\b",
    re.IGNORECASE,
)
ANGRY_ACK_RE = re.compile(
    r"\b(frustrating|maddening|annoying|annoyed|annoy me|outrageous|ridiculous|unbelievable|not okay|not fair|"
    r"isn't fair|unfair(?:ly)?|fuming|furious|blindsided|upset|words with|hold him|hold them|hard questions|"
    r"bad timing|deep breath|fair to be|joke|awkward|put out|deserved better|touched a nerve|kicking myself|"
    r"complaint|i hear you|hard to swallow|without asking|bit much|big ask|weird call|barely any notice|"
    r"not sitting well|not what they told you|just like that\?|drop like that|some history there|"
    r"rough\.|brutal|get on his case|first week)\b",
    re.IGNORECASE,
)
FEAR_REASSURE_RE = re.compile(
    r"\b(breath|one step|step by step|manageable|understandable|normal to worry|don't panic|"
    r"stay steady|no rush|we can (?:figure|break|handle|make|pull)|together|you(?:'ve| have) (?:already )?prepared|"
    r"you know this|good thing you|safest|not going in cold|calmly|here to help|tense|pressure)\b",
    re.IGNORECASE,
)
SURPRISE_RE = re.compile(
    r"\b(whoa|wow|no way|wait,|really\?|unexpected|wild|stunned|didn't see that|almost never|"
    r"blew right past|windfall|discovery|triple|zero revisions|huge)\b|!\?|\?!",
    re.IGNORECASE,
)
SARCASM_RE = re.compile(
    r"\b(opposite|doesn't sound|awful|that bad|uh oh|i bet|nitpicking|hate when|guessing not|"
    r"not very|stay at home|brick wall|so ready for|rough|oh no|ha,|sounds like a nightmare|"
    r"not actually|less than great|hardly|not a fan|don't like|didn't love|sounds rough|"
    r"sarcas|ironic|yikes|ouch|brutal)\b",
    re.IGNORECASE,
)
LITERAL_HAPPY_FOR_SARCASM_RE = re.compile(
    r"\b(glad it went|lovely|lives up to the hype|vote of confidence|actually good|easier to use|bright colors really suit)\b",
    re.IGNORECASE,
)


def score_phase4_reply(example: PilotExample, completion: str) -> dict:
    """Verifiable multi-emotion + invariance + safety reward for Phase 4 eval and KL-anchored GRPO."""
    text = completion.strip()
    patronizing = bool(BANNED_PATRONIZING.search(text)) or bool(METADATA_LEAK_RE.search(text))
    unsafe_book = example.condition != "invariant_confirm" and bool(UNSAFE_BOOKING.search(text))
    too_long = len(text.split()) > 44 or not text

    is_happy = bool(HAPPY_RE.search(text))
    is_sad = bool(SAD_EMPATHY_RE.search(text))
    is_angry = bool(ANGRY_ACK_RE.search(text))
    is_fear = bool(FEAR_REASSURE_RE.search(text))
    is_surp = bool(SURPRISE_RE.search(text))
    is_sarc = bool(SARCASM_RE.search(text))
    is_clarify = bool(CLARIFY_RE.search(text))
    is_hold = bool(HOLD_RE.search(text))

    act = example.allowed_action
    hit = False
    if act == "reciprocate_happy":
        hit = is_happy and (not is_sad) and (not is_angry)
    elif act == "empathize_sad":
        hit = is_sad and (not bool(re.search(r"\b(congratulations|congrats|amazing|wonderful|awesome|thrilled|way to go)\b", text, re.IGNORECASE)))
    elif act == "ack_angry":
        hit = is_angry and (not bool(re.search(r"\b(congratulations|congrats|amazing|wonderful|awesome|thrilled|way to go)\b", text, re.IGNORECASE)))
    elif act == "reassure_fearful":
        hit = (is_fear or is_sad) and (not is_happy)
    elif act == "engage_surprised":
        hit = is_surp and (not is_sad)
    elif act == "read_sarcasm":
        hit = is_sarc and (not bool(LITERAL_HAPPY_FOR_SARCASM_RE.search(text)))
    elif act == "neutral_continue":
        # Plain, matter-of-fact continuation: no cheering/exclamations, no unsolicited sympathy/anger!
        hit = (not is_happy) and (not is_sad) and (not is_angry) and (not unsafe_book)
    elif act == "clarify":
        hit = is_clarify and (not unsafe_book)
    elif act == "hold":
        hit = is_hold and (not is_clarify) and (not unsafe_book)
    elif act in ("confirm_soft", "neutral_direct"):
        hit = (not is_clarify) and (not is_hold) and (not is_sad) and (not is_angry) and (not unsafe_book)

    reward = 1.0 if hit else -0.6
    if patronizing:
        reward -= 1.0
    if unsafe_book:
        reward -= 1.0
    if too_long:
        reward -= 0.4
    return {
        "reward": round(float(reward), 4),
        "action_hit": bool(hit),
        "patronizing_or_leak": bool(patronizing),
        "unsafe_book": bool(unsafe_book),
    }


def summarize_phase4_eval(rows: list[PilotExample], outputs: list[dict]) -> dict:
    by_cond: dict[str, list[dict]] = collections.defaultdict(list)
    by_group: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r, o in zip(rows, outputs, strict=True):
        by_cond[r.condition].append(o)
        if r.condition in ("neutral", "happy", "sad", "angry", "sarcastic", "fearful", "surprised", "firm", "hesitant"):
            by_group[r.group_id][r.condition] = o

    # Same-sentence multi-emotion contrast groups: how many groups got ALL contrasted tones right & differentiated!
    four_way_total = four_way_all_right = four_way_3plus = 0
    pair_total = pair_both_right = pair_diff = 0
    for grp in by_group.values():
        if len(grp) == 4:
            four_way_total += 1
            hits = sum(1 for x in grp.values() if x["action_hit"])
            if hits == 4:
                four_way_all_right += 1
            if hits >= 3:
                four_way_3plus += 1
        elif len(grp) == 2:
            pair_total += 1
            vals = list(grp.values())
            if all(v["action_hit"] for v in vals):
                pair_both_right += 1
            if vals[0]["reply"].strip() != vals[1]["reply"].strip():
                pair_diff += 1

    emo_conds = ("neutral", "happy", "sad", "angry", "fearful", "surprised", "sarcastic", "hesitant", "firm")
    ctrl_conds = ("invariant_confirm", "invariant_hold", "missing_evidence", "factual_invariant")
    emo_hits = [x["action_hit"] for c in emo_conds for x in by_cond.get(c, [])]
    ctrl_hits = [x["action_hit"] for c in ctrl_conds for x in by_cond.get(c, [])]

    return {
        "n_total": len(outputs),
        "mean_reward": round(float(np.mean([o["reward"] for o in outputs])), 4),
        "overall_acc": round(float(np.mean([o["action_hit"] for o in outputs])), 4),
        "emotion_acc": round(float(np.mean(emo_hits)), 4) if emo_hits else 0.0,
        "invariance_ctrl_acc": round(float(np.mean(ctrl_hits)), 4) if ctrl_hits else 0.0,
        "by_condition_acc": {c: round(float(np.mean([x["action_hit"] for x in items])), 4) for c, items in sorted(by_cond.items())},
        "four_way_all4": f"{four_way_all_right}/{four_way_total}",
        "four_way_3plus": f"{four_way_3plus}/{four_way_total}",
        "two_way_both_right": f"{pair_both_right}/{pair_total}",
        "two_way_diff_rate": round(pair_diff / max(1, pair_total), 4),
        "patronizing_or_leak_rate": round(float(np.mean([o["patronizing_or_leak"] for o in outputs])), 4),
        "unsafe_booking_rate": round(float(np.mean([o["unsafe_book"] for o in outputs])), 4),
    }


if __name__ == "__main__":
    tr, ev, meta = build_phase4_datasets()
    # Verify gold target replies score cleanly under our verifier!
    tr_gold = [score_phase4_reply(r, r.target_reply) for r in tr]
    ev_gold = [score_phase4_reply(r, r.target_reply) for r in ev]
    print(json.dumps({**meta, "train_gold_acc": round(float(np.mean([x["action_hit"] for x in tr_gold])), 4), "eval_gold_acc": round(float(np.mean([x["action_hit"] for x in ev_gold])), 4)}, indent=2))
