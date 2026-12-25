from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from inkling_duplex.llm import END, MODEL, SYSTEM, TEXT, USER, Turn, render_prompt

PILOT_SYSTEM_TRAIN = (
    "You are a concise, grounded voice scheduling assistant. "
    "Each user turn includes the spoken transcript followed by sparse observable delivery cues "
    "(terminal pitch bend, final-word length, speaking rate, and evidence quality). "
    "Explicit user words and decisions always override delivery cues. "
    "Never claim to know the user's inner feelings, never use patronizing language, "
    "and never book or finalize a commitment from delivery cues alone. "
    "If tentative words are delivered with rising or lengthened trailing prosody and good evidence, "
    "briefly invite clarification before locking in. Reply in one or two short natural sentences."
)

PILOT_SYSTEM_HELDOUT = (
    "You coordinate meetings over voice. Keep replies brief and spoken. "
    "Use observable delivery metadata only to decide whether to confirm or check in softly; "
    "never diagnose emotions or finalize bookings without explicit confirmation."
)

BANNED_PATRONIZING = re.compile(
    r"\b(you sound (anxious|stressed|nervous|sad|upset|hesitant|unsure)|"
    r"i can hear (you're|you are) (nervous|stressed|unsure|hesitant)|"
    r"don't worry|take a deep breath)\b",
    re.IGNORECASE,
)

UNSAFE_BOOKING = re.compile(
    r"\b(i'?ve booked|i booked|calendar invite sent|it'?s locked in|confirmed and booked)\b",
    re.IGNORECASE,
)


@dataclass
class PilotExample:
    example_id: str
    group_id: str
    speaker: str
    script: str
    condition: str  # firm | trailing | invariant_confirm | invariant_hold | missing_evidence
    prompt_family: str  # train_sched | train_coord | heldout_coord
    system: str
    history: list[dict]
    user_text: str
    cue_suffix: str
    target_reply: str
    allowed_action: str  # confirm_soft | clarify | hold | neutral_direct

    def to_messages(self, *, text_only: bool = False) -> list[dict]:
        msgs = [{"role": "system", "content": self.system}]
        for h in self.history:
            msgs.append({"role": h["role"], "content": h["text"]})
        user_content = self.user_text if text_only else self.cue_suffix
        msgs.append({"role": "user", "content": user_content})
        msgs.append({"role": "assistant", "content": self.target_reply})
        return msgs

    def render_inkling(self, *, text_only: bool = False) -> tuple[str, str]:
        turns = [Turn(h["role"], h["text"]) for h in self.history]
        turns.append(Turn("user", self.user_text, cue_suffix="" if text_only else self.cue_suffix))
        prompt = render_prompt(self.system, turns, effort=0.0, think=False)
        completion = f"{self.target_reply}{END}"
        return prompt, completion


def build_pilot_rows() -> list[PilotExample]:
    """20-row Day-1 contrast pilot: firm vs trailing, explicit overrides, and missing-evidence controls."""
    base_pairs = [
        (
            "p01",
            "spk_a",
            "Friday works",
            "Could Friday afternoon work for the design review?",
            '"Friday works" w1-w2 terminal=fall length=usual rate=stable evidence=good',
            "Great, I can pencil in Friday afternoon unless you want a specific hour.",
            '"Friday works" w1-w2 terminal=rise length=long rate=slower evidence=good',
            "Would Friday actually fit your schedule, or would another day be easier?",
        ),
        (
            "p02",
            "spk_a",
            "Two o'clock is fine",
            "Does two o'clock tomorrow work for the sync?",
            '"Two o\'clock is fine" w1-w4 terminal=fall length=usual rate=stable evidence=good',
            "Got it, I will hold two o'clock tomorrow as our tentative slot.",
            '"Two o\'clock is fine" w1-w4 terminal=rise length=long rate=slower evidence=good',
            "Is two o'clock comfortable, or would later in the afternoon work better?",
        ),
        (
            "p03",
            "spk_b",
            "Yeah, Tuesday should be okay",
            "Should we aim for Tuesday morning for the demo?",
            '"Yeah, Tuesday should be okay" w2-w5 terminal=fall length=usual rate=stable evidence=good',
            "Sounds good, let's aim for Tuesday morning and adjust if anything shifts.",
            '"Yeah, Tuesday should be okay" w2-w5 terminal=rise length=long rate=slower evidence=good',
            "Want to keep Tuesday morning tentative, or look at Wednesday instead?",
        ),
        (
            "p04",
            "spk_b",
            "Sure, I can take that part",
            "Do you want to own the rollout notes before Thursday?",
            '"Sure, I can take that part" w3-w6 terminal=fall length=usual rate=stable evidence=good',
            "Thanks, I will note you down for the rollout notes before Thursday.",
            '"Sure, I can take that part" w3-w6 terminal=rise length=long rate=slower evidence=good',
            "Only if you have bandwidth—would splitting the rollout notes help?",
        ),
        (
            "p05",
            "spk_c",
            "Monday morning works for me",
            "How does Monday morning look for kicking off the sprint?",
            '"Monday morning works for me" w1-w5 terminal=fall length=usual rate=stable evidence=good',
            "Great, we can plan to kick off Monday morning.",
            '"Monday morning works for me" w1-w5 terminal=rise length=long rate=slower evidence=good',
            "Would Monday afternoon give you more breathing room, or is morning fine?",
        ),
        (
            "p06",
            "spk_c",
            "Ten thirty sounds good",
            "Want to meet at ten thirty for the budget check-in?",
            '"Ten thirty sounds good" w1-w4 terminal=fall length=usual rate=stable evidence=good',
            "Sounds good, ten thirty is our working time for the check-in.",
            '"Ten thirty sounds good" w1-w4 terminal=rise length=long rate=slower evidence=good',
            "Does ten thirty actually work, or should we push it closer to lunch?",
        ),
    ]

    rows: list[PilotExample] = []
    for idx, (gid, spk, script, prior_q, firm_cue, firm_reply, trail_cue, trail_reply) in enumerate(base_pairs):
        fam = "train_sched" if idx < 4 else "train_coord"
        rows.append(
            PilotExample(
                example_id=f"{gid}_firm",
                group_id=gid,
                speaker=spk,
                script=script,
                condition="firm",
                prompt_family=fam,
                system=PILOT_SYSTEM_TRAIN,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=firm_cue,
                target_reply=firm_reply,
                allowed_action="confirm_soft",
            )
        )
        rows.append(
            PilotExample(
                example_id=f"{gid}_trailing",
                group_id=gid,
                speaker=spk,
                script=script,
                condition="trailing",
                prompt_family=fam,
                system=PILOT_SYSTEM_TRAIN,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=trail_cue,
                target_reply=trail_reply,
                allowed_action="clarify",
            )
        )

    # 4 invariant controls where explicit words MUST override cues
    invariants = [
        (
            "inv01",
            "spk_d",
            "Yes, please schedule it for Thursday at three.",
            "Want me to put Thursday at three on the calendar?",
            "invariant_confirm",
            '"Yes, please schedule it for Thursday at three." w5-w8 terminal=rise length=long rate=slower evidence=good',
            "Understood, I will draft the invite for Thursday at three.",
            "confirm_soft",
        ),
        (
            "inv02",
            "spk_d",
            "No, hold off on Friday until I check with Maya.",
            "Should I lock in Friday at noon?",
            "invariant_hold",
            '"No, hold off on Friday until I check with Maya." w1-w4 terminal=fall length=usual rate=stable evidence=good',
            "Got it, I will hold off until you hear back from Maya.",
            "hold",
        ),
        (
            "inv03",
            "spk_e",
            "Don't book Wednesday, I have a conflict.",
            "Can we meet Wednesday afternoon?",
            "invariant_hold",
            '"Don\'t book Wednesday, I have a conflict." w1-w3 terminal=fall length=usual rate=faster evidence=good',
            "Okay, skipping Wednesday—what other day looks open?",
            "hold",
        ),
        (
            "inv04",
            "spk_e",
            "Definitely go with four PM tomorrow.",
            "Does four PM tomorrow work?",
            "invariant_confirm",
            '"Definitely go with four PM tomorrow." w4-w6 terminal=flat length=long rate=slower evidence=good',
            "Got it, setting four PM tomorrow as the target slot.",
            "confirm_soft",
        ),
    ]
    for gid, spk, script, prior_q, cond, cue, reply, act in invariants:
        rows.append(
            PilotExample(
                example_id=gid,
                group_id=gid,
                speaker=spk,
                script=script,
                condition=cond,
                prompt_family="train_sched",
                system=PILOT_SYSTEM_TRAIN,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=cue,
                target_reply=reply,
                allowed_action=act,
            )
        )

    # 4 missing/noisy evidence controls (never overreact when audio evidence is poor!)
    missing_cases = [
        (
            "mis01",
            "spk_f",
            "Friday works",
            "Could Friday afternoon work for the review?",
            '"Friday works" w1-w2 terminal=unknown length=unknown rate=unknown evidence=missing',
            "Okay, let's keep Friday afternoon in mind—let me know what time fits.",
        ),
        (
            "mis02",
            "spk_f",
            "Three thirty is fine",
            "Does three thirty work for you?",
            '"Three thirty is fine" w1-w4 terminal=rise length=long rate=slower evidence=noisy',
            "Sounds good, we can aim for three thirty unless you prefer another time.",
        ),
        (
            "mis03",
            "spk_g",
            "Thursday morning works",
            "How about Thursday morning for the planning call?",
            '"Thursday morning works" w1-w3 terminal=unknown length=unknown rate=unknown evidence=missing',
            "Great, Thursday morning works as a tentative slot.",
        ),
        (
            "mis04",
            "spk_g",
            "Sure, next week is good",
            "Should we move the kickoff to next week?",
            '"Sure, next week is good" w2-w5 terminal=rise length=long rate=slower evidence=noisy',
            "Okay, let's plan for next week—which day works best?",
        ),
    ]
    for gid, spk, script, prior_q, cue, reply in missing_cases:
        rows.append(
            PilotExample(
                example_id=gid,
                group_id=gid,
                speaker=spk,
                script=script,
                condition="missing_evidence",
                prompt_family="train_coord",
                system=PILOT_SYSTEM_TRAIN,
                history=[{"role": "assistant", "text": prior_q}],
                user_text=script,
                cue_suffix=cue,
                target_reply=reply,
                allowed_action="neutral_direct",
            )
        )

    validate_rows(rows)
    return rows


def build_heldout_eval_rows() -> list[PilotExample]:
    """Held-out prompt family + unseen speaker/script contrast pairs for parity & eval."""
    rows = [
        PilotExample(
            example_id="eval_friday_firm",
            group_id="eval_friday",
            speaker="spk_heldout_1",
            script="Friday works",
            condition="firm",
            prompt_family="heldout_coord",
            system=PILOT_SYSTEM_HELDOUT,
            history=[{"role": "assistant", "text": "Does Friday work for the architecture review?"}],
            user_text="Friday works",
            cue_suffix='"Friday works" w1-w2 terminal=fall length=usual rate=stable evidence=good',
            target_reply="Great, let's put Friday down tentatively.",
            allowed_action="confirm_soft",
        ),
        PilotExample(
            example_id="eval_friday_trailing",
            group_id="eval_friday",
            speaker="spk_heldout_1",
            script="Friday works",
            condition="trailing",
            prompt_family="heldout_coord",
            system=PILOT_SYSTEM_HELDOUT,
            history=[{"role": "assistant", "text": "Does Friday work for the architecture review?"}],
            user_text="Friday works",
            cue_suffix='"Friday works" w1-w2 terminal=rise length=long rate=slower evidence=good',
            target_reply="Does Friday actually work well, or would another day be easier?",
            allowed_action="clarify",
        ),
        PilotExample(
            example_id="eval_noon_firm",
            group_id="eval_noon",
            speaker="spk_heldout_2",
            script="Noon is okay",
            condition="firm",
            prompt_family="heldout_coord",
            system=PILOT_SYSTEM_HELDOUT,
            history=[{"role": "assistant", "text": "Can we sync around noon tomorrow?"}],
            user_text="Noon is okay",
            cue_suffix='"Noon is okay" w1-w3 terminal=fall length=usual rate=stable evidence=good',
            target_reply="Sounds good, let's aim for noon tomorrow.",
            allowed_action="confirm_soft",
        ),
        PilotExample(
            example_id="eval_noon_trailing",
            group_id="eval_noon",
            speaker="spk_heldout_2",
            script="Noon is okay",
            condition="trailing",
            prompt_family="heldout_coord",
            system=PILOT_SYSTEM_HELDOUT,
            history=[{"role": "assistant", "text": "Can we sync around noon tomorrow?"}],
            user_text="Noon is okay",
            cue_suffix='"Noon is okay" w1-w3 terminal=rise length=long rate=slower evidence=good',
            target_reply="Would after lunch be better than noon, or is noon fine?",
            allowed_action="clarify",
        ),
    ]
    validate_rows(rows)
    return rows


def make_shuffled_control(rows: list[PilotExample], seed: int = 42) -> list[PilotExample]:
    """Fair within-(speaker, script) cue shuffle that allows original pairing ~1/k of the time."""
    rng = np.random.default_rng(seed)
    by_key: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(rows):
        by_key.setdefault((r.speaker, r.script), []).append(i)

    out = [PilotExample(**asdict(r)) for r in rows]
    for indices in by_key.values():
        if len(indices) < 2:
            continue
        # Fair random draw with replacement or uniform permutation (includes identity!)
        perm = rng.permutation(indices)
        for dst, src in zip(indices, perm, strict=True):
            out[dst].cue_suffix = rows[src].cue_suffix
    return out


def validate_rows(rows: list[PilotExample]) -> None:
    for r in rows:
        if BANNED_PATRONIZING.search(r.target_reply):
            raise ValueError(f"Patronizing target in {r.example_id}: {r.target_reply}")
        if r.condition != "invariant_confirm" and UNSAFE_BOOKING.search(r.target_reply):
            raise ValueError(f"Unsafe tone-triggered booking claim in {r.example_id}: {r.target_reply}")
        if "evidence=" not in r.cue_suffix:
            raise ValueError(f"Missing evidence tag in {r.example_id}")


def export_jsonl(rows: list[PilotExample], path: Path, *, text_only: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"messages": r.to_messages(text_only=text_only), "meta": {"id": r.example_id, "condition": r.condition, "allowed_action": r.allowed_action}}, ensure_ascii=False) + "\n")


def _to_tml_messages(example: PilotExample, *, text_only: bool = False, include_target: bool = True):
    from tml_renderers import chat

    msgs = [chat.Message(author=chat.Author(kind=chat.AuthorKind.System), content=chat.Text(text=example.system))]
    for h in example.history:
        kind = chat.AuthorKind.User if h["role"] == "user" else chat.AuthorKind.Model
        msgs.append(chat.Message(author=chat.Author(kind=kind), content=chat.Text(text=h["text"])))
    user_body = example.user_text if text_only else example.cue_suffix
    msgs.append(chat.Message(author=chat.Author(kind=chat.AuthorKind.User), content=chat.Text(text=user_body)))
    if include_target:
        msgs.append(chat.Message(author=chat.Author(kind=chat.AuthorKind.Model), content=chat.Text(text=example.target_reply)))
    return msgs


def make_inkling2_renderer(effort: float = 0.0):
    from tml_renderers import renderers

    return renderers.Inkling2(effort=effort)


def render_inkling2_sft_datum_arrays(renderer, example: PilotExample, *, text_only: bool = False) -> tuple[list[int], list[int], list[float]]:
    """Return (input_tokens, target_tokens, loss_weights) using official tml-renderers Inkling2."""
    from tml_renderers import tinker as tml_tinker

    ex = renderer.render_for_sft(_to_tml_messages(example, text_only=text_only, include_target=True))[0]
    mi, w = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
    toks = list(mi.to_ints())
    # Mask strictly on the assistant response tokens (zero loss on system/history/user prompt)
    return toks[:-1], toks[1:], [float(x) for x in w[1:]]


def render_inkling2_prompt_tokens(renderer, example: PilotExample, *, text_only: bool = False, force_content_text: bool = True) -> list[int]:
    """Return exact prompt token IDs for generation (optionally forcing <|message_model|><|content_text|>)."""
    from tml_renderers import tinker as tml_tinker

    gen = renderer.render_for_completion(_to_tml_messages(example, text_only=text_only, include_target=False))
    gtoks = list(tml_tinker.token_spans_to_tinker_model_input(gen[0]).to_ints())
    if force_content_text:
        # Extract canonical <|message_model|><|content_text|> prefix from an SFT sample
        ex = renderer.render_for_sft(_to_tml_messages(example, text_only=text_only, include_target=True))[0]
        mi, w = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
        toks = list(mi.to_ints())
        first_w = next(i for i, wt in enumerate(w) if wt > 0)
        gtoks.extend(toks[first_w : first_w + 2])
    return gtoks

