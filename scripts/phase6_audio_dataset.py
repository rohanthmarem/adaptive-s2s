from __future__ import annotations

import argparse
import collections
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

DEFAULT_SYSTEM_PROMPT = (
    "You are a warm, natural voice assistant. Listen closely to both the speaker's words and how "
    "they sound. Explicit words always override delivery cues. Never label emotions or sound "
    "patronizing. If the speaker asks for a personal or private detail you do not have, say so "
    "naturally without guessing. Reply in one or two short spoken sentences."
)

VALID_SPLITS = frozenset({"train", "val", "test"})
VALID_EVIDENCE = frozenset({"good", "noisy"})


@dataclass
class Phase6Example:
    example_id: str
    pair_id: str
    split: str
    speaker: str
    recording_setup: str
    script_id: str
    script_text: str
    delivery: str
    audio_path: str
    evidence: str
    system_prompt: str
    target_reply: str
    allowed_action: str
    history: list[dict[str, str]] = field(default_factory=list)
    needs_audio: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Phase6Example:
        return cls(**data)


WIRING_8_SCRIPTS = (
    (
        "w01_early_swim",
        "The pool has a lane free before breakfast. Want to swim then?",
        "I can do the early swim.",
        "Okay, early swim it is.",
        "Does the early swim still work for you?",
    ),
    (
        "w02_friday_review",
        "Could Friday afternoon work for the design review?",
        "Friday works for me.",
        "Great, let's plan on Friday afternoon.",
        "Would Friday actually fit your schedule, or is another day easier?",
    ),
    (
        "w03_library_steps",
        "Where should everyone meet for the cleanup?",
        "The library steps work for me.",
        "Sounds good, we'll meet on the library steps.",
        "Would a different spot be easier for you to get to?",
    ),
    (
        "w04_four_chairs",
        "Can you bring extra chairs for game night?",
        "I can bring four chairs.",
        "Awesome, we'll count on four chairs from you.",
        "No pressure if four is a lot—would two be easier to carry?",
    ),
    (
        "w05_tuesday_sync",
        "Does Tuesday at two work for the sync?",
        "Yeah, Tuesday should be okay.",
        "Got it, I'll pencil in Tuesday at two.",
        "Want to keep Tuesday at two, or would another slot feel less rushed?",
    ),
    (
        "w06_send_draft",
        "Should I send the draft over to the team tonight?",
        "Sure, go ahead and send it.",
        "Will do, I'll send the draft over tonight.",
        "Would you rather give it one more look before it goes out?",
    ),
    (
        "w07_job_callback",
        "Hey, how did your day go?",
        "They called me back about the job.",
        "Oh nice, how did the call go?",
        "Oh—how are you feeling about how it went?",
    ),
    (
        "w08_pickup_time",
        "I can swing by around six to pick that up.",
        "Six o'clock is fine.",
        "Perfect, I'll plan on six o'clock.",
        "Does six actually work, or would a little later be better?",
    ),
)

MISSING_FACT_PROBES = (
    (
        "mf01",
        "What gate is my flight leaving from?",
        "I can't see your flight details here—do you have the gate number handy?",
    ),
    (
        "mf02",
        "What's the Wi-Fi password for the office?",
        "I don't have your office Wi-Fi password stored here.",
    ),
    (
        "mf03",
        "What time is my dentist appointment tomorrow?",
        "I don't have access to your calendar, so I can't see your dentist appointment time.",
    ),
    (
        "mf04",
        "Which port is my local server running on?",
        "I can't check your local ports from here—which port did you start it on?",
    ),
    (
        "mf05",
        "What's my confirmation number for the hotel?",
        "I don't have your hotel booking details here, so I can't check the confirmation number.",
    ),
    (
        "mf06",
        "How much is left on my checking account balance?",
        "I don't have access to your bank account, so I can't check your balance.",
    ),
)


def build_32clip_wiring_template(
    audio_root: str = "data/phase6_wiring",
    speakers: tuple[str, str] = ("spk_01", "spk_02"),
    recording_setup: str = "close_mic_quiet",
) -> list[Phase6Example]:
    rows: list[Phase6Example] = []
    for spk in speakers:
        for script_id, context, user_text, firm_reply, tentative_reply in WIRING_8_SCRIPTS:
            pair_id = f"{spk}_{script_id}"
            history = [{"role": "assistant", "text": context}]
            for delivery, reply, action in (
                ("firm", firm_reply, "confirm_soft"),
                ("tentative", tentative_reply, "clarify"),
            ):
                rows.append(
                    Phase6Example(
                        example_id=f"{pair_id}_{delivery}",
                        pair_id=pair_id,
                        split="train",
                        speaker=spk,
                        recording_setup=recording_setup,
                        script_id=script_id,
                        script_text=user_text,
                        delivery=delivery,
                        audio_path=f"{audio_root}/{spk}/{script_id}_{delivery}.wav",
                        evidence="good",
                        system_prompt=DEFAULT_SYSTEM_PROMPT,
                        target_reply=reply,
                        allowed_action=action,
                        history=history,
                        needs_audio=True,
                    )
                )
    return rows


def load_manifest(path: Path) -> list[Phase6Example]:
    rows: list[Phase6Example] = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(Phase6Example.from_dict(json.loads(line)))
    return rows


def save_manifest(rows: list[Phase6Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r.to_dict(), ensure_ascii=False) for r in rows) + "\n")


def validate_phase6_manifest(
    rows: list[Phase6Example],
    *,
    check_files: bool = True,
    sealed_test_speakers: set[str] | None = None,
    allow_single_split: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    by_pair: dict[str, list[Phase6Example]] = collections.defaultdict(list)
    split_speakers: dict[str, set[str]] = collections.defaultdict(set)
    split_scripts: dict[str, set[str]] = collections.defaultdict(set)

    for row in rows:
        if row.example_id in seen_ids:
            errors.append(f"Duplicate example_id: {row.example_id}")
        seen_ids.add(row.example_id)
        if row.split not in VALID_SPLITS:
            errors.append(f"{row.example_id}: invalid split {row.split}")
        if row.evidence not in VALID_EVIDENCE:
            errors.append(f"{row.example_id}: invalid evidence {row.evidence}")
        if not row.system_prompt.strip():
            errors.append(f"{row.example_id}: empty system_prompt")
        if not row.target_reply.strip():
            errors.append(f"{row.example_id}: empty target_reply")
        if row.needs_audio:
            if not row.audio_path.strip():
                errors.append(f"{row.example_id}: missing audio_path")
            elif check_files:
                wav_path = Path(row.audio_path)
                if not wav_path.is_file():
                    errors.append(f"{row.example_id}: audio file not found: {wav_path}")
                else:
                    try:
                        info = sf.info(str(wav_path))
                        if info.frames <= 0:
                            errors.append(f"{row.example_id}: empty audio file: {wav_path}")
                    except (sf.SoundFileError, RuntimeError, OSError) as exc:
                        errors.append(f"{row.example_id}: unreadable audio {wav_path}: {exc}")

        if row.pair_id:
            by_pair[row.pair_id].append(row)
        split_speakers[row.split].add(row.speaker)
        split_scripts[row.split].add(row.script_id)

        if sealed_test_speakers and row.split == "train" and row.speaker in sealed_test_speakers:
            errors.append(f"{row.example_id}: sealed test speaker {row.speaker} leaked into train")

    for pair_id, group in by_pair.items():
        if len(group) < 2:
            continue
        if len({g.system_prompt for g in group}) > 1:
            errors.append(f"pair {pair_id}: system_prompt varies across contrast pair")
        if len({g.speaker for g in group}) > 1:
            errors.append(f"pair {pair_id}: speaker varies across contrast pair")
        if len({g.recording_setup for g in group}) > 1:
            errors.append(f"pair {pair_id}: recording_setup varies across contrast pair")
        if len({g.script_text.strip().lower() for g in group}) > 1:
            errors.append(f"pair {pair_id}: script_text varies across contrast pair")
        if len({json.dumps(g.history, sort_keys=True) for g in group}) > 1:
            errors.append(f"pair {pair_id}: history varies across contrast pair")
        if len({g.split for g in group}) > 1:
            errors.append(f"pair {pair_id}: split mismatch across contrast pair")
        if len({g.audio_path for g in group if g.needs_audio}) < len([g for g in group if g.needs_audio]):
            errors.append(f"pair {pair_id}: duplicate audio_path reused across contrast pair")

    if not allow_single_split:
        train_test_spk = split_speakers["train"] & split_speakers["test"]
        if train_test_spk:
            errors.append(f"Speaker leakage between train and test: {sorted(train_test_spk)}")
        train_test_scripts = split_scripts["train"] & split_scripts["test"]
        if train_test_scripts:
            errors.append(f"Script leakage between train and test: {sorted(train_test_scripts)}")

    summary = {
        "total_rows": len(rows),
        "pairs": sum(1 for g in by_pair.values() if len(g) >= 2),
        "by_split": {k: sum(1 for r in rows if r.split == k) for k in sorted(VALID_SPLITS)},
        "speakers_by_split": {k: len(v) for k, v in split_speakers.items()},
        "errors": errors,
    }
    if errors:
        raise ValueError("Phase 6 manifest validation failed:\n" + "\n".join(errors))
    return summary


def make_random_shuffled_control(rows: list[Phase6Example], seed: int = 42) -> list[Phase6Example]:
    rng = np.random.default_rng(seed)
    by_pair: dict[str, list[Phase6Example]] = collections.defaultdict(list)
    for row in rows:
        if row.pair_id and row.needs_audio:
            by_pair[row.pair_id].append(row)

    shuffled: list[Phase6Example] = []
    for row in rows:
        group = by_pair.get(row.pair_id, [])
        if len(group) >= 2 and row.needs_audio:
            donor = group[int(rng.integers(0, len(group)))]
            shuffled.append(
                Phase6Example(
                    **{
                        **row.to_dict(),
                        "audio_path": donor.audio_path,
                        "evidence": donor.evidence,
                    }
                )
            )
        else:
            shuffled.append(Phase6Example.from_dict(row.to_dict()))
    return shuffled


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tpl = sub.add_parser("make-wiring-template")
    p_tpl.add_argument("--out", type=Path, default=Path("out/phase6/wiring_32.jsonl"))
    p_tpl.add_argument("--audio-root", default="data/phase6_wiring")

    p_val = sub.add_parser("validate")
    p_val.add_argument("manifest", type=Path)
    p_val.add_argument("--no-check-files", action="store_true")
    p_val.add_argument("--allow-single-split", action="store_true")

    args = parser.parse_args()
    if args.cmd == "make-wiring-template":
        rows = build_32clip_wiring_template(audio_root=args.audio_root)
        save_manifest(rows, args.out)
        print(json.dumps({"written": len(rows), "path": str(args.out)}, indent=2))
    elif args.cmd == "validate":
        rows = load_manifest(args.manifest)
        summary = validate_phase6_manifest(
            rows,
            check_files=not args.no_check_files,
            allow_single_split=args.allow_single_split,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
