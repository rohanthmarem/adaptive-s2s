from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase6_audio_dataset import (
    DEFAULT_SYSTEM_PROMPT,
    Phase6Example,
    save_manifest,
    validate_phase6_manifest,
)

QWEN3_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

SYNTH_VOICES_TRAIN = ("Ryan", "Aiden", "Serena")
SYNTH_VOICES_VAL = ("Vivian",)

DELIVERY_INSTRUCTIONS = {
    "firm": "Speak in a steady, confident, decisive tone with a clear falling ending.",
    "tentative": "Speak hesitantly with a slight pause, softer voice, and uncertain rising ending.",
    "urgent": "Speak quickly and urgently, pressed for time and wanting an immediate short answer.",
}

SYNTH_FIRM_TENTATIVE_SCRIPTS = (
    (
        "s01_thursday_call",
        "train",
        "Does Thursday morning work for the check-in?",
        "Thursday morning works for me.",
        "Great, let's lock in Thursday morning.",
        "Does Thursday morning actually fit, or would another time be easier?",
    ),
    (
        "s02_coffee_shop",
        "train",
        "Want to grab coffee at the place on Main Street?",
        "That coffee shop sounds fine.",
        "Awesome, I'll meet you at the Main Street coffee shop.",
        "Would a different spot be more convenient for you?",
    ),
    (
        "s03_split_slides",
        "train",
        "Can you take the second half of the slide deck?",
        "I can handle the second half.",
        "Perfect, I'll leave the second half of the slides with you.",
        "No pressure if your plate is full—would splitting a smaller piece work better?",
    ),
    (
        "s04_monday_launch",
        "train",
        "Should we aim to ship the update on Monday?",
        "Monday should be okay.",
        "Sounds good, let's target Monday for the launch.",
        "Would you feel better giving it an extra day or two before shipping?",
    ),
    (
        "s05_drive_airport",
        "train",
        "I can pick you up at the terminal around eight.",
        "Eight o'clock works.",
        "Got it, I'll swing by the terminal at eight.",
        "Does eight actually line up with your flight, or should we leave a little buffer?",
    ),
    (
        "s06_dinner_thai",
        "train",
        "How do you feel about ordering Thai food tonight?",
        "Thai food is fine with me.",
        "Great, let's go with Thai food tonight.",
        "Are you actually in the mood for Thai, or would something else hit the spot?",
    ),
    (
        "s07_share_notes",
        "train",
        "Want me to send these rough notes to the whole group?",
        "Yeah, you can send them.",
        "Will do, I'll share the notes with the group now.",
        "Would you like to trim anything out before I send them around?",
    ),
    (
        "s08_extra_shift",
        "train",
        "Could you cover the afternoon desk shift on Saturday?",
        "I can cover Saturday afternoon.",
        "Thanks a lot—I'll put you down for Saturday afternoon.",
        "Only if it genuinely fits your weekend—do you want to think about it first?",
    ),
    (
        "s09_morning_run",
        "val",
        "Want to meet at seven for a quick run before work?",
        "Seven o'clock is fine.",
        "Awesome, see you at seven for the run.",
        "Is seven a bit early—would a little later feel better?",
    ),
    (
        "s10_book_room",
        "val",
        "Should I reserve the small conference room for the demo?",
        "The small room should work.",
        "Got it, I'll book the small conference room.",
        "Think we'll have enough space in there, or should I grab a larger room?",
    ),
)

SYNTH_OVERRIDE_SCRIPTS = (
    (
        "ov01_decline",
        "train",
        "Want me to check if another time is open?",
        "No thanks, I'm good.",
        "No problem.",
    ),
    (
        "ov02_hold",
        "train",
        "Should I go ahead and book that flight now?",
        "Hold on, don't book it yet.",
        "Got it, I'll hold off until you say go.",
    ),
)


def build_synth_tts_plan(audio_root: str = "data/phase6_synth_tts") -> list[Phase6Example]:
    rows: list[Phase6Example] = []
    for script_id, split, context, user_text, firm_reply, tent_reply in SYNTH_FIRM_TENTATIVE_SCRIPTS:
        voices = SYNTH_VOICES_TRAIN if split == "train" else SYNTH_VOICES_VAL
        history = [{"role": "assistant", "text": context}]
        for voice in voices:
            speaker = f"qwen3tts_{voice.lower()}"
            pair_id = f"synth_{speaker}_{script_id}"
            for delivery, reply, action in (
                ("firm", firm_reply, "confirm_soft"),
                ("tentative", tent_reply, "clarify"),
            ):
                rows.append(
                    Phase6Example(
                        example_id=f"{pair_id}_{delivery}",
                        pair_id=pair_id,
                        split=split,
                        speaker=speaker,
                        recording_setup="synth_qwen3_tts_requested",
                        script_id=script_id,
                        script_text=user_text,
                        delivery=delivery,
                        audio_path=f"{audio_root}/{speaker}/{script_id}_{delivery}.wav",
                        evidence="good",
                        system_prompt=DEFAULT_SYSTEM_PROMPT,
                        target_reply=reply,
                        allowed_action=action,
                        history=history,
                        needs_audio=True,
                    )
                )

    for script_id, split, context, user_text, plain_reply in SYNTH_OVERRIDE_SCRIPTS:
        history = [{"role": "assistant", "text": context}]
        for voice in SYNTH_VOICES_TRAIN:
            speaker = f"qwen3tts_{voice.lower()}"
            rows.append(
                Phase6Example(
                    example_id=f"synth_{speaker}_{script_id}_tentative_override",
                    pair_id="",
                    split=split,
                    speaker=speaker,
                    recording_setup="synth_qwen3_tts_requested",
                    script_id=script_id,
                    script_text=user_text,
                    delivery="tentative",
                    audio_path=f"{audio_root}/{speaker}/{script_id}_tentative.wav",
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=plain_reply,
                    allowed_action="words_override",
                    history=history,
                    needs_audio=True,
                )
            )
    return rows


def render_with_qwen3_tts(
    rows: list[Phase6Example],
    *,
    model_id: str = QWEN3_TTS_MODEL_ID,
    device: str = "cuda",
) -> dict[str, Any]:
    import soxr
    import torch
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(model_id, device_map=device, dtype=dtype)
    rendered = 0
    for row in rows:
        out_wav = Path(row.audio_path)
        if out_wav.is_file():
            continue
        voice = row.speaker.removeprefix("qwen3tts_").capitalize()
        instruct = DELIVERY_INSTRUCTIONS.get(row.delivery, DELIVERY_INSTRUCTIONS["firm"])
        wavs, sr = model.generate_custom_voice(
            text=row.script_text,
            language="English",
            speaker=voice,
            instruct=instruct,
        )
        audio = np.asarray(wavs[0], dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if int(sr) != 16000:
            audio = soxr.resample(audio, int(sr), 16000).astype(np.float32)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), np.ascontiguousarray(audio, dtype=np.float32), 16000, subtype="PCM_16")
        rendered += 1
    return {"model_id": model_id, "rendered": rendered, "total": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-root", default="data/phase6_synth_tts")
    parser.add_argument("--manifest", type=Path, default=Path("out/phase6/synth_tts.jsonl"))
    parser.add_argument("--model-id", default=QWEN3_TTS_MODEL_ID)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    rows = build_synth_tts_plan(audio_root=args.audio_root)
    if args.plan_only:
        summary = validate_phase6_manifest(rows, check_files=False)
        save_manifest(rows, args.manifest)
        print(json.dumps({"manifest": str(args.manifest), **summary}, indent=2))
        return

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    render_info = render_with_qwen3_tts(rows, model_id=args.model_id, device=device)
    summary = validate_phase6_manifest(rows, check_files=True)
    save_manifest(rows, args.manifest)
    print(json.dumps({"manifest": str(args.manifest), "render": render_info, **summary}, indent=2))


if __name__ == "__main__":
    main()
