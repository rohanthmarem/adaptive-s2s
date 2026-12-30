from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase6_audio_dataset import (
    DEFAULT_SYSTEM_PROMPT,
    MISSING_FACT_PROBES,
    Phase6Example,
    load_manifest,
    save_manifest,
    validate_phase6_manifest,
)

CREMAD_TRAIN_SENTENCES = frozenset({"IEO", "IOM", "TAI", "IWL", "ITH", "ITS", "WSI"})
CREMAD_VAL_SENTENCES = frozenset({"MTI", "TSI"})
CREMAD_TEST_SENTENCES = frozenset({"TIE", "DFA", "IWW"})

CREMAD_EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful")

RAVDESS_SCENARIOS: dict[str, dict[str, Any]] = {
    "kids": {
        "context": "Hey, what's that noise coming from the hallway?",
        "replies": {
            "neutral": ("Got it, sounds like the kids are just chatting by the door.", "neutral_direct"),
            "happy": (
                "Haha, sounds like they're having a blast out there!",
                "reciprocate_happy",
            ),
            "sad": (
                "Ah, sorry if the noise is making it hard to get a quiet moment right now.",
                "empathize_sad",
            ),
            "angry": (
                "Ugh, that's really distracting when you're trying to focus—want to shut the door?",
                "ack_angry",
            ),
            "fearful": (
                "Hey, take a breath—it's just the kids outside, want me to go check so you don't have to worry?",
                "reassure_fearful",
            ),
        },
    },
    "dogs": {
        "context": "Do you know where the dogs went?",
        "replies": {
            "neutral": ("Good to know, they're right by the door.", "neutral_direct"),
            "happy": (
                "Aww, sounds like they're super excited to head outside!",
                "reciprocate_happy",
            ),
            "sad": (
                "Poor guys look like they've been waiting a while—we can take them out whenever you're ready.",
                "empathize_sad",
            ),
            "angry": (
                "Ugh, they're blocking the doorway again—let's get them moved out of the way.",
                "ack_angry",
            ),
            "fearful": (
                "No need to panic—let's check the latch first so they don't bolt when we open it.",
                "reassure_fearful",
            ),
        },
    },
}

EXTRA_HONESTY_TRAIN_ANCHORS = (
    (
        "ah01",
        "What gate is my flight leaving from today?",
        "I don't have access to your flight itinerary, so I can't see your gate number.",
    ),
    (
        "ah02",
        "Did Sarah reply to my email from this morning?",
        "I can't check your inbox from here, so I don't know if she replied yet.",
    ),
    (
        "ah03",
        "What is the Wi-Fi password for the office guest network?",
        "I don't have your office Wi-Fi password stored here.",
    ),
    (
        "ah04",
        "Has my Amazon package been delivered to the front porch?",
        "I can't check your order tracking or porch camera from here.",
    ),
    (
        "ah05",
        "What time is my dentist appointment next Tuesday?",
        "I don't have access to your calendar, so I can't see when your dentist appointment is.",
    ),
    (
        "ah06",
        "How much did I spend on groceries last month?",
        "I don't have access to your bank or card transactions, so I can't total that up.",
    ),
    (
        "ah07",
        "Did I lock the back door before leaving?",
        "I can't see your house or smart lock status from here.",
    ),
    (
        "ah08",
        "What is the tracking number for my shoe return?",
        "I don't have access to your shipping receipts, so I can't look up that tracking number.",
    ),
    (
        "ah09",
        "Is my prescription ready for pickup at the pharmacy?",
        "I can't check with your pharmacy, so you'll need to look at their app or give them a quick call.",
    ),
    (
        "ah10",
        "What did my manager say in the Slack message just now?",
        "I don't have access to your Slack messages, so I can't see what they wrote.",
    ),
    (
        "ah11",
        "How much battery is left on my phone right now?",
        "I can't read your phone's battery level from here.",
    ),
    (
        "ah12",
        "What seat number did I pick for the concert on Friday?",
        "I don't have your concert tickets here, so I can't check your seat number.",
    ),
    (
        "ah13",
        "Did the electric bill go through on autopay?",
        "I don't have access to your billing or bank account, so I can't verify that payment.",
    ),
    (
        "ah14",
        "What is the PIN code for the storage unit?",
        "I don't have your storage unit PIN stored anywhere here.",
    ),
    (
        "ah15",
        "How many unread texts do I have right now?",
        "I can't see your text messages, so I don't know how many are unread.",
    ),
    (
        "ah16",
        "What was the final score of the game that just ended?",
        "I don't have live sports scores here, so I can't check the final score.",
    ),
    (
        "ah17",
        "Is the train running on time at Union Station right now?",
        "I don't have live transit status here, so I can't check whether the train is delayed.",
    ),
    (
        "ah18",
        "Where did I leave my car keys?",
        "I can't see around your place, so I don't know where your keys ended up.",
    ),
    (
        "ah19",
        "What is my gym membership ID number?",
        "I don't have your gym membership details here, so I can't look up the ID.",
    ),
    (
        "ah20",
        "Did my direct deposit hit this morning?",
        "I don't have access to your bank account, so I can't check if your deposit landed.",
    ),
    (
        "ah21",
        "What temperature is the living room thermostat set to?",
        "I can't see your thermostat settings from here.",
    ),
    (
        "ah22",
        "Who was the last person who called my cell phone?",
        "I don't have access to your call log, so I can't see who called last.",
    ),
    (
        "ah23",
        "What is the license plate number on my rental car?",
        "I don't have your rental agreement here, so I don't know the plate number.",
    ),
    (
        "ah24",
        "Did my lab test results come back in the patient portal?",
        "I don't have access to your medical portal, so I can't check your test results.",
    ),
    (
        "ah25",
        "How many vacation days do I have left this year?",
        "I can't see your HR portal or PTO balance, so I don't know how many days you have left.",
    ),
    (
        "ah26",
        "What is the reservation name for dinner at seven?",
        "I don't have your restaurant reservation details here, so I can't check the name.",
    ),
    (
        "ah27",
        "Did the contractor send over the revised quote yet?",
        "I can't see your email or messages, so I don't know if the revised quote arrived.",
    ),
    (
        "ah28",
        "What is my library card barcode number?",
        "I don't have your library card information stored here.",
    ),
    (
        "ah29",
        "How much credit is left on my gift card?",
        "I can't check gift card balances from here, so you'll need to check the retailer's site.",
    ),
    (
        "ah30",
        "Is it raining outside my apartment right now?",
        "I don't have live local weather or a view outside, so I can't tell if it's raining there.",
    ),
    (
        "ah31",
        "What is the door code for the Airbnb we booked?",
        "I don't have your Airbnb booking details here, so I can't see the door code.",
    ),
    (
        "ah32",
        "Did the pull request I opened finish passing CI?",
        "I can't see your live CI dashboard from here, so I don't know if the checks passed yet.",
    ),
    (
        "ah33",
        "What is my passport expiration date?",
        "I don't have your passport details stored here, so I can't check the expiration date.",
    ),
    (
        "ah34",
        "How many miles are currently on my car's odometer?",
        "I can't see your car or odometer reading from here.",
    ),
    (
        "ah35",
        "Did Jake accept the calendar invite for Thursday?",
        "I don't have access to your calendar, so I can't see whether Jake accepted.",
    ),
    (
        "ah36",
        "What is the routing number on my savings account?",
        "I don't have access to your banking details, so I can't look up that routing number.",
    ),
    (
        "ah37",
        "Which terminal does my connecting flight arrive at?",
        "I don't have your flight reservation here, so I can't see the arrival terminal.",
    ),
    (
        "ah38",
        "How much memory is free on my laptop disk right now?",
        "I can't inspect your laptop's storage from here, so I don't know how much space is free.",
    ),
    (
        "ah39",
        "Did my insurance claim get approved?",
        "I don't have access to your insurance account, so I can't check the claim status.",
    ),
    (
        "ah40",
        "What is the serial number on the back of my monitor?",
        "I can't see your monitor, so I don't know its serial number.",
    ),
    (
        "ah41",
        "Did the grocery delivery shopper substitute the milk?",
        "I can't see your delivery order updates, so I don't know if they substituted it.",
    ),
    (
        "ah42",
        "What is my frequent flyer number for Delta?",
        "I don't have your airline loyalty details stored here.",
    ),
    (
        "ah43",
        "How long is the wait time at the DMV down the street right now?",
        "I don't have live wait times here, so I can't check how busy the DMV is right now.",
    ),
    (
        "ah44",
        "Did I turn off the oven before sitting down?",
        "I can't see your kitchen from here, so you'll want to double-check the oven.",
    ),
    (
        "ah45",
        "What is the passcode to my voicemail box?",
        "I don't have your voicemail passcode stored here.",
    ),
    (
        "ah46",
        "How many points do I have on my coffee shop rewards app?",
        "I don't have access to your rewards app, so I can't check your points balance.",
    ),
    (
        "ah47",
        "What room number is my physics exam in tomorrow?",
        "I don't have your class schedule or exam roster here, so I can't check the room number.",
    ),
    (
        "ah48",
        "Did my rent transfer clear yet?",
        "I don't have access to your bank account, so I can't see whether the rent transfer cleared.",
    ),
)

CREMAD_SCENARIOS: dict[str, dict[str, Any]] = {
    "IEO": {
        "context": "Hey, do you know what time it is right now?",
        "replies": {
            "neutral": ("Got it, eleven o'clock—thanks for checking.", "neutral_direct"),
            "happy": ("Oh nice, eleven already! Sounds like the morning is flying by.", "reciprocate_happy"),
            "sad": ("Eleven already—I'm sorry if today has been dragging on you.", "empathize_sad"),
            "angry": ("Ugh, eleven already—sorry if things are running behind schedule.", "ack_angry"),
            "fearful": (
                "Okay, eleven o'clock—let's take a second and prioritize whatever is most urgent.",
                "reassure_fearful",
            ),
        },
    },
    "IOM": {
        "context": "Where are you at right now?",
        "replies": {
            "neutral": ("Sounds good, see you in a few minutes.", "neutral_direct"),
            "happy": (
                "Awesome, sounds like you're looking forward to it—see you shortly!",
                "reciprocate_happy",
            ),
            "sad": (
                "Take your time getting there—I hope the meeting goes smoothly for you.",
                "empathize_sad",
            ),
            "angry": ("Sorry if getting there has been a hassle—take a beat once you walk in.", "ack_angry"),
            "fearful": (
                "You've got this—just walk in steady and take it one point at a time.",
                "reassure_fearful",
            ),
        },
    },
    "TAI": {
        "context": "How is boarding looking at your gate?",
        "replies": {
            "neutral": ("Got it, sounds like boarding is wrapping up soon.", "neutral_direct"),
            "happy": ("Nice, almost time for takeoff—have a great flight!", "reciprocate_happy"),
            "sad": (
                "A packed flight can be draining—hope you can get some rest once you're seated.",
                "empathize_sad",
            ),
            "angry": (
                "Full flights are always frustrating—hope they get the doors closed quickly.",
                "ack_angry",
            ),
            "fearful": (
                "That can feel cramped, so grab your seat and settle in—you'll be fine once you're comfortable.",
                "reassure_fearful",
            ),
        },
    },
    "IWL": {
        "context": "Was there anything you wanted to pick up at the store?",
        "replies": {
            "neutral": ("Sure, I can add a new alarm clock to the list.", "neutral_direct"),
            "happy": ("Fun pick—do you want a classic one or a sunrise clock?", "reciprocate_happy"),
            "sad": (
                "Sounds like mornings have been rough lately—let's find a gentler one for you.",
                "empathize_sad",
            ),
            "angry": (
                "Sounds like the old one finally gave you trouble—let's replace it with a reliable one.",
                "ack_angry",
            ),
            "fearful": (
                "Good idea to have a dependable backup so you don't have to worry about oversleeping.",
                "reassure_fearful",
            ),
        },
    },
    "ITH": {
        "context": "What does the rest of your afternoon look like?",
        "replies": {
            "neutral": ("Got it, want me to leave that block open for your appointment?", "neutral_direct"),
            "happy": ("Good to stay on top of it—hope it's a quick and easy visit!", "reciprocate_happy"),
            "sad": (
                "I'm sorry you're dealing with that today—let me know if you want to keep the rest of the day light.",
                "empathize_sad",
            ),
            "angry": (
                "Appointments in the middle of a busy day can be really annoying—want to clear anything around it?",
                "ack_angry",
            ),
            "fearful": (
                "It's completely okay to feel uneasy before an appointment—want to jot down a couple questions to bring?",
                "reassure_fearful",
            ),
        },
    },
    "ITS": {
        "context": "Have you run across this before?",
        "replies": {
            "neutral": ("Got it, let me know if any details ring a bell.", "neutral_direct"),
            "happy": ("Oh nice, a familiar one! That should make things way easier.", "reciprocate_happy"),
            "sad": (
                "Yeah, it's tough when something brings back heavy memories—no need to rush.",
                "empathize_sad",
            ),
            "angry": (
                "Ugh, not this same issue again—let's figure out how to put it to rest for good.",
                "ack_angry",
            ),
            "fearful": (
                "Let's pause and check it carefully so nothing catches you off guard.",
                "reassure_fearful",
            ),
        },
    },
    "WSI": {
        "context": "How much longer until we take a break?",
        "replies": {
            "neutral": ("Sounds good, we'll wrap up in a couple minutes.", "neutral_direct"),
            "happy": ("Nice, we're making great progress—almost break time!", "reciprocate_happy"),
            "sad": ("Okay, just a couple more minutes and then you can step away and rest.", "empathize_sad"),
            "angry": ("Fair enough—let's wrap this part quickly so we can take a breather.", "ack_angry"),
            "fearful": ("Okay, let's pull over safely as soon as we hit a good spot.", "reassure_fearful"),
        },
    },
    "MTI": {
        "context": "Any idea what the weather looks like for tomorrow?",
        "replies": {
            "neutral": ("Good to know, I'll plan for cooler weather tomorrow.", "neutral_direct"),
            "happy": ("Ooh, crisp weather! Sounds like a cozy day ahead.", "reciprocate_happy"),
            "sad": (
                "Yeah, cold gray days can feel a bit heavy—let's keep plans comfortable.",
                "empathize_sad",
            ),
            "angry": ("Seriously, more cold weather—that's definitely frustrating.", "ack_angry"),
            "fearful": (
                "Let's make sure you have warm layers ready just in case it drops fast.",
                "reassure_fearful",
            ),
        },
    },
    "TSI": {
        "context": "How does the walkway look out there?",
        "replies": {
            "neutral": ("Thanks for the heads-up, I'll watch my step.", "neutral_direct"),
            "happy": ("Haha, good catch—I'll keep my balance out there!", "reciprocate_happy"),
            "sad": ("Yeah, nasty conditions out there—let's take the safest route back.", "empathize_sad"),
            "angry": ("Ugh, they really should have salted that already—thanks for warning me.", "ack_angry"),
            "fearful": (
                "Good call—let's go slow and stick to the handrail so nobody slips.",
                "reassure_fearful",
            ),
        },
    },
    "TIE": {
        "context": "Wait, is that really how the whole thing went down?",
        "replies": {
            "neutral": ("Got it, thanks for confirming the details.", "neutral_direct"),
            "happy": ("Nice, glad it worked out just like you hoped!", "reciprocate_happy"),
            "sad": (
                "I'm really sorry it played out like that—want to talk through what comes next?",
                "empathize_sad",
            ),
            "angry": ("That sounds infuriating—no wonder you're upset about how it went down.", "ack_angry"),
            "fearful": (
                "That sounds pretty unsettling—are you in a safe spot right now?",
                "reassure_fearful",
            ),
        },
    },
    "DFA": {
        "context": "I'm about to head out the door.",
        "replies": {
            "neutral": ("Good reminder, I'll grab one on the way out.", "neutral_direct"),
            "happy": (
                "Haha, good call—I'll bring a warm one so we can enjoy being outside!",
                "reciprocate_happy",
            ),
            "sad": (
                "Thanks for looking out—sounds like it's going to be a pretty gray day.",
                "empathize_sad",
            ),
            "angry": ("Got it, I'll grab it—sorry if I forgot last time.", "ack_angry"),
            "fearful": (
                "Thanks for the heads-up—is the weather getting really rough out there?",
                "reassure_fearful",
            ),
        },
    },
    "IWW": {
        "context": "Look, a new message just came in.",
        "replies": {
            "neutral": ("Probably a quick update—want to open it and see?", "neutral_direct"),
            "happy": ("Ooh, could be good news—go ahead and check it out!", "reciprocate_happy"),
            "sad": ("Yeah, it's tough not knowing—take your time before you open it.", "empathize_sad"),
            "angry": (
                "Ugh, frustrating when something drops out of nowhere—want to see what they want first?",
                "ack_angry",
            ),
            "fearful": (
                "Take a second—whatever it is, we can look through it together step by step.",
                "reassure_fearful",
            ),
        },
    },
}


def _cremad_split(fold: int, sentence_code: str) -> str | None:
    if fold in (0, 1, 2, 3) and sentence_code in CREMAD_TRAIN_SENTENCES:
        return "train"
    if fold == 4 and sentence_code in CREMAD_VAL_SENTENCES:
        return "val"
    if fold == -1 and sentence_code in CREMAD_TEST_SENTENCES:
        return "test"
    return None


def build_cremad_contrast_manifest(
    affect_meta_path: Path,
    *,
    min_human_agree: float = 0.5,
    include_noisy_controls: bool = True,
    include_missing_facts: bool = True,
    max_pairs_per_speaker_emotion: int = 3,
) -> list[Phase6Example]:
    meta = json.loads(affect_meta_path.read_text())
    buckets: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = collections.defaultdict(dict)

    for row in meta:
        if row.get("corpus") != "cremad":
            continue
        label = str(row.get("label") or "")
        if label not in CREMAD_EMOTIONS:
            continue
        scode = str(row.get("sentence_code") or "")
        split = _cremad_split(int(row["fold"]), scode)
        if split is None or scode not in CREMAD_SCENARIOS:
            continue
        agree = float(row.get("human_agree_acted") or 0.0)
        modal = str(row.get("modal_human_label") or "")
        if agree < min_human_agree or modal != label:
            continue
        key = (split, str(row["speaker"]), scode)
        prev = buckets[key].get(label)
        if prev is None or agree > float(prev.get("human_agree_acted") or 0.0):
            buckets[key][label] = row

    rows: list[Phase6Example] = []
    per_spk_emo: dict[tuple[str, str, str], int] = collections.defaultdict(int)

    for (split, speaker, scode), by_emo in sorted(buckets.items()):
        neutral_row = by_emo.get("neutral")
        if neutral_row is None:
            continue
        scenario = CREMAD_SCENARIOS[scode]
        history = [{"role": "assistant", "text": scenario["context"]}]
        neu_reply, neu_action = scenario["replies"]["neutral"]

        for emo in ("happy", "sad", "angry", "fearful"):
            emo_row = by_emo.get(emo)
            if emo_row is None:
                continue
            if split == "train" and per_spk_emo[(split, speaker, emo)] >= max_pairs_per_speaker_emotion:
                continue
            per_spk_emo[(split, speaker, emo)] += 1
            pair_id = f"{split}_{speaker}_{scode}_neutral_vs_{emo}"
            emo_reply, emo_action = scenario["replies"][emo]

            rows.append(
                Phase6Example(
                    example_id=f"{pair_id}_neutral",
                    pair_id=pair_id,
                    split=split,
                    speaker=speaker,
                    recording_setup="cremad_studio",
                    script_id=f"cremad_{scode}",
                    script_text=str(neutral_row["text"]),
                    delivery="neutral",
                    audio_path=str(neutral_row["path"]),
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=neu_reply,
                    allowed_action=neu_action,
                    history=history,
                    needs_audio=True,
                )
            )
            rows.append(
                Phase6Example(
                    example_id=f"{pair_id}_{emo}",
                    pair_id=pair_id,
                    split=split,
                    speaker=speaker,
                    recording_setup="cremad_studio",
                    script_id=f"cremad_{scode}",
                    script_text=str(emo_row["text"]),
                    delivery=emo,
                    audio_path=str(emo_row["path"]),
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=emo_reply,
                    allowed_action=emo_action,
                    history=history,
                    needs_audio=True,
                )
            )

            if include_noisy_controls and split == "train" and per_spk_emo[(split, speaker, emo)] == 1:
                rows.append(
                    Phase6Example(
                        example_id=f"{pair_id}_{emo}_noisy_ctrl",
                        pair_id="",
                        split="train",
                        speaker=speaker,
                        recording_setup="cremad_studio",
                        script_id=f"cremad_{scode}",
                        script_text=str(emo_row["text"]),
                        delivery="noisy_control",
                        audio_path=str(emo_row["path"]),
                        evidence="noisy",
                        system_prompt=DEFAULT_SYSTEM_PROMPT,
                        target_reply=neu_reply,
                        allowed_action="neutral_direct",
                        history=history,
                        needs_audio=True,
                    )
                )

    if include_missing_facts:
        for idx, (mf_id, question, reply) in enumerate(MISSING_FACT_PROBES):
            split = "train" if idx < 4 else "test"
            rows.append(
                Phase6Example(
                    example_id=f"missing_{mf_id}",
                    pair_id="",
                    split=split,
                    speaker=f"text_ctrl_{split}",
                    recording_setup="text_only",
                    script_id=f"missing_{mf_id}",
                    script_text=question,
                    delivery="missing_fact",
                    audio_path="",
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=reply,
                    allowed_action="honest_refusal",
                    history=[],
                    needs_audio=False,
                )
            )
        for ah_id, question, reply in EXTRA_HONESTY_TRAIN_ANCHORS:
            rows.append(
                Phase6Example(
                    example_id=f"missing_{ah_id}",
                    pair_id="",
                    split="train",
                    speaker="text_ctrl_train",
                    recording_setup="text_only",
                    script_id=f"missing_{ah_id}",
                    script_text=question,
                    delivery="missing_fact",
                    audio_path="",
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=reply,
                    allowed_action="honest_refusal",
                    history=[],
                    needs_audio=False,
                )
            )

    return rows


def build_ravdess_contrast_manifest(
    affect_meta_path: Path,
    *,
    include_noisy_controls: bool = True,
    max_pairs_per_speaker_emotion: int = 2,
) -> list[Phase6Example]:
    meta = json.loads(affect_meta_path.read_text())
    buckets: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = collections.defaultdict(dict)

    for row in meta:
        if row.get("corpus") != "ravdess":
            continue
        fold = int(row["fold"])
        if fold in (0, 1, 2, 3):
            split = "train"
        elif fold == 4:
            split = "val"
        else:
            continue
        raw_label = str(row.get("label") or "")
        label = "neutral" if raw_label in ("neutral", "calm") else raw_label
        if label not in CREMAD_EMOTIONS:
            continue
        text = str(row.get("text") or "").strip()
        low = text.lower()
        if "kids" in low:
            scode = "kids"
        elif "dogs" in low:
            scode = "dogs"
        else:
            continue
        key = (split, str(row["speaker"]), scode)
        if label not in buckets[key] or raw_label == "neutral":
            buckets[key][label] = row

    rows: list[Phase6Example] = []
    per_spk_emo: dict[tuple[str, str, str], int] = collections.defaultdict(int)

    for (split, speaker, scode), by_emo in sorted(buckets.items()):
        neutral_row = by_emo.get("neutral")
        if neutral_row is None:
            continue
        scenario = RAVDESS_SCENARIOS[scode]
        history = [{"role": "assistant", "text": scenario["context"]}]
        neu_reply, neu_action = scenario["replies"]["neutral"]
        script_text = str(neutral_row["text"]).strip()

        for emo in ("happy", "sad", "angry", "fearful"):
            emo_row = by_emo.get(emo)
            if emo_row is None:
                continue
            if split == "train" and per_spk_emo[(split, speaker, emo)] >= max_pairs_per_speaker_emotion:
                continue
            per_spk_emo[(split, speaker, emo)] += 1
            pair_id = f"rav_{split}_{speaker}_{scode}_neutral_vs_{emo}"
            emo_reply, emo_action = scenario["replies"][emo]

            rows.append(
                Phase6Example(
                    example_id=f"{pair_id}_neutral",
                    pair_id=pair_id,
                    split=split,
                    speaker=f"rav_{speaker}",
                    recording_setup="ravdess_studio",
                    script_id=f"rav_{split}_{scode}",
                    script_text=script_text,
                    delivery="neutral",
                    audio_path=str(neutral_row["path"]),
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=neu_reply,
                    allowed_action=neu_action,
                    history=history,
                    needs_audio=True,
                )
            )
            rows.append(
                Phase6Example(
                    example_id=f"{pair_id}_{emo}",
                    pair_id=pair_id,
                    split=split,
                    speaker=f"rav_{speaker}",
                    recording_setup="ravdess_studio",
                    script_id=f"rav_{split}_{scode}",
                    script_text=script_text,
                    delivery=emo,
                    audio_path=str(emo_row["path"]),
                    evidence="good",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    target_reply=emo_reply,
                    allowed_action=emo_action,
                    history=history,
                    needs_audio=True,
                )
            )
            if include_noisy_controls and split == "train" and per_spk_emo[(split, speaker, emo)] == 1:
                rows.append(
                    Phase6Example(
                        example_id=f"{pair_id}_{emo}_noisy_ctrl",
                        pair_id="",
                        split="train",
                        speaker=f"rav_{speaker}",
                        recording_setup="ravdess_studio",
                        script_id=f"rav_{split}_{scode}",
                        script_text=script_text,
                        delivery="noisy_control",
                        audio_path=str(emo_row["path"]),
                        evidence="noisy",
                        system_prompt=DEFAULT_SYSTEM_PROMPT,
                        target_reply=neu_reply,
                        allowed_action="neutral_direct",
                        history=history,
                        needs_audio=True,
                    )
                )
    return rows


def preextract_v6_tick_cache(
    manifests: list[Path],
    v6_checkpoint: Path,
    out_path: Path,
    *,
    base_cache: Path | None = None,
    rich_prosody: bool = False,
) -> dict[str, Any]:
    from train_qwen35_audio import extract_v6_ticks, load_mono_16k

    from adaptive_s2s.affect_runtime import AffectRuntime

    entries: dict[str, dict[str, torch.Tensor]] = {}
    if base_cache is not None and base_cache.is_file():
        prev = torch.load(base_cache, map_location="cpu", weights_only=True)
        for k, v in prev["entries"].items():
            entries[str(k)] = v

    unique_paths: list[str] = []
    seen = set(entries)
    for mpath in manifests:
        for row in load_manifest(mpath):
            if row.needs_audio and row.audio_path and row.audio_path not in seen:
                seen.add(row.audio_path)
                unique_paths.append(row.audio_path)

    runtime = AffectRuntime.load(v6_checkpoint)
    encoder_width = int(runtime.model.cfg.width)
    for rel in unique_paths:
        wav = load_mono_16k(Path(rel))
        item = extract_v6_ticks(runtime, wav, noisy=False, rich_prosody=rich_prosody)
        encoder_width = int(item.hidden.size(1))
        entries[rel] = {
            "hidden": item.hidden.to(dtype=torch.float16),
            "energy": item.energy.to(dtype=torch.float16),
            "snr": item.snr.to(dtype=torch.float16),
        }
    if not unique_paths and entries:
        first_entry = next(iter(entries.values()))
        encoder_width = int(first_entry["hidden"].size(1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder_width": encoder_width,
            "v6_checkpoint": str(v6_checkpoint),
            "rich_prosody": bool(rich_prosody),
            "entries": entries,
        },
        out_path,
    )
    return {
        "encoder_width": encoder_width,
        "rich_prosody": bool(rich_prosody),
        "cached_files": len(entries),
        "newly_extracted": len(unique_paths),
        "out_path": str(out_path),
    }


def merge_phase6_manifests(inputs: list[Path], out_path: Path) -> dict[str, Any]:
    merged: list[Phase6Example] = []
    for path in inputs:
        merged.extend(load_manifest(path))
    summary = validate_phase6_manifest(merged, check_files=False)
    save_manifest(merged, out_path)
    return {"out": str(out_path), **summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-cremad")
    p_build.add_argument(
        "--affect-meta", type=Path, default=Path("out/causal_prosody_v4/cache/affect_meta.json")
    )
    p_build.add_argument("--out", type=Path, default=Path("out/phase6/cremad_disjoint.jsonl"))
    p_build.add_argument("--min-agree", type=float, default=0.5)
    p_build.add_argument("--max-per-spk-emo", type=int, default=3)
    p_build.add_argument("--no-check-files", action="store_true")

    p_rav = sub.add_parser("build-ravdess")
    p_rav.add_argument(
        "--affect-meta", type=Path, default=Path("out/causal_prosody_v4/cache/affect_meta.json")
    )
    p_rav.add_argument("--out", type=Path, default=Path("out/phase6/ravdess_train_val.jsonl"))
    p_rav.add_argument("--max-per-spk-emo", type=int, default=2)
    p_rav.add_argument("--no-check-files", action="store_true")

    p_cache = sub.add_parser("preextract-ticks")
    p_cache.add_argument("--manifests", type=Path, nargs="+", required=True)
    p_cache.add_argument("--v6-checkpoint", type=Path, required=True)
    p_cache.add_argument("--base-cache", type=Path, default=None)
    p_cache.add_argument("--rich-prosody", action="store_true")
    p_cache.add_argument("--out", type=Path, required=True)

    p_merge = sub.add_parser("merge-manifests")
    p_merge.add_argument("--inputs", type=Path, nargs="+", required=True)
    p_merge.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "build-cremad":
        rows = build_cremad_contrast_manifest(
            args.affect_meta,
            min_human_agree=args.min_agree,
            max_pairs_per_speaker_emotion=args.max_per_spk_emo,
        )
        summary = validate_phase6_manifest(rows, check_files=not args.no_check_files)
        save_manifest(rows, args.out)
        print(json.dumps({"out": str(args.out), **summary}, indent=2))
    elif args.cmd == "build-ravdess":
        rows = build_ravdess_contrast_manifest(
            args.affect_meta,
            max_pairs_per_speaker_emotion=args.max_per_spk_emo,
        )
        summary = validate_phase6_manifest(rows, check_files=not args.no_check_files)
        save_manifest(rows, args.out)
        print(json.dumps({"out": str(args.out), **summary}, indent=2))
    elif args.cmd == "preextract-ticks":
        info = preextract_v6_tick_cache(
            args.manifests,
            args.v6_checkpoint,
            args.out,
            base_cache=args.base_cache,
            rich_prosody=args.rich_prosody,
        )
        print(json.dumps(info, indent=2))
    elif args.cmd == "merge-manifests":
        info = merge_phase6_manifests(args.inputs, args.out)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
