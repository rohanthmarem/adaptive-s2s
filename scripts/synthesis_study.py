from __future__ import annotations

import random
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "out/synthesis/delivery"
PRIOR = ROOT / "out/synthesis/expression/verified"
SEED = 81723
UNSEEN = ("af_alloy", "am_adam", "bf_alice", "bm_fable", "af_sarah", "am_puck", "af_sky", "bm_lewis")
RETURNING = ("bm_george", "bf_isabella", "am_michael", "af_heart")
SENTENCES = (
    "Could you wait until the second beep?",
    "Do you want the seat by the window?",
    "Please bring the red folder with you.",
    "Should I move the call to Thursday?",
    "Your train leaves from platform sixteen.",
    "Keep the small key in your pocket.",
    "I can read the last part again.",
    "Did you mean fifteen or fifty tickets?",
)
STRENGTHS = {"moderate": 0.75, "light": 0.5}
LONG_THRESHOLD = 36
PROFILES = ("moderate", "adaptive", "light")
ARMS = ("fixed", "hold_h", "hold_u", "speed_h", "speed_u", "both_h", "both_u")
PRIOR_MISSES = ("transfer-07-bm_george", "main-03-am_michael")


def source_profile(profile, phonemes):
    if profile == "adaptive":
        return "moderate" if phonemes <= LONG_THRESHOLD else "light"
    return profile


def select_profile(scores):
    for profile in PROFILES:
        result = scores[profile]
        if (
            result["new_whisper_errors"] == 0
            and result["mean_opening_st"] >= 0.5
            and result["positive"] >= 0.9 * result["pairs"]
            and result["miss_recovered"]
            and result["speaker_swaps"] == result["active_overrange"] == 0
        ):
            return profile, True
    return "light", False


def key(index, voice):
    return f"new-{index:02}-{voice}"


def holdout():
    cases = []
    rng = random.Random(SEED)
    for voices in (UNSEEN, RETURNING):
        swap = set()
        for i in range(0, len(SENTENCES), 2):
            flip = set(rng.sample(voices, len(voices) // 2))
            swap.update((i if v in flip else i + 1, v) for v in voices)
        for index, voice in product(range(len(SENTENCES)), voices):
            cases.append(dict(
                key=key(index, voice), voice=voice, index=index, text=SENTENCES[index],
                split="unseen" if voices == UNSEEN else "returning", swap=(index, voice) in swap,
            ))
    rng.shuffle(cases)
    return cases


def matched_arm(arm):
    return "speed_" + arm[-1] if arm.startswith("both_") else "fixed"


def panel_pairs(misses):
    selected = []
    for i, voice in enumerate(UNSEEN):
        direction = "h" if i % 4 < 2 else "u"
        selected.append((key(i, voice), "speed_" + direction, "both_" + direction))
    for i, voice in enumerate(RETURNING):
        selected.append((key(2 * i + 1, voice), "fixed", "hold_h" if i % 2 == 0 else "hold_u"))
    selected.extend((case, "old_h", "hold_h") for case in PRIOR_MISSES)
    for category, fallback in (
        ("whisper", (key(1, "bf_isabella"), "fixed", "hold_h")),
        ("ctc_both_offsets", (key(7, "am_puck"), "speed_u", "both_u")),
    ):
        options = sorted(misses.get(category, ()))
        used = {p[0] for p in selected}
        if fallback[0] in used:
            fallback = (key(6, "am_adam"), "speed_u", "both_u")
        selected.append(next((item for item in options if item[0] not in used), fallback))
    return selected
