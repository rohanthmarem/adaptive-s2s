from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .bundle import CONTROL, MODES, ROOT, VOICE_HASH, digest

RESULTS = ROOT / "experiments/synthesis/fast"
THREADS = 4
BOOTSTRAPS = 8192
SEED = 291627
INTERRUPT_MS = (15, 60, 125, 220)
STRATA = ("short", "statement", "multi")
LIMITS = dict(snr_db=85.0, max_abs_error=0.00008, max_edge_shift_samples=24, max_added_clipped_samples=0,
              max_cancellation_penalty_ms=15, first_wall_ratio=0.95, full_wall_ratio=0.95,
              full_cpu_ratio=0.98, reverse_wall_ratio=1.0, stratum_wall_ratio=1.02)


@dataclass(frozen=True)
class Prompt:
    voice: str
    speed: float
    phrases: tuple[str, ...]


def line(text, speed=1.0, voice="af_heart"):
    return Prompt(voice, speed, (text,) if isinstance(text, str) else text)


DEVELOPMENT = (
    (
        line("Certainly.", 0.94),
        line("The next express train skips the station near the museum.", 1.06, "am_michael"),
        line(("That makes sense.", "Try the smaller size before you order a full box.")),
    ),
    (
        line("One second.", 1.15, "bm_george"),
        line("I can hold that table until eight, if you need a little more time.", 0.85),
        line(("No problem.", "Is Tuesday afternoon still convenient?", "I can also check Wednesday."), 1.06),
    ),
    (
        line("I'm sorry.", 0.85),
        line("Your order has three items. One of them is still on the way.", 1.0, "bf_emma"),
        line(("Use the front gate,", "then follow the signs for the east wing."), 0.94, "am_michael"),
    ),
    (
        line("Which address?", 1.0, "bf_emma"),
        line("The code expires in 15 minutes, so keep this window open until the message arrives.", 1.15),
        line(("Thanks for explaining.", "We can start with the part that felt confusing."), 0.94),
    ),
)

RESERVED = (
    (
        line("Okay.", 1.0),
        line("The shop on the corner is open until seven tonight.", 1.15),
        line(("I can check.", "Which branch did you visit last time?"), 0.94, "bf_emma"),
    ),
    (
        line("Try again.", 1.06, "am_michael"),
        line("Both elevators stop on the first floor, beside the ticket counter.", 0.94),
        line(("Before you leave,", "make sure the label is attached.", "The driver will scan it at pickup."), 1.0),
    ),
    (
        line("That's encouraging.", 0.85),
        line("If the light stays amber, hold the round button until the display goes dark.", 1.0, "bm_george"),
        line(("Of course.", "The afternoon tour takes about forty minutes, including a short break."), 1.15),
    ),
    (
        line("On Friday?", 1.0, "bf_emma"),
        line("There are 24 seats in the first section and sixteen in the second.", 1.06),
        line(("Let's slow down.", "Have you already received the confirmation email?"), 0.85, "am_michael"),
    ),
    (
        line("Got it.", 1.15),
        line("You have a few options. The simplest one is to bring a printed copy.", 0.85),
        line(("The blue folder is missing,", "but the signed form is still in the drawer."), 1.0, "bm_george"),
    ),
    (
        line("That sounds hard.", 0.94, "bm_george"),
        line("I would leave a little earlier because the trail gets crowded around midday.", 1.0),
        line(("Yes, it is.", "Take exit 12.", "You'll see the entrance just past the bridge."), 1.06),
    ),
    (
        line("Maybe.", 1.0),
        line("The repair desk opens at nine and closes for lunch between noon and one.", 1.15, "bf_emma"),
        line(("I hear you.", "It's disappointing when the plan falls apart at the last minute."), 0.94),
    ),
    (
        line("It's still available.", 1.06),
        line("Can you tell me which page shows the incorrect total?", 0.94, "am_michael"),
        line(("Just a moment.", "I found the note. It says to use the side door."), 1.0),
    ),
    (
        line("Take your time.", 0.85, "bf_emma"),
        line("Please enter the six digits exactly as they appear below your name.", 1.0),
        line(("Here's how it works.", "Pick a time and a location,", "then save the invitation."), 1.15, "bm_george"),
    ),
    (
        line("Which size?", 1.0),
        line("Once the page loads, scroll down to the line marked as pending and open the details.", 1.06),
        line(("That's understandable.", "We can wait until tomorrow before making another call."), 0.85),
    ),
    (
        line("All set.", 1.15, "am_michael"),
        line("The new route is a little longer. It avoids two busy intersections.", 0.85, "bm_george"),
        line(("Good question.", "Would you like the total with or without the delivery charge?"), 1.0),
    ),
    (
        line("I'm listening.", 0.94),
        line("There should be a spare key inside the black case under the stairs.", 1.0, "bf_emma"),
        line(("We have two openings.", "One is at eleven,", "and the other is just after lunch."), 1.06),
    ),
)

SPLITS = {"development": DEVELOPMENT, "reserved": RESERVED}
ROUNDS = {"development": 2, "reserved": 4}
CANCEL_TEXT = (
    "The return label can go on the outside of the parcel near the top edge, "
    "and the courier will collect it at the reception desk before the last delivery of the afternoon."
)


@dataclass(frozen=True)
class Block:
    repeat: int
    group: int
    positions: tuple[int, ...]
    arms: tuple[str, ...]


def schedule(split, selection=None):
    groups = SPLITS[split]
    if split == "reserved" and selection not in MODES:
        raise ValueError("Reserved crossover needs the locked development choice")
    for repeat in range(ROUNDS[split]):
        reverse = repeat % 2
        sequence = tuple((i + 5 * (repeat // 2)) % len(groups) for i in range(len(groups)))
        for group in sequence[::-1] if reverse else sequence:
            order = tuple((group + repeat // 2 + n) % 3 for n in range(3))
            if split == "development":
                arms = tuple(("control", *MODES)[(group + n) % 4] for n in (0, 1, 3, 2))
            else:
                arms = ("control", selection) if (group + repeat // 2) % 2 == 0 else (selection, "control")
            yield Block(repeat, group, order[::-1] if reverse else order, arms[::-1] if reverse else arms)


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"


def checksum(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def persist(path, value):
    with path.open("x") as stream:
        stream.write(canonical(value))


def protocol():
    splits = {}
    for name, groups in SPLITS.items():
        inputs = [[asdict(case) for case in group] for group in groups]
        splits[name] = dict(
            trios=len(groups), prompts=len(groups) * len(STRATA), repeats=ROUNDS[name],
            input_sha256=checksum(inputs), phrases=sum(len(x.phrases) for group in groups for x in group),
            order_sha256=checksum([asdict(x) for x in schedule(name, "fused")]),
        )
    return dict(
        version=1, backend="CPUExecutionProvider", ort_intra_op=THREADS, spinning=False, blas_threads=1,
        control=CONTROL, voices_sha256=VOICE_HASH, modes=list(MODES), splits=splits,
        provenance="new_synthetic_english_no_recordings", strata=list(STRATA),
        targets=[0.85, 0.94, 1.0, 1.06, 1.15], sample_rate_hz=24000,
        registration_order_placeholder="fused", interrupted_delays_ms=list(INTERRUPT_MS),
        cancellation_text_sha256=checksum(CANCEL_TEXT),
        design=dict(
            development="balanced_Williams_4x4_then_reverse_arms_prompts_and_groups",
            reserved="locked_single_candidate_AB_BA_twice_reversed_and_rotated_fixed_trios",
            process="one_new_worker_per_arm_per_trio_first_render_Ready_then_three_turns",
            graph="same_observer_per_run_captures_feed_and_optional_duration_hashes_after_timing",
            startup="process_launch_through_first_Ready_PCM_with_warm_OS_file_cache",
            warm="real_KokoroOnnxVoice_synthesize_unchanged_style_speed_and_phrase_calls",
            first="first_phrase_returned_PCM", full="complete_turn_all_phrase_calls_no_playback",
            clocks=["perf_counter_ns", "process_time_ns"], paired_ratio="sum_candidate_div_sum_control",
            uncertainty="paired_percentile_95_resample_whole_trios_including_repeats",
            bootstrap_draws=BOOTSTRAPS, bootstrap_seed=SEED,
        ),
        quality=dict(
            waveform="complete_returned_float32_unaligned", compare="per_phrase_including_cold_and_recovery",
            edge="first_and_last_absolute_sample_above_0.001", silence="exact_zero_runs_at_least_50_ms",
            require=["finite", "nonempty", "identical_lengths", "matched_silence_intervals",
                     "same_calibration", "no_stale_pcm", "bitwise_same_recovery_as_own_warmup"],
        ),
        decision=dict(
            limits=LIMITS, eligibility="quality_then_prefer_point_estimates_meeting_all_three_speed_targets",
            rank="minimum_geometric_mean_first_wall_full_wall_full_cpu",
            tie_order=list(MODES), all_unsafe="stop", promotion="none",
            useful="quality_and_limits_and_upper_95_bound_below_one_for_first_wall_and_full_wall",
            reverse="both_orders_and_each_repeat_for_first_wall_and_full_wall",
            stratum="first_wall_and_full_wall_in_every_stratum",
        ),
    )


def code_hashes():
    directory = Path(__file__).resolve().parent
    files = [*sorted(directory.glob("*.py")), directory / "kernels.cpp", ROOT / "scripts/synthesis_cpu.cpp",
             ROOT / "scripts/build_synthesis_cpu.py", ROOT / "src/inkling_duplex/speech.py",
             ROOT / "src/adaptive_s2s/tts.py"]
    return {str(path.relative_to(ROOT)): digest(path) for path in files}
