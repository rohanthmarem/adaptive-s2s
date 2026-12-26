from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from importlib.metadata import version

from synthesis_focus_graph import DEST
from synthesis_focus_study import (
    ASR_WEIGHTS, GRAPH, KERNELS, OUT, PROTOCOL, RESULTS, ROOT, SEED, SPEAKERS, SPEEDS, VOICES,
    case, digest, encode, sha, write_json,
)
from inkling_duplex.synthesis_focus import GAIN_DB, WordTarget
from inkling_duplex.synthesis_focus_native import NativeShape

STUDY = OUT / "native"
REGISTERED = RESULTS / "focus_native_protocol.json"
CHOICE = RESULTS / "focus_native_selection.json"
RUN_SEED = 320719
BLOCK = 3
LOAD_CAP = {"neutral": 3, "prior": 3, "native": 6}
CALLS = ("native", "level", "prior", "sham")
OPTIONS = {
    "pitch": NativeShape(4.0, 0.0, 0),
    "brief": NativeShape(3.5, 2.5, 0),
    "balanced": NativeShape(3.5, 2.5, 1),
    "broad": NativeShape(4.5, 3.5, 2),
}
DEVELOPMENT = (
    ("Sophie paid the parking fee.", "Sophie", "parking"),
    ("I left the keys beside a bowl.", "keys", "bowl"),
    ("Look for the brown jacket in my room.", "brown", "jacket"),
    ("Did the city replace the bridge?", "city", "bridge"),
    ("Can you arrange the pillows before dinner?", "arrange", "dinner"),
    ("Melt the butter and fold in sugar.", "butter", "sugar"),
    ("Choose a sunny window for your plants.", "sunny", "plants"),
    ("He ordered water. I ordered tea.", "ordered", "tea"),
)
HELD = {
    "contrast": (
        ("Oliver called the museum before lunch.", "Oliver", "museum"),
        ("Pack the yellow towel with the purple one.", "yellow", "purple"),
        ("The driver brought a crate instead of a basket.", "crate", "basket"),
        ("They rented a cabin near the lake.", "rented", "lake"),
        ("Take the stairs on the left.", "stairs", "left"),
        ("We expected rain and got snow.", "rain", "snow"),
        ("You can borrow my pen or my pencil.", "pen", "pencil"),
        ("Leah finished the report without help.", "Leah", "help"),
        ("Did you hear the whistle from the garden?", "whistle", "garden"),
        ("Only the chef knew about the surprise.", "Only", "chef"),
        ("I asked for an aisle seat, not a window seat.", "aisle", "window"),
        ("Please charge the tablet before the camera.", "tablet", "camera"),
    ),
    "dialogue": (
        ("I can check the balance after your payment clears.", "balance", "payment"),
        ("Would Thursday work better than Saturday?", "Thursday", "Saturday"),
        ("The appointment is at noon in the west wing.", "noon", "west"),
        ("You can cancel the order or request a refund.", "cancel", "refund"),
        ("Let's keep the receipt for the return.", "receipt", "return"),
        ("I'll update your address after the call.", "address", "call"),
        ("That sounds tiring. We can pause here.", "tiring", "pause"),
        ("I can reserve a table at a quiet restaurant.", "table", "quiet"),
    ),
    "repeated": (
        ("Turn right, then turn left.", "Turn", "turn"),
        ("I need the key. She has the key.", "key", "key"),
        ("Pass the red bag and keep the red box.", "red", "red"),
        ("Check the label before you check the seal.", "Check", "check"),
    ),
}
FILES = (
    "src/inkling_duplex/synthesis_focus_native.py", "src/inkling_duplex/synthesis_focus.py",
    "src/inkling_duplex/synthesis_focus_kokoro.py", "scripts/synthesis_focus_native_study.py",
    "scripts/synthesis_focus_native_run.py", "scripts/synthesis_focus_native_score.py",
    "scripts/synthesis_focus_graph.py", "scripts/synthesis_focus_study.py", "scripts/synthesis_focus_render.py",
    "scripts/synthesis_focus_score.py", "scripts/benchmark_spoken_reasoning.py",
    "scripts/check_synthesis_contour.py", "scripts/synthesis_windows.py", "src/adaptive_s2s/tts.py",
    "src/inkling_duplex/speech.py", "src/adaptive_s2s/asr.py",
)


def sentences(panel):
    if panel not in {"development", "held"}:
        raise ValueError("Unexpected native focus panel")
    suites = HELD if panel == "held" else {"development": DEVELOPMENT}
    return [
        case(f"nf-{suite}-{i:02}", suite, *sample)
        for suite, rows in suites.items() for i, sample in enumerate(rows)
    ]


def plan(panel):
    result = []
    for i, item in enumerate(sentences(panel)):
        for j, speaker in enumerate(SPEAKERS):
            if panel == "development" and i % 2 != j:
                continue
            result.append(item | dict(
                voice=speaker, speed=SPEEDS[(i + j) % len(SPEEDS)], pair=item["id"] + "-" + speaker,
            ))
    random.Random(RUN_SEED).shuffle(result)
    return result


def modes(panel):
    return (*OPTIONS, "sham") if panel == "development" else CALLS


def arms(panel):
    return ("neutral", *(m + "_" + s for m in modes(panel) for s in "ab"))


def request(row, arm):
    if arm == "neutral":
        return None
    key, side = arm.rsplit("_", 1)
    if key not in (*OPTIONS, *CALLS):
        raise ValueError("Unexpected focus condition")
    i = row["targets"][side]
    return WordTarget(i, row["words"][i])


def batches(panel):
    cases = plan(panel)
    engines = ["neutral", "native"] if panel == "development" else ["neutral", "native", "prior"]
    for i in range(0, len(cases), BLOCK):
        block = i // BLOCK
        at = block % len(engines)
        order = engines[at:] + engines[:at]
        if block // len(engines) % 2:
            order.reverse()
        for engine in order:
            samples = []
            for j, row in enumerate(cases[i:i + BLOCK], i):
                names = [a for a in arms(panel) if a.split("_")[0] == engine] if engine != "native" else [
                    a for a in arms(panel) if a != "neutral" and not a.startswith("prior_")
                ]
                if j % 2:
                    names.reverse()
                shift = (j // 2) % len(names)
                samples.extend((row, arm) for arm in names[shift:] + names[:shift])
            for k in range(0, len(samples), LOAD_CAP[engine]):
                yield block, engine, samples[k:k + LOAD_CAP[engine]]


def declaration():
    previous = json.loads(PROTOCOL.read_text())["design"]["sentences"]
    groups = [previous, sentences("development"), sentences("held")]
    for i, rows in enumerate(groups):
        words = {row["words"][k].casefold() for row in rows for k in row["targets"].values()}
        others = [row for other in groups[:i] for row in other]
        if any(
            row["words"][k].casefold() in words for row in others for k in row["targets"].values()
        ) or {row["text"] for row in rows} & {row["text"] for row in others}:
            raise ValueError("Reuse of a sentence or selected word across panels")
    panels = {}
    for panel in ("development", "held"):
        schedule = [(b, e, r["pair"], a) for b, e, samples in batches(panel) for r, a in samples]
        panels[panel] = dict(
            sentences=sentences(panel), pairs=len(plan(panel)), arms=arms(panel),
            calls=len(schedule), schedule_sha256=sha(encode(schedule).encode()),
        )
    return dict(
        sources=dict(
            duration="https://arxiv.org/abs/2307.07062",
            emphasis="https://www.isca-archive.org/interspeech_2022/seshadri22_interspeech.html",
            listening="https://www.isca-archive.org/ssw_2025/bauer25_ssw.pdf",
            model="https://github.com/hexgrad/kokoro/blob/main/kokoro/model.py",
            decoder="https://github.com/hexgrad/kokoro/blob/main/kokoro/istftnet.py",
            norm_target="https://github.com/yl4579/StyleTTS2/blob/main/train_second.py",
            mel_norm="https://github.com/yl4579/StyleTTS2/blob/main/utils.py",
            phonemizer="https://github.com/espeak-ng/espeak-ng/blob/master/dictsource/en_list#L5202-L5250",
            acoustic="https://www.fon.hum.uva.nl/praat/manual/Sound__To_Pitch__raw_autocorrelation____.html",
        ),
        base_graph=GRAPH, kernels=KERNELS, voices=VOICES, bundle=json.loads((DEST / "manifest.json").read_text()),
        prior_stages=json.loads(PROTOCOL.read_text())["model"]["full_utterance_stages"],
        asr=ASR_WEIGHTS, detector=json.loads((RESULTS / "focus_one.json").read_text())["detector"],
        previous_comparison=digest(RESULTS / "focus_one.json"),
        versions={k: version(k) for k in (
            "kokoro-onnx", "onnxruntime", "espeakng-loader", "phonemizer", "numpy", "soxr",
            "praat-parselmouth", "faster-whisper",
        )},
        code={filename: digest(ROOT / filename) for filename in FILES},
        design=dict(
            panels=panels, speakers=SPEAKERS, speed_rotation=SPEEDS, seed=RUN_SEED,
            fresh_synthesis_every_request=True, reuse_identical_pcm_for_scoring=True, rerolls=False,
            baselines=dict(
                neutral="unmodified_warm_accelerate_graph", prior="two_stage_full_graph_plus_psola",
                sham="fresh_native_graph_zero_controls_each_target", level=dict(only="pcm_gain", peak_db=GAIN_DB),
            ),
            development=dict(
                options={k: asdict(v) for k, v in OPTIONS.items()}, v6=False, whisper=False, native_clock=True,
                target_median_pitch_delta_st=[1.25, 6.5], target_rms_delta_db=[0.5, 5.5],
                sibling_max_absolute_median_pitch_st=1, sibling_max_absolute_rms_db=1.25,
                rank=["most_requests_in_all_bounds", "fewest_frames", "lowest_energy", "lowest_pitch"],
                require_zero_new_overrange=True, require_exact_sham=True, selection_frozen_before_held=True,
            ),
            primary=dict(
                detector="frozen_v6", clock="independent_whisper_base_en_word_timestamps",
                margin="(A_score_in_A - B_score_in_A) - (A_score_in_B - B_score_in_B)",
                success="margin_positive", ties="failure", missing="failure", denominator="all_held_pairs",
                controls=["sham", "level", "prior", "reversed_targets"], report_individual_choice=True,
            ),
            secondary=dict(
                independent="praat_autocorrelation_waveform_pitch", clock="same_independent_whisper_timestamps",
                voiced_frames_minimum=3, quantile=0.8, pitch_hz=[65, 450], step_s=0.01,
                both_delta_st_ge=0.75, reference="same_word_in_other_requested_synthesis",
                local_checks="native_clock_median_pitch_rms_duration_and_non_target_drift",
            ),
            intelligibility=dict(model="whisper_base_en_int8_beam5", metrics=["wer", "new_errors", "target_recall"]),
            latency=dict(
                cpu_threads=1, warm=True, independent_calls=True, rotating_blocks=BLOCK, max_calls_per_load=LOAD_CAP,
                order="counterbalanced", paired_median_ci="sentence_cluster_bootstrap",
                include=["front_end", "model", "trim", "control", "peak_guard"],
                exclude=["model_load", "asr", "detector", "hardware_playback"],
                comparisons=["neutral", "prior", "sham", "level"], clocks=["wall_ms", "cpu_ms", "audible_ms"],
            ),
            bootstrap=dict(unit="sentence_both_voices", repetitions=5000, seed=SEED, ci=0.95),
            follow_up=dict(
                require_exact_shams=True, minimum_mapped=0.90, minimum_strict_v6_lower_ci_exclusive=0.5,
                minimum_paired_advantage_over_intensity_lower_ci_exclusive=0,
                minimum_dual_pitch_lower_ci_exclusive=0.5, maximum_added_wer=0.01,
                new_8x_overrange=0, median_wall_delta_prior_lt_ms=0,
            ),
            human_judgments=False, deployment=False,
        ),
    )


def frozen():
    if encode(json.loads(REGISTERED.read_text())) != encode(declaration()):
        raise ValueError("Native study changed after registration")
    return digest(REGISTERED)


def selected(signature):
    from synthesis_focus_native_score import choose

    if not CHOICE.is_file():
        raise ValueError("Complete the development selection before opening held trials")
    choice = json.loads(CHOICE.read_text())
    folder = STUDY / "development"
    values = folder / "development_values.json"
    name, passes = choose(json.loads(values.read_text()), json.loads(REGISTERED.read_text())["design"]["development"])
    if (
        choice["protocol"] != signature or choice["selected"] != name or choice["eligible_requests"] != passes
        or choice["shape"] != asdict(OPTIONS[name]) or choice["values"] != digest(values)
        or choice["development_signals"] != digest(folder / "signals.json")
    ):
        raise ValueError("Development selection changed")
    return OPTIONS[name]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    if parser.parse_args().freeze:
        if REGISTERED.exists():
            raise SystemExit("Native protocol already exists")
        write_json(REGISTERED, declaration())
    print(frozen())
