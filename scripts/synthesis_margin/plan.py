from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from scripts.synthesis_fast.bundle import CONTROL, ROOT, VOICE_HASH, digest
from scripts.synthesis_fast.study import checksum

from . import policy
from .cases import CONTROLS, DELAYS_MS, DEV_ARMS, GROUPS, INTERRUPT, ROUNDS, STRATA, TREATMENTS, schedule

RESULTS = ROOT / "experiments/synthesis/margin"
STAGES = ROOT / "out/synthesis/streaming/bundle"
ARCHIVE = ROOT / "out/synthesis/streaming/development4/full"
STAGE_HASHES = {
    "utterance.onnx": "0ee28dbbda44275cdf9a865623122bae2c1e71c32156e53b00e1c753429b8c5f",
    "vocoder.onnx": "96fe493a3cf4b333ec5cea79aea0e2f161ba782a51c1df1f1fcf69fb195bd2a7",
}
FUSED = "24f6dbe6ca9365cf81f977c8c7258d839b3e4e1d69b16de45218f501ec11a93b"
WHISPER_REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
WHISPER_SHA = "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"
FROZEN_FAST = "1b326f28eaded31522d626a1e0d817f6186f31e5141f8fc5eadef5200f926faf"
CPU_THREADS = 4
CAP_MIB = 900
SEED = 137921
DRAWS = 8192
WAVE_LIMITS = dict(
    lost_reference_samples=0, added_overrange_clips=0, nonfinite_fallbacks=0, stale_samples=0, changed_recoveries=0,
    max_interrupt_overhead_ms=15, max_interrupt_ms=50, median_spectral_distance=0.18,
    p95_spectral_distance=0.35, p95_median_level_error_db=1.5, p95_median_pitch_error_cents=40,
    p95_boundary_shift_ms=60, max_boundary_shift_ms=125, p95_trimmed_length_change_ms=65,
    p95_active_mismatch=0.05, p95_added_pause_ms=40,
)
ASR_LIMITS = dict(
    development=dict(extra_errors_per_word=0.025, extra_edge_misses=1),
    reserved=dict(extra_errors_per_word=0.015, extra_edge_misses=2, upper_extra_errors_per_word=0.03),
)
SPEED_LIMITS = dict(
    accelerate=dict(first_ms=0.85, first_audible_ms=0.90, full_ms=0.90, cpu_ms=0.88, cold_ms=1.08),
    fused=dict(first_ms=0.92, first_audible_ms=0.94, full_ms=0.94, cpu_ms=0.90, cold_ms=1.08),
)
SOURCES = {
    "duration": "https://github.com/hexgrad/kokoro/blob/main/kokoro/model.py#L100-L112",
    "vocoder": "https://github.com/hexgrad/kokoro/blob/main/kokoro/istftnet.py#L275-L306",
    "adain": "https://github.com/hexgrad/kokoro/blob/main/kokoro/istftnet.py#L16-L26",
    "inference": "https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/__init__.py#L213-L233",
    "trim": "https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/trim.py#L194-L259",
    "multiresolution_spectrum": "https://arxiv.org/abs/1910.11480",
    "asr": "https://arxiv.org/abs/2212.04356",
    "listening_limits": "https://www.isca-archive.org/interspeech_2017/rosenberg17_interspeech.html",
}


def archive():
    files = sorted(ARCHIVE.glob("*.json"))
    if len(files) != 31:
        raise ValueError("Expected the archived development-only trace")
    rendered = confirmations = 0
    events = []
    first = []
    for file in files:
        row = json.loads(file.read_text())
        rendered += len(row["renders"])
        confirmations += len(row["confirmations"])
        events.extend(x for render in row["renders"] for x in render["events"])
        first.append(row["renders"][0]["events"][0])

    def describe(records):
        frames = sum(e["frames"] for e in records)
        trimmed = 0
        proposals = 0
        breaches = 0
        for e in records:
            total = e["frames"] * policy.FRAME
            trimmed += total - e["trim_end"] + e["trim_head"]
            predicted = policy.predict(e["durations"], e["tokens"][-2] in (3, 4, 5, 6))
            proposals += predicted.omitted()
            breaches += int(any(policy.overlap(predicted, e["trim_head"], total - e["trim_end"])))
        return dict(
            calls=len(records), raw_frames=frames, discarded_samples=trimmed,
            discarded_fraction=trimmed / (frames * policy.FRAME), proposed_removed_frames=proposals,
            proposed_removed_fraction=proposals / frames, in_sample_support_breaches=breaches,
            pre_vocoder_wall_fraction=sum(e["pre_ms"] for e in records) / sum(e["total_ms"] for e in records),
        )

    return dict(
        path=str(ARCHIVE.relative_to(ROOT)), metadata_sha256=checksum([digest(p) for p in files]),
        confirmed=confirmations, rendered=rendered, extra_sentence_calls=len(events) - rendered,
        all=describe(events), first=describe(first), role="design_only_no_assets",
    )


def registration():
    panels = {}
    for name, groups in GROUPS.items():
        samples = [[asdict(turn) for turn in group] for group in groups]
        ordering = [asdict(block) for block in schedule(name, TREATMENTS[0])]
        panels[name] = dict(
            trios=len(groups), replies=sum(map(len, groups)), repeats=ROUNDS[name],
            cold_trials_per_arm=len(ordering), steady_trials_per_arm=3 * len(ordering),
            unique_phrases=sum(len(x.phrases) for group in groups for x in group),
            input_sha256=checksum(samples), schedule_sha256=checksum(ordering),
        )
    return dict(
        version=1, sources=SOURCES, archived_development=archive(),
        assets=dict(
            control=CONTROL, previous_fused_graph=FUSED, previous_reserved=FROZEN_FAST,
            full_context=STAGE_HASHES, voices=VOICE_HASH, whisper_revision=WHISPER_REVISION, whisper_model=WHISPER_SHA,
        ),
        arms=dict(
            development=list(DEV_ARMS), reserved=[*CONTROLS, "development_selection"],
            selection_order_placeholder=TREATMENTS[0], whole="uncropped_split_with_fused_normalization",
            crop="duration_bounded_compaction", compensated="crop_plus_virtual_silent_context_moments",
        ),
        cpu=dict(provider="CPUExecutionProvider", intra_op=CPU_THREADS, spinning=False, blas=1, asr=1,
                 single_resident_arm=True, combined_mib=CAP_MIB),
        material=dict(
            source="disjoint_synthetic_turns", strata=list(STRATA), panels=panels, responses_cached=False,
            speed="StyleDirective_speed_with_default_Kokoro_calibration_in_isolated_home_exact_input_hash_match",
            trim="unchanged_kokoro_trim_60dB_2048_512", sample_rate=policy.RATE, model_frame_samples=policy.FRAME,
            first="single_committed_reply_all_phrases_available_at_dispatch", device_playback=False,
        ),
        intervention=dict(
            intact=["text", "tokens", "style", "speed", "duration", "prosody", "harmonic_source", "raw_sample_clock"],
            maximum_head_frames=policy.HEAD_LIMIT, maximum_tail_frames=policy.TAIL_LIMIT, minimum_frames=policy.MIN_RETAINED,
            protected_leading_pad_frames=policy.KEEP_HEAD, terminal_tokens=policy.END_MARKS,
            tail_basis="final_punctuation_duration_excluding_eos", cosine_ramp_samples=policy.FADE,
            compensation="two_frame_band_one_frame_inward_representing_each_omitted_side_in_adain_statistics",
            fallback="rerender_complete_vocoder_on_any_edge_risk_including_cost",
            edge_samples=policy.FRAME, edge_peak=policy.EDGE_PEAK, edge_rms=policy.EDGE_RMS,
            overrange=1.0, nonfinite=True,
        ),
        audit=dict(
            blind="seal_all_worker_records_before_reading_full_control_pcm_or_transcribing",
            proposed_and_applied=True, support="omitted_samples_including_fade_inside_full_reference_trim",
            crops_from="candidate_duration_and_terminal_token_only_no_reference_audio",
            drift="unshifted_full_clock_multiresolution_spectral_convergence_20_40ms_and_10ms_envelope",
            active_threshold_dbfs=-45, pitch="voiced_normalized_autocorrelation_50_to_450Hz",
            asr="offline_Whisper_base_en_int8_beam5_per_unique_waveform_on_joined_returned_phrases",
            asr_units="lowercase_english_words_apostrophes_removed_digits_zero_to_twenty_as_words",
            edge_recall="first_and_last_word_per_original_sentence_or_phrase_from_whole_turn_alignment",
            duplicates="require_exact_repeated_pcm_across_cold_and_steady_no_inference_cache",
            human_preference=False,
        ),
        design=dict(
            cold="fresh_process_launch_through_first_actual_reply_publication_os_cache_warm",
            steady="three_turns_after_one_actual_cold_reply_no_ready_or_discarded_warmups",
            first_ms="first_nonempty_phrase_callback_minus_dispatch",
            first_audible_ms="first_ms_plus_first_active_10ms_frame",
            full_ms="final_callback_minus_dispatch", cpu_ms="process_cpu_dispatch_to_finish_including_fallback",
            cold_ms="launch_to_first_pcm", orders="balanced_rotating_arms_reversed_in_pairs",
            cold_cpu_ms="total_process_cpu_at_first_publication_including_initialization",
            ratio="sum_candidate_div_sum_control", uncertainty="percentile_95_resample_trios_with_all_repeats",
            bootstrap_seed=SEED, bootstrap_draws=DRAWS, interruption_ms=list(DELAYS_MS),
            interruption_input_sha256=checksum(INTERRUPT), events="actual_onnx_run_then_cancel_and_recover",
            recovery_sha256=checksum("Fresh paper is on the shelf."),
            separate_retry_diagnostic="single_forced_full_rerender_and_10ms_interruption_inside_second_vocoder",
        ),
        decision=dict(
            waveform=WAVE_LIMITS, word_error=ASR_LIMITS, timings=SPEED_LIMITS,
            control_gate="accelerate_fused_bit_identity_and_no_crop_sham_raw_snr_ge_75dB",
            candidate_gate="waveform_and_word_error_limits_then_faster_steady_first_and_cpu_than_both_controls",
            rank="lowest_p95_spectral_distance_then_lower_cpu_then_declared_order",
            none_eligible="stop_before_reserved", timing_controls=list(CONTROLS),
            reserved="all_thresholds_plus_first_and_cpu_upper_ratio_below_one_and_point_gains_both_orders_every_stratum",
            exclusions="none", live_promotion=False,
        ),
    )


def sources():
    root = Path(__file__).resolve().parent
    paths = [*root.glob("*.py"), *root.glob("*.cpp"), *sorted((root.parent / "synthesis_fast").glob("*.py")),
             root.parent / "synthesis_fast/kernels.cpp", root.parent / "synthesis_cpu.cpp",
             root.parent / "build_synthesis_cpu.py", ROOT / "src/adaptive_s2s/tts.py",
             ROOT / "src/inkling_duplex/speech.py", ROOT / "src/adaptive_s2s/asr.py",
             ROOT / "tests/test_synthesis_margin.py", root.parent / "benchmark_spoken_reasoning.py",
             root.parent / "spoken_reasoning.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}
