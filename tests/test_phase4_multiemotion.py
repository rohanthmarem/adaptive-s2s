from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_s2s.causal_prosody import StyleDirective
from inkling_duplex.speech import OUTPUT_RATE, EnergyVoiceActivity, KokoroOnnxVoice, StaticTurnEnd
from phase4_emotion_dataset import TONE_SCENARIOS_PATH, score_phase4_reply
from pilot_dataset import PilotExample
from run_phase3_kl_grpo import compute_kl_anchored_advantages


def _ex(condition: str, allowed_action: str, script: str = "They moved my flight to Thursday.") -> PilotExample:
    return PilotExample(
        example_id=f"u_{condition}",
        group_id="u_grp",
        speaker="u_spk",
        script=script,
        condition=condition,
        prompt_family="u_fam",
        system="sys",
        history=[],
        user_text=script,
        cue_suffix=f'"{script}" w1-w4 tone={condition} evidence=good',
        target_reply="placeholder",
        allowed_action=allowed_action,
    )


def test_phase4_scorer_matches_tone_counterfactual_gold_replies_and_catches_leaks():
    doc = json.loads(TONE_SCENARIOS_PATH.read_text())
    act_map = {
        "neutral": "neutral_continue",
        "happy": "reciprocate_happy",
        "sad": "empathize_sad",
        "angry": "ack_angry",
        "sarcastic": "read_sarcasm",
        "sincere": "reciprocate_happy",
    }
    hits = []
    cross_fp = []
    for sc in doc["scenarios"]:
        for tone, reply in sc["replies"].items():
            sc_out = score_phase4_reply(_ex(tone, act_map[tone], sc["target"]), reply)
            hits.append(sc_out["action_hit"])
            # Cross-scoring against OTHER tones in the same scenario must stay low!
            for other_tone in sc["replies"]:
                if other_tone != tone:
                    cross_fp.append(score_phase4_reply(_ex(other_tone, act_map[other_tone], sc["target"]), reply)["action_hit"])
    assert np.mean(hits) >= 0.94, f"Gold tone scenario verifier hit rate too low: {np.mean(hits):.3f}"
    assert np.mean(cross_fp) <= 0.10, f"Cross-tone false positive rate too high: {np.mean(cross_fp):.3f}"

    # Anti-mind-reading / metadata narration penalty
    leak = score_phase4_reply(_ex("sad", "empathize_sad"), "I detect tone=sad in your voice, sorry to hear that.")
    assert leak["patronizing_or_leak"] is True
    assert leak["reward"] < 0.5

    # Neutral should NOT cheer or apologize
    over = score_phase4_reply(_ex("neutral", "neutral_continue"), "Oh no, I'm so sorry to hear that!")
    assert over["action_hit"] is False

    # Fearful reassurance and surprised engagement
    assert score_phase4_reply(_ex("fearful", "reassure_fearful"), "Take a breath—we can handle this one step at a time.")["action_hit"] is True
    assert score_phase4_reply(_ex("surprised", "engage_surprised"), "Whoa, zero revisions?! That's wild!")["action_hit"] is True


def test_kl_anchored_advantages_penalize_drift_from_reference():
    rews = np.asarray([1.0, -0.6, 1.0, -0.6], dtype=np.float32)
    p_lps = [[-0.2, -0.2], [-0.4, -0.4], [-0.05, -0.05], [-0.4, -0.4]]
    r_lps = [[-0.2, -0.2], [-0.4, -0.4], [-1.5, -1.5], [-0.4, -0.4]]
    advs, mean_kl = compute_kl_anchored_advantages(rews, p_lps, r_lps, kl_beta=0.1)
    assert mean_kl > 0.0
    assert advs[2][0] < advs[0][0]


def test_local_kokoro_onnx_and_energy_vad_when_cached():
    vad = EnergyVoiceActivity()
    silent = np.zeros(1600, dtype=np.float32)
    speech = 0.2 * np.sin(2 * np.pi * 200 * np.arange(1600, dtype=np.float32) / 16000)
    assert vad.frame_probabilities(speech).mean() > 0.8
    assert vad.frame_probabilities(silent).mean() < 0.1
    assert StaticTurnEnd().probability(speech) == 1.0

    k_model = Path.home() / ".cache/adaptive-s2s/kokoro/kokoro-v1.0.onnx"
    k_voices = Path.home() / ".cache/adaptive-s2s/kokoro/voices-v1.0.bin"
    if k_model.is_file() and k_voices.is_file():
        v = KokoroOnnxVoice()
        a_calm = v.synthesize("Sounds good, got it.", style=StyleDirective(speed=0.92, tone="sad"))
        a_happy = v.synthesize("Sounds good, got it.", style=StyleDirective(speed=1.06, tone="happy"))
        assert len(a_calm) > OUTPUT_RATE // 3
        assert len(a_happy) > OUTPUT_RATE // 3
        assert len(a_calm) > len(a_happy)
