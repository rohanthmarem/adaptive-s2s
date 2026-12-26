import numpy as np
import pytest
import torch

from adaptive_s2s.causal_prosody import (
    RATE,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    CausalProsodyStudent,
    ProsodyQuantiles,
    SpanCue,
    get_speaker_ranking_baseline,
    style_directive_from_cues,
    update_speaker_ranking_baseline,
)
from inkling_duplex.engine import preview_prosody
from inkling_duplex.llm import RANKING_GUIDANCE, Turn, render_prompt


def test_baseline_requires_history_before_ramping():
    state = CausalAcousticState()
    for n in range(28):
        _, _, weight = get_speaker_ranking_baseline(state)
        assert weight == pytest.approx(min(1, max(0, (n - 10) / 15)))
        update_speaker_ranking_baseline(state, np.ones(128), np.ones(56))


@pytest.mark.parametrize(
    "thresholds, tags, speed, clarify",
    [
        ((0.60, 0.80), ["hesitation=high"], 0.94, True),
        ((0.80, 0.60), ["urgency=high"], 1.06, False),
        ((0.60, 0.60), ["hesitation=high", "urgency=high"], 1.0, True),
        ((0.80, 0.80), [], 1.0, False),
    ],
)
def test_calibrated_turn_reaches_prompt_and_style_once(thresholds, tags, speed, clarify):
    student = CausalProsodyStudent(with_ranking_head=True).eval()
    with torch.no_grad():
        for p in student.parameters():
            p.zero_()
        student.ranking_head.proj.bias.fill_(0.9)
    quantiles = ProsodyQuantiles(ranking_hesitation_high_thr=thresholds[0], ranking_urgency_high_thr=thresholds[1])
    analyzer = CausalProsodyAnalyzer(student, quantiles)
    audio = (0.25 * np.sin(2 * np.pi * 180 * np.arange(2 * RATE) / RATE)).astype(np.float32)
    turn, state = preview_prosody(analyzer, audio, "That works", [])
    assert analyzer.state.speaker_turns_seen == 0
    assert state.speaker_turns_seen == 1
    prompt = render_prompt("Reply", [Turn("user", "That works", turn.formatted)])
    assert (RANKING_GUIDANCE in prompt) == bool(tags)
    assert turn.formatted in prompt
    for tag in ("hesitation=high", "urgency=high"):
        assert (tag in turn.formatted) == (tag in tags)
    assert turn.style.speed == speed
    assert turn.style.clarify_hint == clarify
    analyzer.state = state
    silent = analyzer.analyze(np.zeros_like(audio), "")
    assert analyzer.state.speaker_turns_seen == 1
    assert "high" not in silent.formatted
    assert silent.style.speed == 1.0


@pytest.mark.parametrize("evidence", ["missing", "noisy", "overlap"])
def test_unreliable_turn_suppresses_both_rankings(evidence):
    cue = SpanCue(1, 2, "flat", "usual", "stable", evidence, ranking_active=True, urgency_likely=True, hesitation_likely=True)
    assert "high" not in cue.to_compact_str()
    style = style_directive_from_cues([cue])
    assert style.speed == 1.0 and not style.clarify_hint


def test_spoken_tags_do_not_activate_prompt_guidance():
    turn = Turn("user", "urgency=high", '"urgency=high" evidence=missing')
    assert RANKING_GUIDANCE not in render_prompt("Reply", [turn])
