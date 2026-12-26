import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex.policy_check import CheckPlanner, check_words, contour
from inkling_duplex.policy_planner import LinearScore

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from policy_cases import planner_compounds, planner_controls
from policy_check_data import components, frame_range, read_split
from train_policy_check import train


@pytest.fixture
def planner():
    return CheckPlanner.from_file(ROOT / "experiments/policy/check.json")


def frames(direction=1):
    x = np.zeros((28, 42), dtype=np.float32)
    x[:, 33] = np.linspace(-0.4, 0.4, len(x)) * direction
    x[:, 34] = x[:, 33]
    x[:, 36] = 1
    x[:, 37] = 0.6
    x[:, 41] = 0.7
    return x


def test_check_switches_only_the_private_hint(planner):
    high = planner.plan("okay", frames())
    low = planner.plan("okay", frames(-1))
    assert high.action == "answer_check" and high.rendered_text.startswith("okay [")
    assert low.action == "plain" and low.rendered_text == "okay"
    assert not high.direct_reply and not low.direct_reply
    assert low == planner.plan("okay", frames(), mode="none")
    assert planner.plan("okay?", frames()).rendered_text == "okay?"
    assert check_words("Okay?") == check_words("okay.")
    with pytest.raises(ValueError):
        planner.plan("okay", mode="oracle")


def test_untrusted_frames_reduce_to_identical_text_scores_and_actions(planner):
    corrupt = frames()
    corrupt[-1, 33] = np.nan
    silence = np.zeros((24, 42))
    weak = frames()
    weak[:, 41] = -0.99
    for text in ("okay", "really", "right"):
        baseline = planner.plan(text, frames(), mode="text")
        for bad in (None, silence, weak, corrupt, frames()[:3], frames() * 50):
            assert planner.score(text, bad) == planner.score(text)
            assert planner.plan(text, bad) == baseline
        for label in ("weak", "missing", "overlap", ""):
            assert planner.plan(text, frames(), evidence=label) == baseline
            assert planner.score(text, frames(), evidence=label) == planner.score(text)
    with pytest.raises(ValueError, match="42 channels"):
        contour(frames()[:, :9])


def test_protected_instructions_survive_maximal_audio_and_lexical_confidence(planner):
    aggressive = replace(planner, text=LinearScore(1e6, {}))
    for case in planner_controls() + planner_compounds():
        history = [message for _, message in case.history]
        plain = planner.plan(case.text, history=history, mode="none")
        assert aggressive.plan(case.text, frames(), history=history) == plain
        assert aggressive.plan(case.text, frames(-1), history=history) == plain
        assert plain.action != "answer_check"


def test_segment_uses_only_complete_causal_frames():
    start, end = frame_range(0.039, 0.559)
    assert (start, end) == (2, 27)
    x = frames()
    original = contour(x[start:end])
    x[end:] = np.nan
    x[:start] = np.nan
    assert original and contour(x[start:end]) == original
    assert frame_range(0.14, 0.58) == (7, 29)


def test_components_block_indirect_speaker_overlap_and_training_checks_split(tmp_path):
    groups = components(
        [
            {"meeting": "a", "speakers": ["x"]},
            {"meeting": "b", "speakers": ["z", "y"]},
            {"meeting": "c", "speakers": ["x", "z"]},
            {"meeting": "d", "speakers": ["w"]},
        ]
    )
    assert groups == {"a": "a", "b": "a", "c": "a", "d": "d"}
    with pytest.raises(ValueError, match="training partition"):
        train([{"split": "other"}])
    (tmp_path / "train.jsonl").write_text("{}\n")
    (tmp_path / "train_inputs.json").write_text(json.dumps({"sha256": "stale"}))
    with pytest.raises(ValueError, match="Modified"):
        read_split(tmp_path, "train")
