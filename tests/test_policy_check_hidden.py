import json
import sys
from pathlib import Path
from unittest.mock import patch
from xml.etree.ElementTree import Element

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.policy_check import CheckPlanner
from inkling_duplex.policy_check_hidden import (
    EndProjection,
    HiddenCheckPlanner,
    fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "experiments/policy/check.json"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_policy_check_hidden import baseline_scores, count_actions
from policy_cases import planner_compounds, planner_controls
from policy_check_ami import distinct_teams, information_acts, read_channel
from policy_check_hidden import FrozenCache, audit_index, checked_blocks, exposure
from policy_check_projection import folds, match_false, solve
from policy_icsi import ID


@pytest.fixture
def planner():
    return HiddenCheckPlanner(
        CheckPlanner.from_file(BASELINE),
        EndProjection([40, 0], 0, 0),
        EndProjection([0, 40], 0, 1),
    )


def speech():
    x = np.zeros((23, 42), np.float32)
    x[:, 33] = np.linspace(-0.25, 0.25, len(x))
    x[:, [36, 37, 41]] = 1
    return x


def test_same_words_and_changing_hidden_steps_select_the_private_hint(planner):
    h = np.tile([1, -1], (5, 1)).astype(np.float32)
    high = planner.plan("okay", torch.from_numpy(h)[None], evidence="good")
    chunks = [torch.from_numpy(x)[None] for x in (h[:3], h[3:4], h[4:])]
    assert planner.plan("okay", chunks, evidence="good") == high
    assert planner.plan("okay", chunks, frames=speech(), evidence="good").action == "plain"
    low = planner.plan("okay", -h, evidence="good")
    assert high.action == "answer_check" and not high.direct_reply
    assert low.action == "plain" and low.rendered_text == "okay"
    assert planner.plan("okay", -h, frames=speech(), evidence="good") == high
    assert planner.plan("okay", h, frames=speech(), evidence="good") == low
    assert planner.plan("okay?", h, evidence="good").action == "plain"


def test_no_evidence_or_incomplete_endpoint_falls_back_to_text(planner):
    h = np.tile([1.0, 1.0], (5, 1))
    for text in ("okay", "what", "fine", "what was that", "is that so"):
        reference = planner.base.plan(text, mode="text")
        for bad in (None, [], h[:1], np.zeros_like(h), np.full_like(h, np.nan)):
            assert planner.plan(text, bad, evidence="good") == reference
        for quality in ("weak", "noisy", "missing"):
            assert planner.plan(text, h, frames=speech(), evidence=quality) == reference
        assert planner.plan(text, h) == reference
        assert planner.plan(text, h, mode="text", evidence="good") == reference
        assert planner.plan(text, h, frames=np.zeros_like(speech()), evidence="good") == reference
    with pytest.raises(ValueError, match="endpoints"):
        planner.plan("okay", h[:-1], frames=speech(), evidence="good")
    with pytest.raises(ValueError, match="one stream"):
        planner.plan("okay", np.ones((2, 2, 2)), evidence="good")
    with pytest.raises(ValueError):
        planner.plan("okay", h, mode="unknown")


def test_conflicts_keep_every_protected_action_and_direct_answer(planner):
    for case in [*planner_controls(), *planner_compounds()]:
        history = [message for _, message in case.history]
        expected = planner.base.plan(case.text, history=history, mode="none")
        for sign in (-1, 1):
            h = np.full((5, 2), sign)
            for x in (None, speech()):
                plan = planner.plan(case.text, h, frames=x, history=history, evidence="good")
                assert plan == expected, case.example_id


def test_projection_is_bound_to_its_lexical_model_and_encoder(tmp_path):
    encoder = tmp_path / "encoder"
    encoder.write_bytes(b"frozen")
    path = tmp_path / "head.json"
    details = {
        "baseline_sha256": fingerprint(BASELINE),
        "encoder_sha256": fingerprint(encoder),
        "standalone": {"direction": [1, 0], "bias": 0, "contour_weight": 0},
        "combined": {"direction": [0, 1], "bias": 0, "contour_weight": 0.9},
        "oof": {"lower_budget": {"standalone": {"offset": -1}, "combined": {"offset": -2}}},
    }
    path.write_text(json.dumps(details))
    model = HiddenCheckPlanner.from_file(path, encoder=encoder, baseline=BASELINE)
    assert model.acoustic_delta(np.ones((2, 2))) == 1
    strict = HiddenCheckPlanner.from_file(path, encoder=encoder, baseline=BASELINE, conservative=True)
    assert strict.acoustic_delta(np.ones((2, 2))) == 0
    assert strict.combined.bias == -2
    assert strict.acoustic_delta(None) == 0
    with pytest.raises(ValueError, match="lexical"):
        HiddenCheckPlanner.from_file(path, encoder=encoder, baseline=path)
    encoder.write_bytes(b"updated")
    with pytest.raises(ValueError, match="encoder"):
        HiddenCheckPlanner.from_file(path, encoder=encoder, baseline=BASELINE)
    with pytest.raises(ValueError):
        EndProjection([1, np.inf], 0, 1)


def test_cache_ignores_partial_ticks_and_padding_and_reuses_only_identical_prefixes(tmp_path):
    model = StreamingAffect(EncoderConfig(width=16, layers=2)).eval().requires_grad_(False)
    cache = FrozenCache.__new__(FrozenCache)
    cache.info, cache.cache, cache.model = {"width": 16}, tmp_path, model
    a, b = speech(), np.vstack([speech(), speech()])
    first, second = cache.steps([a, b])
    with torch.inference_mode():
        expected, state = model.encode(torch.from_numpy(a[:12])[None])
        tail, _ = model.encode(torch.from_numpy(a[12:20])[None], state)
    assert first.shape == (5, 16) and second.shape == (11, 16)
    np.testing.assert_allclose(first, torch.cat((expected, tail), dim=1)[0].numpy(), atol=2e-6)
    np.testing.assert_allclose(first, second[:5], atol=2e-6)
    with patch.object(model, "encode", wraps=model.encode) as call:
        a[20:] += 9
        np.testing.assert_array_equal(cache.steps([a, b])[0], first)
        call.assert_not_called()
        a[19] += 1
        assert not np.array_equal(cache.steps([a, b])[0][-1], first[-1])
        call.assert_called_once()
    with pytest.raises(ValueError, match="complete"):
        checked_blocks([a[:3]])


def test_training_inventory_distinguishes_held_recordings_and_held_people():
    train = {"meeting": "A", "source": "ami", "split": "train", "speakers": {"A": "id"}, "team": 1}
    index = {"records": {"A.Mix-Headset": {"source": "ami", "sha256": "original"}}}
    assert audit_index(index, [train]) == [train]
    with pytest.raises(ValueError, match="Unapproved"):
        audit_index(index, [train | {"split": "test"}])
    shared = train | {"meeting": "B", "team": 2}
    other = train | {"meeting": "C", "team": 2, "speakers": ["another"]}
    sbc = train | {"meeting": "D", "team": 3, "speakers": ["id"], "source": "sbc"}
    assert exposure([train, shared, other, sbc], [train]) == {
        "A": "recording",
        "B": "speaker_only",
        "C": "unseen",
        "D": "unseen",
    }
    assert distinct_teams([shared, other, sbc], [train]) == [sbc]
    with pytest.raises(ValueError, match="training"):
        list(folds([{"split": "validation"}], {}))


def test_ami_marker_is_a_target_only_and_bad_timing_drops_the_whole_sentence():
    from collections import Counter

    def word(text, start, end, key):
        node = Element("w", {"starttime": str(start), "endtime": str(end), ID: key})
        node.text = text
        if text in (".", "?"):
            node.set("punc", "true")
        return node

    speech = word("okay", 0, 0.3, "w")
    bad = word("cut", 1.0, 0.9, "bad")
    nodes = [speech, word("?", 0, 0, "a"), bad, speech, word(".", 0, 0, "b"), speech, word(".", 0, 0, "c")]
    counts = Counter()
    rows, _ = read_channel(nodes, "person", {}, counts)
    assert rows == [("a", 0, 0.3, "okay", 1), ("c", 0, 0.3, "okay", 0)]
    assert counts == {"invalid_sentences": 1, "invalid_times": 1}


def test_fixed_offset_fit_only_learns_remaining_error():
    x = np.tile([[-1, 5], [1, 5]], (16, 1))
    y = np.tile([0, 1], 16)
    raw, bias = solve(x, y, 0.0, 1)
    corrected, _ = solve(x, y, (2 * y - 1) * 3.0, 1)
    assert 0 < corrected[0] < raw[0]
    assert raw[1] == 0 and bias == pytest.approx(0)


def test_dialogue_act_function_is_independent_of_final_punctuation():
    from collections import Counter
    from xml.etree.ElementTree import SubElement

    speech = Element("w", {ID: "w", "starttime": "0", "endtime": "0.5"})
    speech.text = "really"
    marker = Element("w", {ID: "m", "punc": "true"})
    marker.text = "?"
    acts = []
    for number in (4, 5, 8):
        act = Element("dact", {ID: f"act{number}"})
        SubElement(act, "pointer", role="da-aspect", href=f"da-types.xml#id(ami_da_{number})")
        SubElement(act, "child", href="words.xml#id(w)..id(m)")
        acts.append(act)
    assert list(information_acts([speech, marker], acts, Counter())) == [
        ("act4", 0, 0.5, "really", 0),
        ("act5", 0, 0.5, "really", 1),
    ]


def test_conservative_cutoff_counts_fixed_lexical_errors_and_handles_ties():
    y = np.array([0, 0, 0, 0, 1])
    words = np.array([1.0, -1.0, -1.0, -1.0, -1.0])
    delta = np.array([0.0, 2.0, 2.0, 4.0, 3.0])
    usable = np.array([False, True, True, True, True])
    result = match_false(y, words, delta, usable, 0.0, 2)
    assert result["false_hints"] == 2 and result["true_hints"] == 1
    assert result["offset"] < -1
    with pytest.raises(ValueError, match="lexical fallback"):
        match_false(y, words, delta, usable, 0.0, 0)


def test_asr_counts_blank_and_already_marked_words_without_turning_them_into_hints(monkeypatch):
    monkeypatch.chdir(ROOT)
    rows = [{"voice": {}, "text": t} for t in ("", "okay", "okay?", "please hold")]
    spec = {"selected": "a", "trials": {"a": {"lower_budget": {"contour": {"offset": -1.0}}}}}
    active = np.array([False, True, False, False])
    threshold, _, _, values = baseline_scores(rows, active, "sbc", spec)
    for scores in values.values():
        assert scores[0] < threshold < scores[2] and scores[3] < threshold
        assert scores[1] == values["text"][1]
    with pytest.raises(ValueError, match="bypass"):
        baseline_scores(rows, ~active, "sbc", spec)
    assert count_actions(
        np.array([0, 1, 0, 1]), np.array([False, True, True, False]), np.array([True, False, False, True])
    ) == {
        "changed": 4,
        "positive_added": 1,
        "negative_added": 1,
        "positive_removed": 1,
        "negative_removed": 1,
    }
