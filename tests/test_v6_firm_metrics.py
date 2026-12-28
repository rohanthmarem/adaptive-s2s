import json

import numpy as np
import pytest

from scripts import v6_firm_metrics as metrics


def fixtures(n=8, repeats=2):
    parts = {"clips": [], "pairs": [], "choices": {}}
    for j in range(n):
        key = "unshared_" + str(j)
        options = ["Choice A for " + str(j), "Choice B for " + str(j)]
        parts["choices"][key] = options
        for i in range(repeats):
            pos = len(parts["clips"])
            for k, style in enumerate(metrics.ORDER[::-1]):
                parts["clips"].append(
                    {"script_id": key, "target_reply": options[(1 - k + j) % 2], "delivery": style}
                )
            parts["pairs"].append((pos + 1, pos))
    scores = np.array([[-4.0, -1.0], [-1.0, -4.0], [-1.0, -4.0], [-4.0, -1.0]])
    return parts, np.repeat(scores.reshape(2, 2, 2), repeats, 0).reshape(4 * repeats, 2)[
        np.arange(2 * n * repeats) % (4 * repeats)
    ]


def test_balanced_alternating_candidate_columns_and_pair_order():
    parts, scores = fixtures()
    pairs, first, groups = metrics.selection(parts)
    assert first[:4].tolist() == [0, 0, 1, 1]
    values = metrics.margin(scores, pairs, first)
    assert values.tolist() == [-3.0, 3.0] * 16
    block = metrics.summarize(values, np.zeros_like(values), pairs, groups)
    assert block["pairs"] == 16 and block["scripts"] == 8 and block["both"] == 16
    assert block["text_centered_both"] == 16 and block["individual"] == 32
    assert block["true_minus_foil"] == 3 and block["direction"] == 16
    assert block["reversed"] == block["ties"] == 0


def test_exact_signs_group_both_recording_slots():
    parts, s = fixtures()
    v = np.full_like(s, -1)
    x = dict.fromkeys(metrics.SPEC["comparators"], v) | {"wide": s, "flipped": s[:, ::-1]}
    result = metrics.comparison(parts, x, True)
    assert result["arms"]["flipped"]["reversed"] == 16
    assert result["arms"]["text"]["ties"] == 16
    assert result["arms"]["text"]["both"] == 0
    assert result["arms"]["text"]["individual_ties"] == 32
    assert result["contrasts"]["text"]["both"]["one_sided"] == 1 / 256
    assert result["contrasts"]["text"]["delta"] == 16
    assert "unshared_" not in json.dumps(result) and "Choice" not in json.dumps(result)
    with pytest.raises(ValueError):
        metrics.comparison(parts, x | {"text": s}, True)
    with pytest.raises(ValueError):
        metrics.comparison(parts, x, False)


def test_novel_response_conditioning_is_stricter_than_ordering():
    parts, scores = fixtures(2, 1)
    constant = np.tile([-1.0, -8.0], (4, 1))
    result = metrics.comparison(parts, {"audio": constant + scores, "text": constant}, False)
    audio = result["arms"]["audio"]
    assert audio["direction"] == 2 and audio["both"] == 0 and audio["text_centered_both"] == 2
    assert "contrasts" not in result


@pytest.mark.parametrize(
    "fault", ["same", "script", "missing", "indices", "order", "shape", "empty", "nan", "positive"]
)
def test_corruption_is_not_a_comparison(fault):
    parts, scores = fixtures(2, 1)
    if fault == "same":
        parts["clips"][0]["target_reply"] = parts["clips"][1]["target_reply"]
    if fault == "script":
        parts["clips"][0]["script_id"] = parts["clips"][-1]["script_id"]
    if fault == "missing":
        parts["pairs"].pop()
    if fault == "indices":
        parts["pairs"][0] = parts["pairs"][1]
    if fault == "order":
        parts["pairs"][0] = (0, 1)
    if fault == "shape":
        scores = scores.T
    if fault == "empty":
        scores = scores[:0]
    if fault == "nan":
        scores[1, 0] = np.nan
    if fault == "positive":
        scores[0, 0] = 0.25
    with pytest.raises(ValueError):
        metrics.comparison(parts, {"x": scores, "text": np.full((4, 2), -1.0)}, False)


def test_soft_and_hard_certainty_inputs_do_not_see_pairs_or_replies():
    cols = metrics.PROBES
    x = np.zeros((3, len(cols)))
    x[:, cols.index("wide")] = [-1.0, 1.0, 1.0]
    table = metrics.table_inputs(x)
    assert "requested" not in table and not any("requested" in k for k in table)
    assert len(table) == 13
    np.testing.assert_allclose(table["constant_half"], 0.5)
    assert table["wide_hard"].tolist() == [[0, 1], [1, 0], [1, 0]]
    np.testing.assert_allclose(table["wide_soft"][0], [0.11920292, 0.88079708])
    for k, v in metrics.table_inputs(x[[0]]).items():
        np.testing.assert_array_equal(v[0], table[k][0])
    with pytest.raises(ValueError):
        metrics.table_inputs(x[:, :-1])


def test_both_transcriptions_must_be_exact_for_the_sensitivity_check():
    parts, _ = fixtures(2, 1)
    x = np.zeros((4, len(metrics.PROBES)))
    x[:, metrics.PROBES.index("wide")] = [-2, 2, 2, -2]
    assert metrics.probe_report(x, parts)["arms"]["wide"]["reversed"] == 1
    exact = np.array([True, True, True, False])
    r = metrics.probe_report(x, parts, exact)["arms"]["wide"]
    assert r["pairs"] == 1 and r["direction"] == 1 and r["individual"] == 2
    assert metrics.probe_report(x, parts, ~exact) is None
    with pytest.raises(ValueError):
        metrics.probe_report(x, parts, exact.astype(float))


def test_joint_screen_requires_validation_and_every_comparator():
    entry = {key: {"both": 5} for key in metrics.SPEC["comparators"]}
    entry["wide"] = {"both": 8, "reversed": 1}
    source = {"wide": {"direction": 2}}
    check = metrics.reply_screen(entry, source, True)
    assert check["passed"] and not check["promotion"]
    for change in [
        {"small": {"both": 6}},
        {"wide": {"both": 12, "reversed": 2}},
        {"wide": {"both": 7, "reversed": 0}},
    ]:
        assert not metrics.reply_screen(entry | change, source, True)["passed"]
    assert not metrics.reply_screen(entry, source, False)["passed"]
    assert not metrics.reply_screen(entry, {"wide": {"direction": 1}}, True)["passed"]


def test_one_clip_prompt_uses_only_the_declared_condition():
    import torch

    from scripts import v6_firm_reply as capture

    pad = capture.PAD
    fields = {
        "text": np.array([[14, 15, pad]]),
        "audio": np.array([[11, 12, 13]]),
        "fixed_audio": np.array([[9, 10, pad]]),
        "small": np.ones((1, 1, 12)),
        "wide": np.zeros((1, 1, 20)),
        "candidates": np.array([[[21, 23], [22, 23]]]),
    }
    draws = np.zeros((1, len(metrics.PROBES)))
    draws[0, metrics.PROBES.index("wide")] = 1.0
    cases = capture.routes(fields, draws)
    assert set(metrics.SPEC["comparators"]) <= cases.keys()
    assert set(metrics.SPEC["core"]) <= cases.keys()
    assert metrics.SPEC["secondary"] in cases
    assert not any("requested" in k for k in cases)
    for arm in ["codebook", "codebook_shuffled"]:
        net, token, weights = cases[arm + "_wide_soft"]
        assert net == arm and token == "fixed_audio"
        np.testing.assert_allclose(weights[0], [0.88079708, 0.11920292])
    assert cases["small_clock"][0:2] == ("small_clock", "audio")
    assert not cases["small_clock"][2][..., :-4].any()
    assert cases["small_clock"][2][..., -4:].all() and fields["small"].all()
    assert cases["text"] == (None, "text", None)
    assert cases["unmodified_wide_crema"][0] == "unmodified_wide_crema"
    assert torch.equal(capture.trim(fields["text"][0]), torch.tensor([[14, 15]]))
    with pytest.raises(ValueError):
        capture.trim(np.array([1, pad, 2]))
    with pytest.raises(ValueError):
        capture.trim(np.array([pad, pad]))


def test_requested_reference_is_a_separate_oracle():
    from scripts import v6_firm_reply as capture

    parts, _ = fixtures(2, 1)
    result = capture.requested(parts)
    assert set(result) == {"codebook_requested", "codebook_shuffled_requested"}
    for (_, key, posterior) in result.values():
        assert key == "fixed_audio"
        assert posterior.tolist() == [[0, 1], [1, 0], [0, 1], [1, 0]]
    parts["clips"][1]["delivery"] = "other"
    with pytest.raises(ValueError):
        capture.requested(parts)


def test_every_answer_and_failure_counts_without_leaking_utterance_identifiers():
    from scripts import v6_firm_evaluate as review

    result = {}
    blind = {}
    reference = {}
    for view in review.playback.VIEWS:
        if view == "override":
            parts = {"clips": [{"delivery": "tentative"}] * 6, "pairs": []}
            scores = np.full((6, 1), -1.0)
        elif view == "val":
            parts, scores = fixtures(2, 1)
        else:
            parts, scores = fixtures()
        n = len(scores)
        h = np.zeros((n, len(metrics.PROBES)))
        h[:, metrics.PROBES.index("wide")] = (
            1 if view == "override" else np.tile([-1.0, 1.0], n // 2)
        )
        result[view] = (parts, {}, h)
        blind[view] = {k: np.full_like(scores, -1.0) for k in review.arm_set()}
        blind[view]["wide"] = scores.copy()
        reference[view] = {
            t + "_requested": np.full_like(scores, -1.0) for t in ("codebook", "codebook_shuffled")
        }
    mask = np.ones(58, bool)
    mask[49] = False
    test = review.evaluate(result, mask, blind, reference, True)
    assert test["gates"]["acoustic"] and test["gates"]["reply"]["passed"]
    assert test["tone"]["both_exact_val"]["arms"]["wide"]["pairs"] == 1
    assert test["replies"]["both_exact_val"]["wide"]["both"] == 1
    assert test["replies"]["override"]["nll"]["wide"] == 1.0
    assert test["replies"]["full"]["arms"]["wide"]["both"] == 16
    assert "Choice" not in json.dumps(test) and "unshared_" not in json.dumps(test)
    assert test["promotion"] is test["speaker_independent"] is False
    summary = review.evaluate(result, mask, blind, reference, False)
    assert not summary["gates"]["acoustic"] and not summary["gates"]["reply"]["passed"]
    assert review.sensitivity(result["val"][0], blind["val"], np.zeros(4, bool)) is None
    with pytest.raises(ValueError):
        review.evaluate(result, mask, blind, {}, True)
    with pytest.raises(ValueError):
        review.override_nll({"x": scores})
    reference["full"]["codebook_requested"][0, 0] = -3
    with pytest.raises(ValueError, match="likelihood"):
        review.evaluate(result, mask, blind, reference, True)
    blind["full"].pop("wide")
    with pytest.raises(ValueError):
        review.evaluate(result, mask, blind, reference, True)


def test_ledger_cannot_replace_a_failed_reservation_or_change_answer_order(tmp_path):
    from scripts import v6_firm_reply as capture

    calls = []

    def run(*args):
        calls.append(args)
        return np.array([-1.5, -0.23])

    job = (None, None, [1, 2], None)
    key = "id"
    sample = capture.trial(tmp_path, key, "digest", job, run)
    np.testing.assert_array_equal(sample, capture.trial(tmp_path, key, "digest", job, run))
    with pytest.raises(ValueError):
        capture.trial(tmp_path, key, "other", job, run)
    with pytest.raises(ValueError):
        capture.trial(tmp_path, "missing", "digest", job, None)
    file = tmp_path / "id.json"
    row = json.loads(file.read_text())
    row["scores"].reverse()
    file.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        capture.trial(tmp_path, key, "digest", job, run)
    file.unlink()
    with pytest.raises(ValueError):
        capture.trial(tmp_path, key, "digest", job, run)
    assert calls == [job]


def test_replay_seals_public_counts_and_private_identity_separately(tmp_path, monkeypatch):
    from scripts import v6_firm_reply as capture

    parts, scores = fixtures(2, 1)
    n = len(scores)
    fields = {
        "text": np.tile([12, capture.PAD], (n, 1)),
        "fixed_audio": np.tile([12, 1], (n, 1)),
        "audio": np.tile([13, 14], (n, 1)),
        "candidates": np.tile([[[12, 23], [15, 23]]], (n, 1, 1)),
        "small": np.ones((n, 2, 6)),
        "wide": np.ones((n, 2, 12)),
    }
    projections = np.zeros((n, len(metrics.PROBES)))
    outputs = {"val": (parts, fields, projections)}
    pack = outputs, "not-for-export", None, None, None
    sealed = tmp_path / "blind.json"
    monkeypatch.setattr(capture, "BLIND", sealed)
    monkeypatch.setattr(capture, "ROOT", tmp_path)
    monkeypatch.setattr(capture, "permissions", lambda oracle: {"oracle": oracle})
    monkeypatch.setattr(capture, "model_run", lambda *args: lambda *rest: np.array([-1.0, -2.0]))
    monkeypatch.setattr(capture.data.ps, "committed", capture.data.ps.digest)
    with pytest.raises(ValueError):
        capture.replay(pack, False, capture=True, seconds=0.0)
    capture.replay(pack, False, capture=True, seconds=10.0)
    assert not sealed.exists()
    capture.replay(pack, False, freeze=True)
    result = capture.replay(pack, False)
    assert "not-for-export" not in sealed.read_text()
    assert "unshared_" not in sealed.read_text()
    assert result["val"]["wide"].tolist() == [[-1.0, -2.0]] * 4
    with pytest.raises(ValueError):
        capture.replay(pack, False, capture=True, seconds=10.0)
    fields["wide"][1, 0, 1] = 0.01
    with pytest.raises(ValueError):
        capture.replay(pack, False)


def test_unique_columns_stay_aligned_to_script_in_an_unchanged_decision():
    parts, scores = fixtures(2, 1)
    fixed = np.tile([-1.0, -2.0], (4, 1))
    record = metrics.comparison(parts, {"wide": scores, "text": fixed}, False)
    assert record["arms"]["text"]["same_preference"] == 2
    assert record["arms"]["wide"]["same_preference"] == 0
