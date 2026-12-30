from itertools import product

import numpy as np
import pytest

from scripts import run_v6_scope_router as job
from scripts import v6_scope_router_evaluation as score
from scripts import v6_scope_router_tables as packets


def fixture():
    grid = np.random.default_rng(714).permutation(960).reshape(8, 20, 2, 3)
    targets = np.empty(grid.shape, dtype=np.int8)
    shortcut = np.empty_like(targets)
    for i, (which, neutral, fixed, _) in enumerate(product(range(2), repeat=4)):
        targets[:, i, which] = [neutral, 1 - neutral, neutral]
        targets[:, i, 1 - which] = fixed
        shortcut[:, i] = fixed
    for i, (_, once) in enumerate(product(range(2), repeat=2), 16):
        shortcut[:, i] = targets[:, i] = once
    valid = np.ones((960, 2), dtype=bool)
    return (grid, targets, valid), shortcut


def margins(grid, events):
    values = np.zeros(960, np.float32)
    values[grid] = events * 2 - 1
    return values


def test_cluster_units_and_fixed_override_shortcut():
    axes, shortcut = fixture()
    grid, target, _ = axes
    full, perfect = score._one(margins(grid, target), *axes)
    fixed, ignored = score._one(margins(grid, shortcut), *axes)
    assert full["oracle"]["all"]["wins"] == 640
    assert fixed["oracle"]["all"]["wins"] == 512
    assert fixed["oracle"]["agreement"]["wins"] == 64
    assert fixed["oracle"]["conflict_rows"] == {"n": 256, "wins": 128, "rate": 0.5}
    assert fixed["oracle"]["exception"]["wins"] == 128
    for key, width in score.METRICS.items():
        assert perfect[key].tolist() == [width] * 8
        assert not ignored[key].any()
    paired = score.estimate(perfect, score.draws(), ignored)
    for part in paired.values():
        assert part["wins"] == 8 and part["delta"] == part["low"] == part["high"] == 1


@pytest.mark.parametrize("cue,boards", [(0, 64), (1, 63)])
def test_one_agreement_or_conflict_miss_breaks_the_whole_eight(cue, boards):
    axes, _ = fixture()
    grid, target, valid = axes
    row = grid[4, 0, 1, cue]
    valid[row, target[4, 0, 1, cue]] = False
    result, counts = score._one(margins(grid, target), *axes)
    assert result["invalid"] == 1
    assert counts["joint8"].tolist() == [8, 8, 8, 8, 7, 8, 8, 8]
    assert counts["strict4"].sum() == 127 and counts["checkerboard"].sum() == boards
    assert result["oracle"]["all"]["n"] == 640


def test_controls_change_only_the_registered_coordinate_and_never_use_targets():
    axes, _ = fixture()
    grid, _, _ = axes
    table = {
        "ids": np.zeros((960, 1), np.int64),
        "sentences": np.full((960, 5, 1), -1, np.int64),
        "request": np.zeros((960, 1), np.int64), "cue": np.zeros(960, np.int64),
    }
    table["sentences"][grid, 0, 0] = np.arange(160).reshape(8, 20, 1, 1)
    table["request"][grid, 0] = np.arange(2)[:, None]
    table["cue"][grid] = np.arange(3)
    lookup = packets.controls(table)
    assert np.array_equal(lookup["word_swap"][grid], grid[:, :, ::-1])
    assert np.array_equal(lookup["cue_swap"][grid], grid[..., [1, 0, 2]])
    assert np.array_equal(lookup["neutral"][grid], grid[..., [0, 0, 0]])
    assert np.array_equal(lookup["no_tag"][grid], grid[..., [2, 2, 2]])
    table["request"][grid[1, 0, 1, 2]] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        packets.controls(table)


def test_cluster_bootstrap_resamples_pairs_and_not_examples_or_seeds():
    samples = score.draws()
    assert samples.shape == (10000, 8) and np.array_equal(samples, score.draws())
    top = {k: np.array([v] * 4 + [0] * 4) for k, v in score.METRICS.items()}
    control = {k: np.array([0] * 4 + [v] * 4) for k, v in score.METRICS.items()}
    contrast = score.estimate(top, samples, control)
    expected = np.percentile(2 * (samples < 4).mean(1) - 1, [2.5, 97.5])
    for part in contrast.values():
        assert part["wins"] == part["losses"] == 4 and part["ties"] == 0
        assert part["delta"] == 0 and [part["low"], part["high"]] == expected.tolist()
    with pytest.raises(ValueError, match="support"):
        score.estimate(top | {"joint8": np.zeros(7)}, samples)


def test_support_claim_is_separate_from_general_transfer_and_requires_all_metrics():
    axes, shortcut = fixture()
    grid, target, _ = axes
    samples = score.draws()
    perfect = np.tile(margins(grid, target), (3, 1))
    full, correct = score.arm(perfect, axes, samples)
    _, ignored = score._one(margins(grid, shortcut), *axes)
    strong = score.estimate(correct, samples, ignored)
    equal = score.estimate(correct, samples, correct)
    arms = {"routed": full}
    comparators = {
        k: strong for k in (*job.p48.ARMS, *packets.CONTROL, *job.INTERVENTIONS, "no_query", "polarity")
    }
    copy = {"surfaces": 1920, "valid": 1920}
    tied = score._decision(arms, comparators | {"outcome": equal}, copy)
    assert tied["passed"] and not tied["supervision_effect"]
    one = score._decision(arms, comparators | {"outcome": strong | {"joint8": equal["joint8"]}}, copy)
    assert one["passed"] and not one["supervision_effect"]
    full["per_seed"]["strict4"][-1] = 63
    failed = score._decision(arms, comparators | {"outcome": strong}, copy)
    assert not failed["passed"] and failed["supervision_effect"]


def test_diagnostic_support_is_scored_only_after_prediction(monkeypatch):
    grid = np.arange(12).reshape(1, 2, 2, 3)
    targets = np.zeros_like(grid)
    records = [((str(i // 6), "b", "z"), "q", i % 3) for i in range(12)]
    monkeypatch.setattr(packets, "read", lambda *_: {})
    monkeypatch.setattr(packets, "raw_rows", lambda _: iter(records))
    with pytest.raises(ValueError, match="duplicate"):
        score.evidence("fresh", {}, grid, targets)


def test_support_diagnostics_use_exact_held_flips_and_all_tagged_rows(monkeypatch):
    (grid, targets, _), _ = fixture()
    records = [None] * 960
    values = np.full((3, 960, 4), -2.0, np.float32)
    weights = np.zeros_like(values)
    for block, h, topic, cue in product(range(8), range(20), range(2), range(3)):
        index = grid[block, h, topic, cue]
        if h < 16:
            active, neutral, fixed, reverse = [(h >> pos) & 1 for pos in (3, 2, 1, 0)]
            parts = (f"vary-{active}-{neutral}", f"fixed-{1-active}-{fixed}")
            relevant = parts[int(active != topic)]
            if reverse:
                parts = parts[::-1]
        else:
            parts = (f"shared-{h // 2}", f"once-{h % 2}")
            relevant = parts[1]
        slots = (*parts, "other", f"first-{block}")
        records[index] = (slots, f"q{topic}", cue)
        slot = sorted(slots).index(relevant)
        weights[:, index, slot] = 1
        values[:, index, slot] = 1 if targets[block, h, topic, cue] else -1
    monkeypatch.setattr(packets, "read", lambda *_: {})
    monkeypatch.setattr(packets, "raw_rows", lambda _: iter(records))
    scores = {"weights": weights, "values": values, "routed": (weights * values).sum(-1)}
    result = score.evidence("fresh", scores, grid, targets)
    for mode, size in (("core", 512), ("exception", 128)):
        assert result[mode]["correct_support_value"] == [size] * 3
        assert result[mode]["top_correct"] == [size] * 3
        assert result[mode]["support_wrong_output_correct"] == [0] * 3
