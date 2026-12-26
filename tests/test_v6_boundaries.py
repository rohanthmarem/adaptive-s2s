from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_boundaries

    return v6_boundaries


def words(*tuples):
    return [(a, b, "word", s, w) for a, b, s, w in tuples]


def test_which_person_speaks_next_only_changes_the_label(boundaries):
    prefix = words((0, 0.3, "a", "can"), (0.3, 0.51, "a", "we"), (0.58, 0.95, "a", "test"))
    hold = list(boundaries.cuts(prefix + words((1.52, 1.84, "a", "today")), 24))
    shift = list(boundaries.cuts(prefix + words((1.33, 1.72, "b", "okay")), 24))
    assert len(hold) == len(shift) == 1
    assert hold[0]["shift"] == 0 and shift[0]["shift"] == 1
    assert shift[0] == hold[0] | {"shift": 1}
    assert hold[0]["prefix"] == ["can", "we", "test"]
    assert hold[0]["stop"] == 15
    assert hold[0]["word_stop"] == 12
    x = np.ones((96, 42), np.float32)
    x[60:] = np.nan
    sample = boundaries.window(x, hold[0])
    assert sample.shape == (60, 42) and np.isfinite(sample).all()


def test_exclude_short_gaps_laughter_and_overlap_on_both_sides(boundaries):
    prefix = words((0.0, 0.2, "a", "we"), (0.21, 0.66, "a", "know"))
    future = words((1.2, 1.6, "b", "yes"))
    for events in [
        prefix + words((0.91, 1.2, "a", "well")),
        prefix + [(1.3, 1.6, "laugh", "a", "")],
        words((0, 0.6, "b", "oops")) + prefix + future,
        prefix + future + words((1.25, 1.66, "a", "no")),
        prefix + words((3.02, 3.52, "a", "late")),
    ]:
        assert not list(boundaries.cuts(sorted(events), 64))


def test_delayed_word_masks_stop_before_new_audio(boundaries):
    mask = boundaries.masks(
        [{"word_start": 10, "word_stop": 13, "stop": 16}, {"word_start": 50, "word_stop": 51, "stop": 54}], 2
    )
    assert mask.shape == (2, boundaries.TICKS)
    assert np.flatnonzero(mask[0]).tolist() == [12, 13, 14]
    assert np.flatnonzero(mask[1]).tolist() == [boundaries.TICKS - 2]
    with pytest.raises(ValueError):
        boundaries.masks([{"word_start": 1, "word_stop": 4, "stop": 5}], 2)


def test_reassignment_preserves_actual_last_word_and_changes_each_repeated_example(boundaries):
    from v6_pause_probe import swap

    words = np.array(["yes", "no", "yes", "okay", "okay", "yes"])
    order = swap(words)
    assert sorted(order) == list(range(len(order)))
    assert np.array_equal(words[order], words)
    assert np.flatnonzero(order == np.arange(len(order))).tolist() == [1]


def test_lexical_readout_receives_neither_outcome_nor_speaker(boundaries):
    from v6_pause_probe import evidence

    row = dict(prefix=["i", "think", "so"], word_start=8, word_stop=13, stop=15, speaker="p", shift=1)
    assert evidence(row) == evidence(row | {"speaker": "b", "shift": 0})


def test_train_only_normalization(boundaries):
    from v6_pause_probe import transform

    x = np.arange(42, dtype=float).reshape(14, 3)
    ref = transform(x, 10)
    x[10:] = 999
    np.testing.assert_allclose(transform(x, 10)[:10], ref[:10])


def test_shift_scores_have_pairwise_team_intervals(boundaries):
    from v6_pause_probe import contrast

    labels = np.tile([1, 0], 10)
    teams = np.repeat(["a", "b"], 10)
    stats = contrast(labels, labels, 1 - labels, teams)
    assert stats["delta_team"] == 1
    assert stats["ci95"] == [1, 1]


def test_layer_probe_reads_intermediate_ticks_without_altering_top_layer(boundaries):
    import torch
    from v6_pause_probe import probe_layers

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    model = StreamingAffect(EncoderConfig(width=32, layers=4)).eval()
    x = torch.randn(2, 16, 42)
    valid = torch.ones(2, 4, dtype=torch.bool)
    expected = model.encode(x)[0]
    with pytest.raises(ValueError):
        probe_layers(model, x, valid, [2, 4])
    y, layers = probe_layers(model, x, valid, [1, 3])
    torch.testing.assert_close(y, expected)
    assert layers.keys() == {"layer1", "layer3"}
    assert not torch.allclose(layers["layer1"], layers["layer3"])
