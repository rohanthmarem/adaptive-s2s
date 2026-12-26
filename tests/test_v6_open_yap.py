from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_open_yap

    return v6_open_yap


def test_filter_contains_no_future_audio_across_partial_blocks(module):
    rng = np.random.default_rng(14)
    x = rng.standard_normal(1801).astype(np.float32)
    a = module.decimate([x[:351], x[351:1023], x[1023:]])
    changed = x.copy()
    changed[1008:] += 5
    b = module.decimate([changed])
    assert a.shape == b.shape == (601,)
    np.testing.assert_array_equal(a[:336], b[:336])
    assert not np.array_equal(a, b)
    with pytest.raises(ValueError):
        module.decimate([x[:350], x[350:]])


def test_pauses_are_causal_and_activity_excludes_silence(module):
    tracks = {"a": {"words": [{"word": "Uh,", "start": 0, "end": 0.16, "type": "word"},
                              {"word": "hmm", "start": 1.04, "end": 1.2, "type": "filler"}]},
              "b": {"words": [{"word": "yes.", "start": 0.56, "end": 1.12, "type": "word"}]}}
    target, rows = module.targets(tracks, 20)
    assert len(rows) == 1 and rows[0]["shift"] == 1 and rows[0]["stop"] == 5
    assert target[:, 0].nonzero()[0].tolist() == [0, 1]
    assert target[:, 3].nonzero()[0].tolist() == [13, 14]
    assert target[:, 2].nonzero()[0].tolist() == [1, 13, 14]
    assert target[13, 1] == 1 and target[14, 1] == 0 and target[2, 1] == -1
    with pytest.raises(ValueError):
        module.targets({"a": tracks["a"]}, 20)
    tracks["b"]["words"][0]["end"] = float("nan")
    with pytest.raises(ValueError):
        module.targets(tracks, 20)


def test_no_cross_corpus_tuning_and_consistent_shifted_control(module):
    from v6_open_yap_score import event_report

    y = np.zeros((3, 54, 4), np.int8)
    y[:, :, 1] = -1
    y[:, :8, 1] = 0
    y[:, 0, :] = 1
    p = np.zeros((3, 54, 3))
    p[:, 0] = 0.9
    result = event_report(y, p, np.arange(3))
    assert result["typed_filler"]["ap"] == result["filled_pause"]["ap"] == 1
    assert result["overlap"]["ticks"] == 24
    assert result["typed_filler"]["shifted_ap"] < 0.03
    assert result["word_end"]["group_ap"] == {"0": 1, "1": 1, "2": 1}
    with pytest.raises(ValueError):
        event_report(y[:, :-1], p, np.arange(3))
