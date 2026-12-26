from pathlib import Path

import numpy as np
import pytest
import torch


def test_excludes_ravdess_tuned_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import require_independent

    path = tmp_path / "seen.json"
    path.write_text('{"training":{"exclude_ravdess":false}}')
    with pytest.raises(ValueError, match="never trained"):
        require_independent({"model": "seen"}, path)
    assert require_independent({"pretraining": {"unique_hours": 120.0}}, path) == "conversation_pretraining"


def test_frame_probe_ignores_padding_before_averaging(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import Readout

    torch.manual_seed(42)
    reader = Readout(4).eval()
    x = torch.randn(1, 3, 4)
    expected = reader.out(reader.up(x[:, :2]).relu().mean(1))
    x[:, -1] = 200
    torch.testing.assert_close(reader(x, torch.tensor([[0.5, 0.5, 0.0]])), expected)


def test_actor_folds_do_not_share_speakers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper import speaker_folds

    speakers = np.repeat(np.arange(24), 60)
    seen = []
    for split in speaker_folds(speakers, 20261226):
        groups = [set(speakers[ids]) for ids in split]
        assert list(map(len, groups)) == [18, 3, 3]
        assert len(set.union(*groups)) == 24
        seen.extend(split[2])
    assert sorted(seen) == list(range(len(speakers)))


def test_paper_comparison_resamples_the_same_actors_for_every_model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper_track import paired

    reference = [True, True, False, False]
    results = paired(np.stack([reference, reference, [True] * 4], axis=1), np.array([1, 1, 2, 2]))
    assert results[1]["delta_reference_ci95"] == [0, 0]
    assert results[2]["better_actors"] == 1
    assert results[2]["delta_reference_wa"] == 0.5


def test_repeated_folds_never_inflate_the_actor_sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper_repeat import aggregate

    actors = np.repeat(np.arange(3), 6)
    a = np.stack([actors == 0, actors != 1], axis=1)
    b = np.stack([actors == 1, actors == 0], axis=1)
    single = aggregate(np.array([a, b]), actors)
    many = aggregate(np.array([a, b] * 7), actors)
    assert single == many
    assert single[1]["better_actors"] == 2
    assert single[1]["delta_reference_wa"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        aggregate(np.array([a, b]), actors[:-1])
