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


def test_followup_uses_each_candidates_own_parent_and_all_fold_assignments(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_paper_repeat import paired_parents

    names = ["emotion2vec_base", "natural157_pretrained", "scale232_pretrained", "unit232_pretrained", "rel157_pretrained"]
    actors = np.repeat([1, 2, 3], 4)
    hits = np.ones((5, len(actors), len(names)), dtype=bool)
    hits[1:, :, 2] = False
    hits[0, :, 1] = False
    summary = paired_parents(names, hits, actors)
    assert summary["scale232_pretrained"]["all"]["delta_reference_wa"] == pytest.approx(-.8)
    assert summary["scale232_pretrained"]["additional"]["delta_reference_ci95"] == pytest.approx([-1, -1])
    assert summary["rel157_pretrained"]["all"]["delta_reference_wa"] == pytest.approx(.2)
    assert summary["rel157_pretrained"]["additional"]["delta_reference_wa"] == 0
    with pytest.raises(ValueError, match="matched"):
        paired_parents(names[:-2], hits[:, :, :-2], actors)
    with pytest.raises(ValueError, match="folds"):
        paired_parents(names, hits[:4], actors)


def test_bounded_encoder_readout_matches_materialized_actor_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_paper

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    with torch.random.fork_rng():
        torch.manual_seed(128)
        model = StreamingAffect(EncoderConfig(width=24, layers=1, dropout=0)).eval()
    monkeypatch.setattr(v6_paper, "load_model", lambda _: model)
    data = np.random.default_rng(19).normal(size=(120, 28, 42)).astype("float16")
    ids = np.arange(119, 9, -2)
    rows = [{"n_ticks": i % 6 + 1} for i in range(len(ids))]

    class Source:
        def __getitem__(self, selection):
            assert len(selection[0]) <= 48
            return data[selection]

    with torch.inference_mode():
        full = torch.from_numpy(data[ids, :24]).float()
        expected = torch.cat([model.encode(batch)[0].half() for batch in full.split(48)])
        actual, lengths, _ = v6_paper.causal_frames({}, rows, Source(), "cpu", ids)
    assert torch.equal(expected,actual)
    assert lengths.tolist() == [r["n_ticks"] for r in rows]
