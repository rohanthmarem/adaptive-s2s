from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def codec(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_discrete

    return v6_discrete


def test_quantized_event_stream_is_causal_and_decodable(codec):
    from adaptive_s2s.acoustic_tokens import EventVocabulary

    train = torch.randn((32, 54, 5), generator=torch.Generator().manual_seed(44))
    held = torch.randn((3, 54, 5), generator=torch.Generator().manual_seed(45))
    codebook = codec.fit_vocabulary(train)
    vocab = EventVocabulary(codebook)
    stream = vocab.encode(held.sigmoid())
    assert stream.shape == (3, 54) and stream.dtype == torch.uint8
    assert torch.equal(stream[:, :33], vocab.encode(held[:, :33].sigmoid()))
    decoded = vocab.decode(stream)
    assert decoded.shape == held.shape
    assert (decoded - held.sigmoid()).abs().mean() < 0.09
    assert torch.equal(decoded, EventVocabulary(codebook).decode(stream))
    with pytest.raises(ValueError):
        vocab.decode(torch.tensor([256]))
    with pytest.raises(ValueError):
        vocab.encode(torch.full((1, 5), float("nan")))
    with pytest.raises(ValueError):
        EventVocabulary({**codebook, "centers": codebook["centers"][:255]})


def test_fixed_width_uses_only_id_and_no_logits(codec):
    ids = torch.tensor([[[1, 0], [2, 2], [0, 1]]])
    x = codec.indicators(ids, 3)
    assert x.shape == (1, 3, 6)
    np.testing.assert_array_equal(x[0, 0].numpy(), [0, 1, 0, 1, 0, 0])
    assert (x.sum(-1) == 2).all()
    assert codec.statistics(ids[..., 0], 3)["used"] == 3
    with pytest.raises(ValueError):
        codec.indicators(ids, 2)


def test_full_byte_alphabet_accepts_boundary_codes(codec):
    ids = torch.tensor([[[0], [128], [255]]], dtype=torch.uint8)
    one_hot = codec.indicators(ids, 256)
    assert torch.equal(one_hot.argmax(-1), ids[..., 0].long())
    with pytest.raises(ValueError):
        codec.indicators(ids.long() + 1, 256)
    with pytest.raises(ValueError):
        codec.indicators(ids.float(), 256)


def test_event_scores_are_independent_of_hidden_channel_after_encoding(codec):
    from adaptive_s2s.acoustic_tokens import EventVocabulary

    training = torch.randn((18, 54, 5), generator=torch.Generator().manual_seed(22))
    scores = training.sigmoid()
    vocab = EventVocabulary(codec.fit_vocabulary(training))
    ids = vocab.encode(scores)
    decoded = vocab.decode(ids)
    scores.fill_(0)
    torch.testing.assert_close(vocab.decode(ids), decoded)


def test_indexed_readout_matches_linear_projection(codec):
    rng = torch.Generator().manual_seed(30)
    for channels in (1, 2):
        ids = torch.randint(12, (4, 54, channels), dtype=torch.uint8, generator=rng)
        head = {"weight": torch.randn(5, 12 * channels, generator=rng), "bias": torch.randn(5, generator=rng)}
        expected = codec.logits(head, codec.indicators(ids, 12))
        torch.testing.assert_close(codec.project(head, ids, 12), expected)


def test_bound_event_ids_skip_the_same_history_as_their_scores(codec):
    from adaptive_s2s.acoustic_tokens import LOCAL_EVENTS, AcousticUnits, LocalEvents

    units = AcousticUnits(torch.eye(4), torch.zeros(4), lag=2)
    data = {
        "encoder": "test", "lag": 2, "events": list(LOCAL_EVENTS), "burn_in": 8,
        "weight": torch.eye(5, 4), "bias": torch.zeros(5),
        "vocabulary": {"centers": torch.linspace(0, 1, 256).unsqueeze(1).expand(256, 5),
                       "values": torch.zeros(256, 5), "scale": torch.ones(5)},
    }
    units.events = LocalEvents(data, "test", units)
    assert "event_id" not in units.timeline(torch.zeros(3, 4), [])["tokens"][0]
    hidden = torch.zeros(18, 4)
    tokens = units.timeline(hidden, [])["tokens"]
    assert all("event_id" not in r for r in tokens[:8])
    assert [r["event_id"] for r in tokens[8:]] == [180] * 8


@pytest.mark.parametrize("streams", [1, 2])
def test_memory_bounded_categorical_fit_matches_dense_masked_training(codec, streams):
    rng = torch.Generator().manual_seed(77)
    ids = torch.randint(9, (21, 36, streams), generator=rng, dtype=torch.uint8)
    targets = torch.randint(0, 2, (21, 36, len(codec.EVENTS)), generator=rng)
    targets[:3, :9, :] = -1
    targets[5:, ::7, 0] = -1
    compact = codec.fit(ids, targets, epochs=3, categories=12)
    dense = codec.fit(codec.indicators(ids, 12), targets, epochs=3)
    for key in dense:
        torch.testing.assert_close(compact[key], dense[key], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        codec.project(compact, ids, 12),
        codec.project(dense, ids, 12),
        atol=2e-5,
        rtol=2e-5,
    )
    with pytest.raises(ValueError):
        codec.fit(ids, targets, epochs=1, categories=5)
