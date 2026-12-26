from pathlib import Path

import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_tone_balance

    return v6_tone_balance


def test_blending_preserves_id_geometry_and_prevents_incompatible_decoders(study):
    head = dict(encoder_sha="abc", vocabulary_sha="xyz", window=8, decoder_protocol="trial", lag=2,
                decoder=torch.eye(256, 8), weight=torch.ones(256, 20), bias=torch.zeros(256),
                values=torch.ones(256, 14))
    other = head | {"decoder": 5 * head["decoder"]}
    merged = study.blend(head, other, 0.25)
    torch.testing.assert_close(merged["decoder"], 2 * head["decoder"])
    assert merged["window"] == 8
    for mismatched in ({"weight": head["weight"] * 2}, {"encoder_sha": "xyz"},
                       {"vocabulary_sha": "abc"}, {"window": 4}, {"lag": 0}):
        with pytest.raises(ValueError):
            study.blend(head, other | mismatched, 0.125)
    with pytest.raises(ValueError):
        study.blend(head, other, float("nan"))
