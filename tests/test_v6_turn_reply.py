from unittest.mock import Mock

import pytest
import torch

from scripts import v6_turn_reply as call


def test_native_token_outside_choices_is_preserved(monkeypatch):
    scores = torch.tensor([[0.0, 9.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    model = Mock()
    decide = Mock(return_value=(scores, torch.tensor([7])))
    monkeypatch.setattr(call.qa, "decide", decide)
    features = {"bridge": None, "slots": None, "zero": False}
    tokens = torch.tensor([[22]])
    response = call.classify(model, tokens, features)
    assert response == {"native_id": 7, "native": None, "constrained": "yn"}
    decide.assert_called_once_with(model, tokens, call.qd.CFG, None, None, False, native=True)
    decide.return_value = scores, torch.tensor([33])
    assert call.classify(model, tokens, features)["native"] == "yn"


@pytest.mark.parametrize("end, limited", [(37, False), (98, True)])
def test_free_generation_never_drops_a_limited_final_token(monkeypatch, end, limited):
    generate = Mock(return_value=(torch.tensor([[8, end, 0]]), torch.tensor([2])))
    monkeypatch.setattr(call, "greedy_tokens", generate)
    vocab = Mock()
    vocab.decode.return_value = "Here"
    features = {"bridge": None, "slots": None, "zero": False}
    text = call.translate(None, torch.tensor([[3]]), features, vocab, [37, 41])
    assert text == {"text": "Here", "limited": limited, "generated_count": 2}
    vocab.decode.assert_called_once_with(
        [8, 98] if limited else [8], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    assert generate.call_args.kwargs == features


def test_local_snapshot_is_bound_to_model_and_tokenizer(tmp_path):
    folder = tmp_path / call.qd.CFG["revision"]
    folder.mkdir()
    data = {"config.json": b"a", "model.safetensors.index.json": b"b", "model.bin": b"c"}
    for name, value in data.items():
        (folder / name).write_bytes(value)
    hashes = {k: call.ps.digest(folder / k) for k in data}
    call.verify(folder, hashes)
    with pytest.raises(ValueError):
        call.verify(tmp_path, hashes)
    for name, value in data.items():
        (folder / name).write_bytes(b"!")
        with pytest.raises(ValueError):
            call.verify(folder, hashes)
        (folder / name).write_bytes(value)


def test_ambiguous_speaker_or_uncalibrated_readout_never_loads_weights(tmp_path):
    model = tmp_path / "FEMALE_pq.pt"
    model.write_bytes(b"test")
    key = {
        "inputs": "x",
        "outputs": {model.name: call.ps.digest(model)},
        "studies": {"FEMALE_pq": {"arm": "pq", "source": "FEMALE", "target": "MALE"}},
    }
    assert call.artifact("FEMALE", "x", tmp_path, key) == model
    with pytest.raises(ValueError):
        call.artifact("FEMALE", "changed", tmp_path, key)
    key["studies"]["FEMALE_pq"]["source"] = "MALE"
    with pytest.raises(ValueError):
        call.artifact("FEMALE", "x", tmp_path, key)
