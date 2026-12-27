from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import v6_turn_parity as study
from scripts import v6_turn_parity_infer as run


def example(n=9):
    return {
        "keys": np.array([f"{i:064x}" for i in range(n)]),
        "offline": np.full((n, 64), 7, np.uint8),
        "stream": np.full((n, 64), 5, np.uint8),
        "translate": np.arange(n) % 2 == 0,
    }


def responses(n):
    return {
        "native": np.arange(n * 2).reshape(n, 2).astype("i4"),
        "scores": np.zeros((n, 2, len(run.ps.LABELS)), np.float32),
    }


def test_pairs_remain_interleaved_in_equal_length_batches(monkeypatch):
    data = example(21)
    prefix = SimpleNamespace(bridge=object())
    texts = ["k" * (i % 3 + 2) for i in range(21)]

    def prep(vocab, prefix, packet, text, mode, control):
        assert control == "audio" and mode == "translate"
        return torch.ones((1, len(text)), dtype=torch.long), {
            "slots": torch.full((1, 8, 8), packet[0], dtype=torch.uint8),
            "zero": False,
            "bridge": prefix.bridge,
        }

    monkeypatch.setattr(run.call, "prepare", prep)
    seen = []
    for rows, tokens, values in run.batches("translation", data, texts, None, prefix):
        assert len(tokens) == len(values) == 2 * len(rows) <= study.INFERENCE["batch_max"]
        assert all(len(texts[i]) == tokens.size(1) for i in rows)
        assert values[:, 0, 0].tolist() == [7, 5] * len(rows)
        seen.extend(rows)
    assert sorted(seen) == list(range(0, 21, 2))
    assert len(seen) == len(set(seen))


def test_interleaving_must_not_change_the_prompt(monkeypatch):
    data = example(1)
    prefix = SimpleNamespace(bridge=object())

    def leaked(vocab, prefix, packet, text, mode, control):
        return torch.tensor([[packet[0]]]), {
            "slots": torch.zeros((1, 8, 8), dtype=torch.uint8),
            "zero": False,
            "bridge": prefix.bridge,
        }

    monkeypatch.setattr(run.call, "prepare", leaked)
    with pytest.raises(ValueError, match="prompt"):
        list(run.batches("intent", data, ["x"], None, prefix))


def test_predictions_must_be_bound_to_both_packets_and_the_frozen_parent(tmp_path):
    path = tmp_path / "abc.npz"
    keys = example(2)["keys"]
    with pytest.raises(FileNotFoundError):
        run.restore(path, keys, "a")
    run.publish(path, keys, "a", responses(2))
    assert np.array_equal(run.restore(path, keys, "a")["native"], responses(2)["native"])
    with pytest.raises(ValueError):
        run.restore(path, keys[::-1], "a")
    with pytest.raises(ValueError):
        run.restore(path, keys, "b")
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        run.restore(path, keys, "a")


def test_restoring_original_order_requires_exact_coverage_of_selected_rows():
    keys = example(5)["keys"]
    mask = np.array([True, False, True, False, True])
    blocks = [([2, 0], responses(2)), ([4], responses(1))]
    joined = run.align(keys, mask, blocks)
    assert joined["keys"].tolist() == keys[mask].tolist()
    assert joined["native"][:, 0].tolist() == [2, 0, 0]
    for error in [
        blocks[:1],
        blocks + blocks,
        [([0, 1], responses(2)), blocks[1]],
        [([0, 2, 4], responses(1))],
    ]:
        with pytest.raises(ValueError):
            run.align(keys, mask, error)


def test_incomplete_and_inconsistent_intent_are_invalid():
    data = example(3)
    pred = responses(3)
    run.validate("intent", pred, data["offline"], data["stream"], [])
    for bad in (
        {"native": -pred["native"]},
        {"scores": np.zeros((3, 1, 7))},
        {"scores": pred["scores"] + np.nan},
        {"reference": np.ones(3)},
    ):
        with pytest.raises(ValueError):
            run.validate("intent", pred | bad, data["offline"], data["stream"], [])
    with pytest.raises(ValueError, match="identical"):
        run.validate("intent", pred, data["offline"], data["offline"], [])


def test_length_includes_the_first_stop_and_the_entire_cap():
    data = example(2)
    out = np.full((2, 2, run.LIMIT), run.PAD, np.int32)
    out[0, :, :2] = [655, 7]
    out[1, :, :] = 42
    result = {"generated": out, "lengths": np.array([[2, 2], [run.LIMIT, run.LIMIT]])}
    run.validate("translation", result, data["offline"], data["offline"], [7, 8])
    for pos, token in ((0, 7), (1, 21), (2, 46)):
        altered = out.copy()
        altered[0, 0, pos] = token
        with pytest.raises(ValueError):
            run.validate(
                "translation",
                result | {"generated": altered},
                data["offline"],
                data["stream"],
                [7, 8],
            )
