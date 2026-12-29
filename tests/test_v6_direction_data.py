import numpy as np
import pytest
import torch

from scripts import v6_direction_data as data


def test_eight_locked_readers_and_unchanged_prior():
    assert data.protocol()["primary"] == "wf_gated"
    assert len(data.READERS) == 8
    assert len(set(data.PLAN["arms"])) == 15
    assert len(data.PLAN["cohort"]) == 3
    assert data.PLAN["cohort"]["train"]["pairs"] == 405


def test_correct_registration_only(monkeypatch):
    monkeypatch.setattr(data, "PRIMARY", "wf_raw")
    with pytest.raises(ValueError):
        data.protocol()


@pytest.mark.parametrize(
    "change", ["none", "earlier", "wrong_code", "negative", "repeat", "beyond", "type"]
)
def test_delivery_bank_uses_exact_cold_start_turn_order(change):
    rng = np.random.default_rng(92)
    logits = rng.normal(size=(3, 41, 8)).astype(np.float32)
    index = np.array([4, 15, 0, 23])
    codes = data.mapping.classify(logits)[index]
    if change == "none":
        chosen = data.project(logits, index, codes)
        torch.testing.assert_close(chosen, torch.from_numpy(logits[:, index]))
        return
    if change == "earlier":
        logits = logits[:2]
    elif change == "wrong_code":
        codes[0] += 1
    elif change == "negative":
        index[0] = -1
    elif change == "repeat":
        index[0] = index[1]
    elif change == "beyond":
        index[0] = 41
    elif change == "type":
        index = index.astype(float)
    with pytest.raises(ValueError):
        data.project(logits, index, codes)


def payload():
    rng = np.random.default_rng(1932)
    values = {k: rng.dirichlet(np.ones(5), 110).astype(np.float32) for k in [*data.READERS, "hard"]}
    values["hard"] = np.eye(5, dtype=np.float32)[values["hard"].argmax(1)]
    values.update(
        center=rng.normal(size=1024).astype(np.float32),
        axes=rng.normal(size=(4, 1024)).astype(np.float32),
    )
    return values


def test_no_voting_keys_speaker_names_pair_indices_or_choices_in_packet(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "VALUES", tmp_path / "p.npz")
    values = payload()
    for extra in ("votes", "target", "delivery", "speaker", "file", "pairs", "choices"):
        with pytest.raises(ValueError):
            data.inventory(values | {extra: np.zeros(110)}, True)
    assert not data.VALUES.exists()
    receipt = data.inventory(values, True)
    assert data.inventory(values, False) == receipt
    changed = payload()
    changed["wf_gated"] = changed["wf_gated"][::-1]
    with pytest.raises(ValueError):
        data.inventory(changed, False)


@pytest.mark.parametrize("k", ["axes", "wf_raw", "center", "hard"])
def test_reject_corrupted_bank_shapes_and_nonfinite_values(k, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "VALUES", tmp_path / "p.npz")
    values = payload()
    with pytest.raises(ValueError):
        data.inventory(values | {k: values[k][1:]}, True)
    with pytest.raises(ValueError):
        data.inventory(values | {k: values[k] * np.nan}, True)
    assert not data.VALUES.exists()
