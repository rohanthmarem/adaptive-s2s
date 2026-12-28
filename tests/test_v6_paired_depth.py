import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_paired_depth_data as metadata
from scripts import v6_paired_depth_gpu as trial


def spec():
    plan = json.loads(Path("experiments/encoder_v6/paired_depth_plan.json").read_text())
    plan["train"].update(epochs=2, batch_size=6, body_rate=0.0002, head_rate=0.0005, seeds=[147])
    plan["basis"].update(width=32, heads=4, layers=3)
    return plan


def fixture():
    rng = np.random.default_rng(17)
    n = 54
    train = np.arange(n) < 36
    codes = np.tile(np.repeat([6, 7, 8], 6), 3)
    frames = rng.integers(-64, 65, (n * 20, 42), dtype=np.int8)
    groups = np.where(train, np.arange(n) // 3, -1)
    torch.manual_seed(157)
    parent = StreamingAffect(
        EncoderConfig(width=32, heads=4, layers=3, pool_width=32, dropout=0.1)
    ).eval()
    with torch.no_grad():
        _, raw, _ = parent(
            torch.from_numpy(frames).view(n, 20, 42) / 31.75, torch.ones(n, 5, dtype=torch.bool)
        )
    votes = (raw * 1.7).softmax(-1).numpy()
    votes[codes == 7, 4] += votes[codes == 7, 6]
    votes[codes == 7, 6] = 0
    y = np.arange(n) % 6
    bank = {
        "ticks": np.full(n, 5, dtype=int),
        "frames": frames,
        "votes": votes,
        "y": y,
        "train": train,
        "classes": codes,
    }
    return {"weights": parent.state_dict(), "config": asdict(parent.cfg)}, bank, groups


def test_english_speaker_statement_not_emotion_or_take_defines_groups():
    a, b = map(metadata.utterance, ("cremad_1012_DFA_HAP_XY", "cremad_1012_DFA_FEA_HI"))
    assert a == b and a != metadata.utterance("cremad_1012_ITS_HAP_XY")
    c, d = map(
        metadata.utterance,
        ("ravdess_a24_surprised_normal_s1_r2", "ravdess_a24_neutral_strong_s1_r1"),
    )
    assert c == d and c != metadata.utterance("ravdess_a24_surprised_normal_s0_r2")
    assert c != metadata.utterance("ravdess_a01_neutral_strong_s1_r1")
    assert a != c
    for item in ["other_10_X", "cremad__DFA_X_Y", "ravdess_a01_HAP_XX_s2_r1"]:
        with pytest.raises(ValueError):
            metadata.utterance(item)


def test_no_speaker_names_sent_out_and_development_never_scores_pairs():
    keys = [
        ("x", "Adam", "every word"),
        ("x", "Adam", "every word"),
        ("y", "Adam", "every word"),
        ("y", "Ian", "all"),
    ]
    ids = metadata.number(keys, np.array([True, True, True, False]))
    assert list(ids) == [0, 0, 1, -1]
    for invalid in [np.array([True, False, True, False]), np.ones(3, dtype=bool), np.arange(4)]:
        with pytest.raises(ValueError):
            metadata.number(keys, invalid)


def test_depth_keeps_optimizer_rates_equal_for_preexisting_blocks():
    state, _bank, _groups = fixture()
    plan = spec()
    flat = trial.build(state, "flat", plan)
    tall = trial.build(state, "deep", plan)
    assert len(flat.layers) == 3 and len(tall.layers) == 6

    def rates(net):
        optim = trial.rates(net, plan)
        by_id = {id(p): g["lr"] for g in optim for p in g["params"]}
        assert len(by_id) == sum(len(g["params"]) for g in optim)
        return {k: by_id[id(p)] for k, p in net.named_parameters()}

    old = rates(flat)
    for k, v in rates(tall).items():
        if k.startswith("layers."):
            prefix, i, suffix = k.split(".", 2)
            k = f"{prefix}.{int(i) // 2}.{suffix}"
        assert v == old[k]
    with pytest.raises(ValueError):
        trial.build(state, "random", plan)
    plan["basis"]["heads"] = 2
    with pytest.raises(ValueError):
        trial.build(state, "flat", plan)


def test_real_training_grid_replays_selected_epoch_has_identical_controls(tmp_path):
    state, bank, groups = fixture()
    plan = spec()
    batch = trial.listener.Examples(bank, "mixed", "cpu")
    first = None
    others = {}
    for depth in ("flat", "deep"):
        for variant in ("plain", "paired"):
            snap, trace, raw = trial.fit(state, batch, groups, plan, depth, variant, 147)
            file = tmp_path / f"{depth}-{variant}.pt"
            torch.save(snap, file)
            restored = trial.listener.network(torch.load(file, weights_only=True))
            k = trace["selected"]
            assert k == np.argmin([r["loss"] for r in trace["grid"]])
            replay, _ = trial.listener.evaluate(restored, batch, plan)
            np.testing.assert_allclose(replay, raw[k], rtol=0, atol=1.0e-6)
            assert trace["steps"] == 12 and raw.shape == (3, 18, 2, 8)
            if first is None:
                first = (raw[0], trace["schedule"])
            np.testing.assert_allclose(first[0], raw[0], atol=1.0e-6)
            assert trace["schedule"] == first[1]
            assert trace["schedule"] == trial.audit(batch, groups, plan, 147)
            assert trace["parameters"] == sum(p.numel() for p in restored.parameters())
            assert not np.array_equal(raw[0], raw[-1])
            others[depth, variant] = raw[-1]
        assert not np.array_equal(others[depth, "plain"], others[depth, "paired"])


def test_unsupported_arm_never_runs():
    state, bank, groups = fixture()
    batch = trial.listener.Examples(bank, "mixed", "cpu")
    with pytest.raises(ValueError):
        trial.fit(state, batch, groups, spec(), "flat", "unexpected", 147)
