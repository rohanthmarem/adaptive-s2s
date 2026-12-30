import copy

import numpy as np
import pytest
import torch
from test_v6_deep_voice_gpu import toy

from scripts import v6_perceived_voice_data as data
from scripts import v6_perceived_voice_gpu as gpu


def example():
    teacher, base, samples, _, packet = toy()
    cfg = data.protocol()["training"]
    cfg.update(epochs=2, batch=4, pair_batches=2)
    labels = packet["labels"]
    eye = np.eye(8, dtype=np.float32)
    packet["votes"] = 0.6 * eye[labels] + 0.4 * eye[(labels + 1) % packet["widths"]]
    packet["scramble"] = np.array([1, 2, 3, 4, 5, 8, 7, 9, 0, 6])
    return teacher, base, samples, cfg, packet


def test_vote_controls_never_change_visible_inventory():
    _, _, samples, cfg, packet = example()
    gpu.validate(samples, cfg, packet)
    targets = gpu.targets(packet)
    assert set(targets) == set(cfg["arms"])
    expected = packet["votes"]
    np.testing.assert_array_equal(targets["contrast"], expected)
    np.testing.assert_array_equal(targets["individual"], expected)
    np.testing.assert_array_equal(targets["assigned"], np.eye(8)[packet["labels"]])
    np.testing.assert_array_equal(targets["scrambled"], expected[packet["scramble"]])


@pytest.mark.parametrize(
    "bad",
    [
        "extra",
        "no_votes",
        "mass",
        "unused",
        "nan",
        "negative",
        "type",
        "match",
        "fixed",
        "domain",
        "dtype",
        "arms",
        "mix",
        "missing_mix",
        "order",
    ],
)
def test_corrupted_training_data_is_refused(bad):
    _, _, samples, cfg, packet = example()
    if bad == "extra":
        packet["file"] = packet["widths"]
    if bad == "no_votes":
        packet.pop("votes")
    if bad == "mass":
        packet["votes"][0] *= 0.9
    if bad == "unused":
        packet["votes"][0] = np.eye(8)[7]
    if bad == "nan":
        packet["votes"][0, 1] = np.nan
    if bad == "negative":
        packet["votes"][1] = [-0.1, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if bad == "type":
        packet["votes"] = packet["votes"].astype(np.float64)
    if bad == "match":
        packet["scramble"][1] = packet["scramble"][0]
    if bad == "fixed":
        packet["scramble"] = np.arange(len(samples))
    if bad == "domain":
        packet["scramble"][[2, 7]] = packet["scramble"][[7, 2]]
    if bad == "dtype":
        packet["scramble"] = packet["scramble"].astype(np.float32)
    if bad == "arms":
        cfg["arms"].reverse()
    if bad == "mix":
        cfg["loss"]["mix"]["individual"] = 0.35
    if bad == "missing_mix":
        del cfg["loss"]["mix"]["assigned"]
    if bad == "order":
        packet["order"][0, 0, 0] = packet["order"][0, 0, 1]
    with pytest.raises(ValueError):
        gpu.validate(samples, cfg, packet)


def test_joint_fit_and_reload_on_tiny_geometry(tmp_path):
    teacher, base, samples, cfg, packet = example()
    before = gpu.old.fingerprint(teacher.state_dict())
    original = copy.deepcopy(base)
    weights, runs = gpu.fit(teacher, base, samples, cfg, packet)
    assert gpu.old.fingerprint(teacher.state_dict()) == before
    assert all(torch.equal(t, base[k]) for k, t in original.items())
    assert not any(p.grad is not None for p in teacher.parameters())
    assert set(weights) == set(cfg["arms"]) == set(runs)
    for key in ("initial", "head_initial", "exposure"):
        assert len({r[key] for r in runs.values()}) == 1
    assert len({r["final"] for r in runs.values()}) == 4
    for name, r in runs.items():
        assert r["updates"] == 6 and r["examples"] == 20 and r["paired_groups"] == 8
        assert r["head"] == 2 * (16 * 2 + 16 * 8 + 8)
        assert r["parameters"] == sum(t.numel() for t in weights[name].values())
        assert r["final"] == gpu.old.fingerprint(weights[name])
        assert all(k.startswith(("blocks.2.", "blocks.3.")) for k in weights[name])
        np.testing.assert_allclose(
            r["loss"],
            np.array(r["matching"]) + 0.35 * np.array(r["supervised"]),
            rtol=1e-6,
        )
    proof = gpu.seal(tmp_path, teacher, base, samples, weights)
    assert set(proof) == set(weights)
    assert all(r["replay"] == "all_taps_equal" for r in proof.values())
    with pytest.raises(FileExistsError):
        gpu.seal(tmp_path, teacher, base, samples, weights)
    again, report = gpu.fit(teacher, base, samples, cfg, packet)
    assert report == runs
    assert all(
        torch.equal(q, again[k][name])
        for k, v in weights.items()
        for name, q in v.items()
    )
