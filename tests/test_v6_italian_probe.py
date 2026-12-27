from pathlib import Path

import numpy as np
import pytest

from scripts import run_v6_italian_probe as study
from scripts import v6_italian_probe_gpu as worker


def test_pack_keeps_the_exact_frames_without_transmitting_test_targets_or_speakers():
    from scripts.v6_italian_score import Annotations

    actors = np.array(["a", "b", "c", "a", "b"])
    split = np.array(["train", "test", "dev", "train", "test"])
    y = np.array([3, 0, 1, 5, 4])
    a = Annotations(y, np.eye(7)[y], actors, split)
    safe = study.authorities(a)
    assert list(safe) == ["expressed", "distribution", "counts"]
    assert safe["counts"].tolist() == [2, 1, 2]
    assert safe["expressed"].tolist() == [3, 5, 1]
    assert safe["distribution"].shape == (3, 7)
    before = study.authorities(a)
    y[[1, 4]] = 6
    a.distribution[[1, 4]] = 1.0 / 7
    for key, v in study.authorities(a).items():
        np.testing.assert_array_equal(v, before[key])
    ticks = np.array([2, 1, 3, 2, 2])
    states = np.arange(30).reshape((10, 3)).astype(np.float16)
    x, n = study.pack(states, ticks, split)
    assert n.tolist() == [2, 2, 3, 1, 2]
    assert x[:, 0].tolist() == [0, 3, 18, 21, 9, 12, 15, 6, 24, 27]
    with pytest.raises(ValueError):
        study.pack(states[:-1], ticks, split)
    with pytest.raises(ValueError):
        study.pack(states, ticks, ["train"] * 5)
    actors[4] = "a"
    with pytest.raises(ValueError):
        study.authorities(a)


def test_duration_baseline_is_one_row_per_clip_and_causal_keeps_all_frames():
    raw = {
        "ticks": np.array([2, 1]),
        "frames": np.ones((12, 42)),
        "energy": np.array([[0.2, 0.05], [0.1, 0.001]]),
    }
    energy, n = study.features("rms_duration", raw)
    assert energy.shape == (2, 2)
    assert n.tolist() == [1, 1]
    np.testing.assert_allclose(np.exp(energy.astype(float)), raw["energy"], rtol=0.005)
    source, n = study.features("causal42", raw)
    assert n.tolist() == [8, 4] and source.shape == (12, 42)
    raw["frames"][0, 0] = np.inf
    with pytest.raises(ValueError):
        study.features("causal42", raw)
    with pytest.raises(ValueError):
        study.features("unknown", raw)


def test_normalization_uses_only_training_frames_and_no_padding():
    x = np.array(
        [[1, 0.5], [3, 0.5], [8, 0.5], [999.0, -2.0], [-1.0, 18.0]], np.float16
    )
    n = np.array([1, 2, 1, 1])
    z = worker.normalize(x, n, 2)
    reference = x[:3].astype(float)
    center, scale = reference.mean(0), np.maximum(reference.std(0), 1e-5)
    np.testing.assert_allclose(z, (x - center) / scale, rtol=1e-5, atol=1e-6)
    assert z.dtype == np.float32
    with pytest.raises(ValueError):
        worker.normalize(x[:-1], n, 2)
    with pytest.raises(ValueError):
        worker.normalize(x, n, 4)


def test_target_authority_and_checkpoint_selection_are_independent():
    expressed = np.array([2, 1], np.int64)
    mass = np.array([[0.4, 0.4, 0.2, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0, 0]])
    q = worker.targets(expressed, mass)
    assert q["plurality"].argmax(1).tolist() == [0, 1]
    assert q["expressed"].argmax(1).tolist() == [2, 1]
    np.testing.assert_allclose(q["distribution"], mass)
    logits = np.zeros((3, 2, 7))
    logits[0, np.arange(2), [0, 1]] = 8.0
    logits[1:, np.arange(2), [0, 1]] = 1.0
    hard = worker.select(logits, q["plurality"], "plurality")
    assert hard["epoch"] == 1
    soft = worker.select(logits, mass, "distribution")
    assert soft["epoch"] == 2
    with pytest.raises(ValueError):
        worker.targets(expressed, mass + 0.01)
    with pytest.raises(ValueError):
        worker.targets(expressed, mass[:1])
    with pytest.raises(ValueError):
        worker.select(logits[:, :, :6], mass, "distribution")


def test_exact_minibatch_permutations_repeat_only_for_the_same_seed():
    a = worker.orders(7, 22, 4)
    assert a.shape == (4, 7)
    np.testing.assert_array_equal(a, worker.orders(7, 22, 4))
    assert not np.array_equal(a, worker.orders(7, 23, 4))
    np.testing.assert_array_equal(np.sort(a, axis=1), np.tile(np.arange(7), (4, 1)))


def test_reassembly_rejects_gaps_and_modified_inputs(tmp_path):
    path = tmp_path / "train.npz"
    head = Path(str(path) + ".part000")
    tail = Path(str(path) + ".part002")
    head.write_bytes(b"abc")
    tail.write_bytes(b"def")
    import hashlib

    sha = hashlib.sha256(b"abcdef").hexdigest()
    with pytest.raises(ValueError):
        worker.restore(path, sha)
    tail.rename(Path(str(path) + ".part001"))
    worker.restore(path, sha)
    assert path.read_bytes() == b"abcdef"
    with pytest.raises(ValueError):
        worker.restore(path, "X")


def test_permutation_and_epoch_verification_rejects_extra_forecasts():
    settings = study.SPEC | {"epochs": 2}
    y = worker.targets(np.arange(5, dtype=np.int64), np.eye(7)[:5])["expressed"]
    test = np.zeros((2, 7), np.float32)
    valid = np.ones((2, 2, 7), np.float32)
    result = study.verify_choice(valid, test, y, [3, 2, 2], "expressed", 426, settings)
    assert result["epoch"] == 1
    with pytest.raises(ValueError):
        study.verify_choice(valid[:1], test, y, [3, 2, 2], "expressed", 426, settings)
    with pytest.raises(ValueError):
        study.verify_choice(valid, test, y[:3], [3, 2, 2], "expressed", 426, settings)
    test[0, 1] = np.nan
    with pytest.raises(ValueError):
        study.verify_choice(valid, test, y, [3, 2, 2], "expressed", 426, settings)


def test_masked_frame_head_matches_its_two_pointwise_convolutions():
    import torch

    torch.manual_seed(71)
    torch.set_num_threads(1)
    x = torch.randn(2, 6, 4)
    w = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0], [0.2, 0.2, 0.2, 0.2, 0.2, 0.0]])
    model = worker.model(4)
    result = model(x, w)
    values = x.transpose(1, 2)
    for k in (0, 2):
        layer = model.layers[k]
        values = torch.nn.functional.conv1d(
            values, layer.weight[:, :, None], layer.bias
        ).relu()
    expected = model.output(
        torch.stack([values[0, :, :2].mean(1), values[1, :, :5].mean(1)])
    )
    torch.testing.assert_close(result, expected)
    x[0, 2:] += 10.0
    torch.testing.assert_close(model(x, w), result)


def test_fit_never_trains_on_held_or_dev_inputs_and_replays_selected_epoch(
    monkeypatch, tmp_path
):
    import torch

    torch.set_num_threads(1)
    seed = 429
    sizes = np.array([2, 2, 3, 4, 1, 5, 3, 1, 2, 2, 3])
    counts = [6, 3, 2]
    packed = (
        np.random.default_rng(seed).normal(size=(sizes.sum(), 4)).astype(np.float16)
    )
    split = np.arange(9) % 7
    y = worker.targets(split, np.eye(7)[split])["expressed"]
    settings = study.SPEC | {
        "epochs": 3,
        "seeds": [seed],
        "labels": ["expressed"],
        "batch_size": 3,
    }
    monkeypatch.setattr(study, "SPEC", settings)
    obj = worker.Inputs(packed, sizes, counts, "cpu")
    chosen, arrays = worker.fit(obj, y, seed, "expressed", settings)
    key = worker.task_name("expressed", seed)
    inputs = tmp_path / "inputs.npz"
    outputs = tmp_path / "fake.npz"
    np.savez(inputs, x=packed, lengths=sizes)
    np.savez(outputs, **{f"{key}.{k}": v for k, v in arrays.items()})
    receipt = {"weights_and_scores": study.digest(outputs), "runs": {key: chosen}}
    checks = study.replay(tmp_path, "fake", inputs, counts, {"expressed": y}, receipt)
    assert checks == {"max_abs": 0, "changed_argmax": 0}
    changed = packed.copy()
    changed[-5:] += 10.0
    second = worker.Inputs(changed, sizes, counts, "cpu")
    selected, again = worker.fit(second, y, seed, "expressed", settings)
    assert chosen == selected and not np.array_equal(arrays["test"], again["test"])
    for k in set(arrays) - {"test"}:
        np.testing.assert_array_equal(arrays[k], again[k])
    with pytest.raises(ValueError):
        worker.fit(second, np.concatenate([y, y[:2]]), seed, "expressed", settings)
    changed = packed.copy()
    changed[: sizes[:6].sum()] += 1.0
    np.savez(inputs, x=changed, lengths=sizes)
    with pytest.raises(AssertionError):
        study.replay(tmp_path, "fake", inputs, counts, {"expressed": y}, receipt)


def test_read_states_joins_shards_in_manifest_order(tmp_path, monkeypatch):
    states = []
    batches = []
    for i, t in enumerate([3, 5, 1]):
        path = tmp_path / f"{i}.npz"
        values = np.full((t, 8), i + 1, np.float16)
        np.savez(path, ticks=np.array([t]), states=values)
        states.append(values)
        batches.append((path, Path("unused"), [str(i)], {}))
    monkeypatch.setattr(study.predict, "batches", lambda *_: iter(batches))
    monkeypatch.setattr(study.predict, "checkpoint", lambda _: path)
    x, n = study.read_states("joint", ["0", "1", "2"])
    np.testing.assert_array_equal(x, np.concatenate(states))
    np.testing.assert_array_equal(n, [3, 5, 1])
