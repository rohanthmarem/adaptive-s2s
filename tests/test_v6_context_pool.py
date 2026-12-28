import numpy as np
import pytest
import torch

from scripts import v6_context_pool as task


def fixture():
    rng = np.random.default_rng(1952)
    ticks = np.array([10, 2, 13, 5, 13, 1, 1, 2, 1, 5, 7, 8], np.int64)
    raw = rng.standard_normal((4 * ticks.sum(), 512)).astype(np.float16)
    expanded = np.tile(raw.astype(np.float32)[:, :256], (1, 3))
    expected = [task.bank.src.features.pool(expanded + i, ticks * 4) for i in (4, 8, 12)]
    return raw, ticks, expected


class Dummy:
    def __call__(self, frames, lengths):
        assert len(frames) <= task.bank.BATCH
        values = frames[:, :, :256].repeat(1, 1, 3)
        values[torch.arange(frames.shape[1])[None] >= lengths[:, None]] = 4000
        return tuple(values + n for n in (4, 8, 12))


def test_depth_statistics_keep_original_order_mask_padding_and_replay_final():
    raw, ticks, expected = fixture()
    got = task.intermediate(Dummy(), raw, ticks, expected[-1])
    assert set(got) == {"early", "middle"}
    for k, ref in zip(("early", "middle"), expected[:2], strict=True):
        np.testing.assert_array_equal(got[k], ref)


def test_reader_rejects_activations_from_different_rows_layers_or_numerics():
    frames, ticks, expected = fixture()
    cases = [
        (frames[::-1].copy(), ticks, expected[-1]),
        (frames.astype(np.float32), ticks, expected[-1]),
        (frames, ticks[:-1], expected[-1]),
        (frames, ticks, expected[0]),
        (frames, ticks, expected[-1].astype(np.float64)),
    ]
    for raw, lengths, last in cases:
        with pytest.raises(ValueError):
            task.intermediate(Dummy(), raw, lengths, last)
    for kind in ("shape", "finite", "count"):

        def broken(x, n, kind=kind):
            first, second, last = Dummy()(x, n)
            if kind == "shape":
                return first[:, :, :380], second, last
            if kind == "finite":
                second[0, 0, 2] = float("nan")
                return first, second, last
            return first, last

        with pytest.raises(ValueError):
            task.intermediate(broken, frames, ticks, expected[-1])


def test_read_existing_part_checks_shapes_branch_hashes_and_never_overwrites(tmp_path):
    path = tmp_path / "block.npz"
    meta = {"frame": "id", "prior": "older"}
    assert task.read_part(path, meta, 3, True) is None
    fields = {k: np.ones((3, 1536), np.float32) for k in ("early", "middle")}
    task.bank.save(path, meta, fields)
    assert set(task.read_part(path, meta, 3, True)) == set(fields)
    with pytest.raises(ValueError):
        task.read_part(path, meta | {"frame": "different"}, 3, True)
    with pytest.raises(ValueError):
        task.read_part(path, meta, 2, False)
    path.write_bytes(b"partial")
    with pytest.raises(ValueError):
        task.read_part(path, meta, 3, True)
    task.bank.save(path, meta, {"early": fields["early"]})
    with pytest.raises(ValueError):
        task.read_part(path, meta, 3, True)


def test_test_features_require_all_development_models_and_stop_after_sealing(tmp_path, monkeypatch):
    for name in ("INPUTS", "FIT", "PRED"):
        monkeypatch.setattr(task, name, tmp_path / (name + ".json"))
    monkeypatch.setattr(task, "committed", lambda path: {"models": {}})
    task.require(task.bank.DEV, True)
    with pytest.raises(ValueError):
        task.require("italian", True)
    task.INPUTS.touch()
    with pytest.raises(ValueError):
        task.require(task.bank.DEV, True)
    task.FIT.touch()
    with pytest.raises(ValueError):
        task.require("cremad", False)
    models = dict.fromkeys(task.PLAN["views"])
    monkeypatch.setattr(task, "committed", lambda _: {"models": models})
    task.require("ravdess", True)
    task.PRED.touch()
    with pytest.raises(ValueError):
        task.require("ravdess", True)
    task.require("ravdess", False)
    with pytest.raises(ValueError):
        task.require("test", True)


def test_frozen_protocol_requires_an_adapted_only_pass(monkeypatch):
    assert task.protocol()["chunk"] == "adapted_only"
    for unsupported in ("converted", "adapted", "both"):
        params = task.PLAN["extraction"] | {"chunk": unsupported}
        with monkeypatch.context() as m:
            m.setitem(task.PLAN, "extraction", params)
            m.setattr(task, "committed", lambda path: task.PLAN)
            with pytest.raises(ValueError):
                task.protocol()
