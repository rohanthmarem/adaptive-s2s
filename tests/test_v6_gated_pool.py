import numpy as np
import pytest
import torch

from scripts import v6_gated_pool as pool


@pytest.mark.parametrize("split", ["cremad", "ravdess", "italian", "other", ""])
def test_held_features_locked_before_training_freeze(monkeypatch, tmp_path, split):
    monkeypatch.setattr(pool, "FIT", tmp_path / "wf_readout_fit.json")
    with pytest.raises(ValueError):
        pool.require(split, True)


def test_reject_altering_training_after_selection(tmp_path, monkeypatch):
    tmp = tmp_path / "fit"
    monkeypatch.setattr(pool, "FIT", tmp)
    monkeypatch.setattr(pool, "INPUTS", tmp_path / "inputs")
    pool.require("development", True)
    tmp.touch()
    pool.require("development", False)
    with pytest.raises(ValueError):
        pool.require("development", True)


def test_preserves_index_order_and_limits_batch_cost():
    counts = np.array(
        [9, 2, 4, 52, 64, 59, 4, 8, 8, 7, 1, 11, 5, 2, 39, 42, 54, 18], dtype=np.int64
    )
    batches = list(pool.batches(counts))
    assert sorted(np.concatenate(batches)) == list(range(len(counts)))
    for group in batches:
        assert len(group) <= 6 and len(group) * 4 * max(counts[group]) <= 1024
    for bad in [counts * 0, counts * 100, counts.astype(float), counts[:0]]:
        with pytest.raises(ValueError):
            list(pool.batches(bad))


class Toy:
    def __call__(self, x, n):
        mask = torch.arange(x.shape[1])[None] >= n[:, None]
        y = torch.cat([x, x], dim=2)
        return [(y + v).masked_fill(mask[:, :, None], float("nan")) for v in (4, 8, 12, 16)]


def test_only_valid_frames_contribute_to_statistics():
    ticks = np.array([2, 1, 4, 1, 3], dtype=np.int64)
    frames = np.random.default_rng(31).normal(size=(4 * ticks.sum(), 512)).astype(np.float16)
    views = pool.encode(Toy(), frames, ticks, "wf")
    assert set(views) == {"wf4", "wf8", "wf12", "wf16"}
    assert set(pool.encode(Toy(), frames, ticks, "raw")) == {"raw4", "raw8", "raw16"}
    for tap in (4, 8, 12, 16):
        x = np.concatenate([frames, frames], axis=1).astype(np.float32) + tap
        np.testing.assert_allclose(views[f"wf{tap}"], pool.audio.src.features.pool(x, ticks * 4))
    for invalid in [frames[:-1], frames.astype(np.float32)]:
        with pytest.raises(ValueError):
            pool.encode(Toy(), invalid, ticks, "wf")
    with pytest.raises(ValueError):
        pool.encode(lambda x, n: Toy()(x, n)[:3], frames, ticks, "wf")
    with pytest.raises(ValueError):
        pool.encode(Toy(), frames, ticks, "oops")


def test_refuse_unregistered_or_unverified_views():
    b = {"wf" + str(k): np.ones((3, 2048), dtype=np.float32) for k in (4, 8, 12, 16)}
    pool.validate(b, "wf", 3)
    for bad in [
        b | {"other": b["wf4"]},
        b | {"wf4": b["wf4"][:2]},
        b | {"wf4": b["wf4"].astype(np.float16)},
        b | {"wf4": np.full_like(b["wf4"], np.nan)},
    ]:
        with pytest.raises(ValueError):
            pool.validate(bad, "wf", 3)


def test_active_plan_reuses_exact_178m_training_design():
    design = pool.protocol()
    assert design["selection"] == pool.existing.PLAN["training"]
    assert design["views"]["gated"] == ["small", "wide_delta", "wf4", "wf8", "wf16"]
    assert len(design["views"]) == 7


def test_raw_context_shares_dense_weights_and_equals_zero_adapters():
    wave = pool.wave
    shape = wave.Geometry(width=16, stem=8, heads=2, kernel=6, groups=2, taps=(1, 2, 3, 4), rank=3)
    teacher = wave.GatedContext(shape).requires_grad_(False).eval()
    expected = wave.merge(wave.convert(teacher))
    lean = pool.raw_context(teacher)
    assert lean.causal and not lean.training
    assert not any(p.requires_grad for p in lean.parameters())
    for k, v in lean.state_dict().items():
        torch.testing.assert_close(v, expected.state_dict()[k], rtol=0, atol=0)
        assert v.data_ptr() == teacher.state_dict()[k].data_ptr()
    x = torch.randn(3, 40, 8)
    lengths = torch.tensor([40, 32, 20])
    torch.testing.assert_close(lean(x, lengths), expected(x, lengths), rtol=0, atol=0)
    with pytest.raises(ValueError):
        pool.raw_context(lean)
    with pytest.raises(ValueError):
        pool.raw_context(teacher.requires_grad_(True))
