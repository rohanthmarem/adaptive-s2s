import pytest
import torch
from torch import nn

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.attribute_paths import AttributePaths
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from adaptive_s2s.wider_affect import widen
from scripts.v6_nv_model import PodcastModel
from scripts.v6_transfer_body import pooled, repack


def model(name="joint"):
    torch.manual_seed(73)
    cfg = EncoderConfig(width=24, heads=3, layers=4)
    return AttributePaths(PodcastModel(StreamingAffect(cfg), train_last=2), name).eval()


def heads(width):
    return tuple(nn.Linear(width * 2, 8) for _ in range(2))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("reader", ["uniform", "valence", "activation"])
def test_preserves_logits_caches_and_all_hidden_states_across_cut(wide, reader):
    source = model()
    if wide:
        source = widen(source, seed=40)
    width = source.norm.weight.numel()
    with torch.no_grad():
        source.down[0].weight.add_(0.1 * torch.randn_like(source.down[0].weight))
        source.valence.score[0].weight.add_(0.08)
        source.activation.output.bias.add_(0.35)
    actor, listener = heads(width)
    config = {"listener_weight": 0.71, "temperature": 1.8}
    packet = repack(source, reader, actor, listener, config)
    built = AffectRuntime.from_checkpoint(packet)
    x = torch.randn(3, 28, 42)
    mask = torch.arange(7)[None] < torch.tensor([7, 5, 3])[:, None]
    (original, _), state = source.encode(x)
    left, cache = built.model.encode(x[:, :16])
    right, final = built.model.encode(x[:, 16:], cache)
    torch.testing.assert_close(
        original, torch.cat([left, right], dim=1), rtol=1e-5, atol=3e-6
    )
    for a, b in zip(state, final, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)
    features = pooled(source, reader)(original, mask)
    expected = torch.lerp(actor(features), listener(features), 0.71) / 1.8
    torch.testing.assert_close(
        expected.softmax(dim=1), built.probabilities(torch.cat([left, right], 1), mask)
    )


def test_unsupported_branches_and_mismatched_heads_fail_before_export():
    for source in [model("fork"), model("serial")]:
        with pytest.raises(ValueError):
            repack(source, "valence", *heads(24), {})
    with pytest.raises(ValueError):
        repack(model(), "activation", *heads(48), {})
    with pytest.raises(ValueError):
        repack(model(), "other", *heads(24), {})


def test_repacking_does_not_change_parent_or_its_training_state():
    source = model()
    saved = {k: v.clone() for k, v in source.state_dict().items()}
    repack(source, "uniform", *heads(24), {})
    assert not source.training
    for k, v in source.state_dict().items():
        assert torch.equal(v, saved[k])


@pytest.mark.parametrize("reader", ["original", "uniform"])
def test_supervised_control_retains_only_the_requested_path(reader):
    torch.manual_seed(19)
    parent = StreamingAffect(
        EncoderConfig(width=24, heads=3, layers=2, pool_width=48)
    ).eval()
    new = AffectRuntime.from_checkpoint(repack(parent, reader, *heads(24), {})).model
    x = torch.randn(1, 12, 42)
    m = torch.ones((1, 3), dtype=torch.bool)
    h, _ = parent.encode(x)
    torch.testing.assert_close(new(x, m)[2], pooled(parent, reader)(h, m))
    assert (new.pool.adapter is None) == (reader == "uniform")


@pytest.mark.parametrize("name", ["uniform", "activation"])
def test_unordered_lengths_and_memory_budget_are_invisible_to_the_pools(name):
    import numpy as np

    from scripts.v6_transfer_data import read_features

    parent = model()
    rows = [
        np.random.default_rng(i).integers(-127, 128, (4 * n, 42), dtype=np.int8)
        for i, n in enumerate([5, 3, 7, 1, 5])
    ]
    short = read_features(parent, [name], rows, batch_ticks=3)[name]
    together = read_features(parent, [name], rows, batch_ticks=60)[name]
    np.testing.assert_allclose(short, together, rtol=1e-5, atol=4e-6)
    for row, expected in zip(rows, together, strict=True):
        (h, _), _ = parent.encode(torch.from_numpy(row)[None].float() / 31.75)
        feature = pooled(parent, name)(h, torch.ones(1, h.size(1), dtype=torch.bool))
        torch.testing.assert_close(
            feature[0], torch.from_numpy(expected), rtol=1e-5, atol=4e-6
        )


def test_split_metadata_and_tick_lengths_are_checked(tmp_path):
    import numpy as np

    from scripts.v6_transfer_data import development

    arrays = {
        "ticks": [1, 2],
        "train": [True, False],
        "frames": np.ones((12, 42), np.int8),
    }
    p = tmp_path / "states.npz"
    np.savez(p, **arrays)
    assert [len(x) for x in development(p)] == [4, 8]
    for change in [{"train": [True, True]}, {"ticks": [1, 4]}, {"ticks": [1, 1, 1]}]:
        np.savez(p, **(arrays | change))
        with pytest.raises(ValueError):
            development(p)


def test_long_uint8_segments_keep_every_frame(tmp_path):
    import numpy as np

    from scripts.v6_transfer_data import development

    file = tmp_path / "data.npz"
    np.savez(
        file,
        train=np.array([False, True]),
        ticks=np.array([68, 118], np.uint8),
        frames=np.zeros((744, 42), np.int8),
    )
    assert [len(x) for x in development(file)] == [272, 472]
