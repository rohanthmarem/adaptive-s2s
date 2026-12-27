import pytest
import torch

from adaptive_s2s.attribute_paths import AttributePaths
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from adaptive_s2s.wider_affect import widen
from scripts.v6_nv_model import PodcastModel


def parent(architecture="joint"):
    torch.manual_seed(17)
    cfg = EncoderConfig(width=24, heads=3, expansion=3, layers=4, dropout=0.1)
    return AttributePaths(
        PodcastModel(StreamingAffect(cfg), train_last=2), architecture
    ).eval()


def test_joint_growth_preserves_cross_tick_states_and_outputs():
    old = parent()
    x = torch.randn(2, 28, 42)
    keep = torch.arange(7)[None, :] < torch.tensor([4, 7])[:, None]
    baseline = old(x, keep)
    wide = widen(old, seed=89).eval()
    assert len(wide.blocks) == 4 and wide.blocks[0].heads == 6
    assert wide.regressor.in_features == 96
    state, _ = wide.encode(x)
    small, _ = old.encode(x)
    torch.testing.assert_close(state[0], small[0].repeat(1, 1, 2), atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(wide.read(state, keep), baseline, atol=5e-6, rtol=5e-6)
    prefix, cache = wide.encode(x[:, :12])
    suffix, _ = wide.encode(x[:, 12:], cache)
    torch.testing.assert_close(
        torch.cat([prefix[0], suffix[0]], dim=1), state[0], atol=5e-6, rtol=5e-6
    )
    torch.testing.assert_close(old(x, keep), baseline, atol=0, rtol=0)
    assert old.blocks[0].heads == 3 and wide.blocks[0].local.groups == 48


def test_wider_duplicated_units_can_diverge_without_a_new_stem_or_lookahead():
    old = parent()
    x = torch.randn(3, 28, 42)
    wide = widen(old, seed=7).eval()
    other = widen(old, seed=11).eval()
    assert not torch.equal(
        wide.blocks[0].project.weight, other.blocks[0].project.weight
    )
    w = wide.blocks[0].project.weight
    assert torch.equal(w, widen(old, seed=7).blocks[0].project.weight)
    assert not torch.equal(w[:24], w[24:])
    assert all(not p.requires_grad for p in wide.frame.parameters())
    assert all(not p.requires_grad for p in wide.down.parameters())
    altered = x.clone()
    altered[:, 12:] += 4.0
    s = wide.encode(x)[0][0]
    r = wide.encode(altered)[0][0]
    torch.testing.assert_close(s[:, :3], r[:, :3], atol=0, rtol=0)
    y = wide(x, torch.ones(3, 7, dtype=torch.bool))
    y.square().mean().backward()
    assert all(p.grad is None for p in old.parameters())
    assert not torch.allclose(w.grad[:24], w.grad[24:])
    for p in wide.parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all()


@pytest.mark.parametrize("architecture", ["serial", "fork"])
def test_growth_only_accepts_a_shared_parent(architecture):
    with pytest.raises(ValueError):
        widen(parent(architecture), seed=1)
