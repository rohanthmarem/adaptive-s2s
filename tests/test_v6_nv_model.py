import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts.v6_nv_model import PodcastModel, objective, pair_batches


def base():
    torch.manual_seed(17)
    return StreamingAffect(EncoderConfig(width=24, layers=4, heads=3)).eval()


def test_deepening_preserves_original_causal_path_and_chunked_outputs():
    first = base()
    model = PodcastModel(first, insert_after=[2, 4]).eval()
    assert len(first.layers) == 4 and len(model.body.layers) == model.body.cfg.layers == 6
    assert model.optimized == (2, 5)
    x = torch.randn(3, 24, 42)
    with torch.inference_mode():
        ref = first.encode(x)[0]
        value = model.body.encode(x)[0]
        torch.testing.assert_close(value, ref, rtol=0, atol=0)
        state, parts = None, []
        for part in x.split([8, 12, 4], dim=1):
            out, state = model.body.encode(part, state)
            parts.append(out)
        torch.testing.assert_close(torch.cat(parts, dim=1), value)
        mask = torch.arange(6)[None] < torch.tensor([[4], [4], [6]])
        pred = model(x, mask)
        x[:2, 16:] += 100
        torch.testing.assert_close(pred, model(x, mask))
        assert torch.isfinite(pred).all()


def test_inserted_blocks_are_independent_trainable_identity_paths():
    deep = PodcastModel(base(), insert_after=[2, 4]).train()
    partial = PodcastModel(base(), train_last=2).train()
    assert partial.optimized == (2, 3)
    assert sum(p.numel() for p in deep.parameters() if p.requires_grad) == sum(
        p.numel() for p in partial.parameters() if p.requires_grad
    )
    assert not deep.body.layers[0].training and deep.body.layers[2].training
    x = torch.randn(5, 16, 42)
    baseline = deep(x, torch.ones(5, 4, dtype=torch.bool))
    baseline.sum().backward()
    for i, layer in enumerate(deep.body.layers):
        if i in deep.optimized:
            for proj in (layer.local, layer.project, layer.ff[-1]):
                assert proj.weight.grad.abs().sum() > 0
        else:
            assert all(p.grad is None for p in layer.parameters())
    assert not any(p.requires_grad for p in deep.body.head.parameters())
    assert not any(p.requires_grad for p in deep.body.listener.parameters())


@pytest.mark.parametrize("n,places", [(1, [2]), (0, [2, 2]), (5, []), (0, [0]), (0, [5])])
def test_invalid_growth_is_rejected(n, places):
    with pytest.raises(ValueError):
        PodcastModel(base(), train_last=n, insert_after=places)


def test_each_clip_used_once_and_maximal_same_recording_pairs():
    groups = np.repeat([2, 5, 7, 80], [7, 11, 8, 3])
    ticks = np.arange(len(groups)) % 4 + 1
    result = list(pair_batches(groups, ticks, 6, 2, np.random.default_rng(7)))
    assert sorted(np.concatenate(result)) == list(range(len(groups)))
    assert all(len(i) == 6 for i in result[:-1])
    assert sum(np.sum(groups[i[:-1:2]] == groups[i[1::2]]) for i in result) == 13


def test_objective_omits_cross_recording_pairs_and_handles_singletons():
    target = torch.randn(5, 3)
    wrong = target.clone()
    wrong[3:] += 0.7
    groups = torch.tensor([1, 1, 1, 2, 3])
    weights = {"smooth_l1": 1, "concordance": 0.25, "within_recording": 0.35}
    loss, terms = objective(wrong, target, groups, weights)
    assert terms[-1] == 0 and loss > 0
    assert objective(wrong, target, torch.ones_like(groups), weights)[1][-1] > 0
    assert torch.isfinite(objective(wrong[:1], target[:1], groups[:1], weights)[0])
    assert abs(objective(target, target, groups, weights)[0]) < 1e-5
