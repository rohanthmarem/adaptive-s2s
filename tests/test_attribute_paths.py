import pytest
import torch

from adaptive_s2s.attribute_paths import AttributePaths
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts.v6_nv_model import PodcastModel


@pytest.fixture
def source():
    torch.manual_seed(13)
    model = StreamingAffect(EncoderConfig(width=16, layers=4, dropout=0.1))
    model.center.normal_()
    return PodcastModel(model, train_last=2).eval()


@pytest.mark.parametrize("architecture", ["joint", "serial", "fork"])
def test_initial_predictions_match_and_tick_cache_never_peeks_ahead(
    source, architecture
):
    x = torch.randn(3, 40, 42)
    mask = torch.arange(10)[None, :] < torch.tensor([3, 7, 10])[:, None]
    branch = AttributePaths(source, architecture).eval()
    with torch.inference_mode():
        original = source(x, mask)
        a, b = branch.encode(x)
        assert len(b) == (4 if architecture == "joint" else 6)
        torch.testing.assert_close(branch(x, mask), original)
        emitted = []
        state = None
        for chunk in x.split([4, 8, 12, 16], dim=1):
            p, state = branch.encode(chunk, state)
            emitted.append(p)
        for i, h in enumerate(a):
            torch.testing.assert_close(
                h, torch.cat([f[i] for f in emitted], 1), atol=3e-6, rtol=3e-5
            )
        partial = branch.read([h[:, :3] for h in a], mask[:, :3])
        torch.testing.assert_close(partial[0], original[0])


@pytest.mark.parametrize("architecture", ["joint", "serial", "fork"])
def test_trials_train_equal_numbers_of_blocks_without_changing_the_parent(
    source, architecture
):
    parent = {n: p.requires_grad for n, p in source.named_parameters()}
    paths = AttributePaths(source, architecture).train()
    shared = AttributePaths(source, "joint")

    def trainable(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    assert trainable(paths) == trainable(shared)
    assert sum(m.training for m in paths.blocks) == 4
    assert not source.training
    assert {n: p.requires_grad for n, p in source.named_parameters()} == parent
    assert not {p.data_ptr() for p in source.parameters()} & {
        p.data_ptr() for p in paths.parameters()
    }
    with pytest.raises(ValueError):
        paths.encode(torch.randn(2, 4, 42), [])


def test_fork_sends_valence_gradient_only_to_first_path(source):
    paths = AttributePaths(source, "fork")
    y = paths(torch.randn(2, 20, 42), torch.ones(2, 5, dtype=torch.bool))
    y[:, 0].sum().backward()
    for i, layer in enumerate(paths.blocks):
        grad = sum(
            float(p.grad.abs().sum()) for p in layer.parameters() if p.grad is not None
        )
        assert (grad > 0) == (2 <= i < 4)


def test_refuse_unregistered_architecture_or_an_ambiguous_split(source):
    with pytest.raises(ValueError):
        AttributePaths(source, "other")
    del source.body.layers[0]
    with pytest.raises(ValueError):
        AttributePaths(source, "fork")
