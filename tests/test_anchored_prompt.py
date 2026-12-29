import pytest
import torch
from torch import nn

from inkling_duplex.anchored_prompt import AnchoredPrompt
from inkling_duplex.speech_prompt import RADIUS, VARIANTS, SpeechPrompt


class BatchAware(nn.Module):
    def __init__(self, change=True):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.5), requires_grad=False)
        self.sizes = []
        self.change = change

    def forward(self, centroids):
        self.sizes.append(len(centroids))
        return centroids[..., :11] * self.scale + (len(centroids) if self.change else 0)


def setup(variant="transfer", change=True):
    bridge = BatchAware(change).eval()
    table = torch.arange(5 * 8 * 324, dtype=torch.float32).view(5, 8, 324) / 5000
    table[:, :, -3] = 0.32
    table[:, :, -4] = table[:, :, -3].cumsum(1)
    parent = SpeechPrompt(bridge(table), variant).eval().requires_grad_(False)
    return bridge, table, parent


@pytest.mark.parametrize("n", [1, 3, 5, 8])
def test_unmodified_slots_match_the_natural_projection_batch(n):
    bridge, table, parent = setup()
    codes = torch.tensor([4, 0, 1, 2, 3, 4, 2, 2][:n])
    model = AnchoredPrompt(bridge, table, parent)
    out = model(codes)
    assert bridge.sizes[-1] == n
    assert torch.equal(out, bridge(table[codes]))
    assert (torch.equal(out, parent(codes))) == (n == 5)
    assert torch.equal(model(codes, True), torch.zeros_like(out))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("n", [1, 3, 5, 8])
def test_update_preserves_acoustic_anchor_and_the_original_relative_scale(variant, n):
    bridge, table, parent = setup(variant)
    parent.delta.copy_(torch.linspace(-0.3, 0.25, parent.delta.numel()).view_as(parent.delta))
    codes = torch.tensor([0, 4, 4, 4, 1, 2, 0, 3][:n])
    out = AnchoredPrompt(bridge, table, parent)(codes)
    base = bridge(table[codes]) if variant != "pooled" else parent.anchor()[codes]
    normalized = parent.delta * (1 + parent.delta.square().mean(-1, keepdim=True)).rsqrt()
    residual = RADIUS * parent.rms * normalized[:, None, :]
    assert torch.equal(out, base + residual[codes])
    assert not out.requires_grad


@pytest.mark.parametrize("variant", VARIANTS)
def test_reproduces_cached_slots_if_batch_invariant(variant):
    bridge, table, parent = setup(variant, False)
    codes = torch.tensor([4, 2, 0, 0, 3, 2, 1])
    parent.delta.fill_(-0.4)
    flow = AnchoredPrompt(bridge, table, parent)
    assert torch.equal(flow(codes), parent(codes))
    emb = torch.ones(7, 13, 11, dtype=torch.float16)
    ids = torch.tensor([[21, 22, 248070, *([248076] * 8), 248071, 23]] * 7)
    assert torch.equal(flow.inject(ids, emb, codes), parent.inject(ids, emb, codes))
    assert (emb == 1).all()
    ids[0, 5] = 4
    with pytest.raises(ValueError):
        flow.inject(ids, emb, codes)


@pytest.mark.parametrize(
    "bad",
    [
        "source",
        "centers",
        "active",
        "table",
        "clock",
        "train",
        "variant",
        "precision",
        "cpu",
        "nan",
    ],
)
def test_unregistered_inputs_fail(bad):
    bridge, table, parent = setup()
    if bad == "source":
        parent.source[2, 3, 5] += 1e-4
    if bad == "centers":
        table = table[:4]
    if bad == "active":
        bridge.scale.requires_grad_(True)
    if bad == "table":
        parent.delta.requires_grad_(True)
    if bad == "clock":
        table[0, 3, -3] = 0
    if bad == "train":
        bridge.train()
    if bad == "variant":
        parent.variant = "unknown"
    if bad == "precision":
        table = table.double()
    if bad == "cpu":
        parent.train()
    if bad == "nan":
        parent.delta[0, 0] = float("nan")
    with pytest.raises(ValueError):
        AnchoredPrompt(bridge, table, parent)


@pytest.mark.parametrize("codes", [[-1], [5], [[1]], [], [2.0], [True]])
def test_only_preassigned_codes(codes):
    bridge, table, parent = setup()
    with pytest.raises(ValueError):
        AnchoredPrompt(bridge, table, parent)(torch.tensor(codes))
