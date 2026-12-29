import pytest
import torch

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from scripts import v6_deep_voice_check as proof


def example():
    torch.manual_seed(77)
    teacher = (
        wave.GatedContext(
            wave.Geometry(
                stem=6,
                width=12,
                heads=3,
                groups=3,
                kernel=8,
                distance=16,
                buckets=12,
                rank=3,
                taps=(1, 2, 3, 4),
            )
        )
        .requires_grad_(False)
        .eval()
    )
    net = wave.convert(teacher)
    values = {k: p.detach().clone() + 0.0003 for k, p in net.named_parameters() if p.requires_grad}
    prefix = {k: p for k, p in values.items() if not k.startswith(("blocks.2.", "blocks.3."))}
    upper = {k: p for k, p in values.items() if k not in prefix}
    x = torch.randn(2, 32, 6)
    return teacher, prefix, upper, x


def test_replay_covers_prefix_reuse_and_padded_shorter_input():
    teacher, base, hi, x = example()
    r = proof.compare(teacher, base, hi, x, 2e-5)
    assert set(r) == {
        "merged",
        "stream",
        "reset",
        "future",
        "prefix",
        "padding",
        "reader",
        "split",
        "low",
    }
    for k in ("future", "reset", "split", "low", "reader"):
        assert max(r[k]) == 0
    assert all(max(v) <= 2e-5 for v in r.values())


@pytest.mark.parametrize(
    "change", ["early", "nan", "untrained", "missing", "input", "reader", "future"]
)
def test_one_bad_tap_breaks_the_entire_replay(change, monkeypatch):
    teacher, base, hi, x = example()
    if change == "early":
        hi.update(base)
    if change == "nan":
        next(iter(hi.values())).fill_(float("nan"))
    if change == "untrained":
        next(p for k, p in hi.items() if k.endswith("up.weight")).zero_()
    if change == "missing":
        hi.pop(next(iter(hi)))
    if change == "input":
        x = x[:, :4]
    if change == "reader":
        run = deep.Suffix.forward

        def different(self, t, layout):
            a, b = run(self, t, layout)
            return a, b + 0.001

        monkeypatch.setattr(deep.Suffix, "forward", different)
    if change == "future":
        run = wave.GatedContext.forward

        def leaks(self, t, *args):
            return tuple(a + t[:, -1:, :1] for a in run(self, t, *args))

        monkeypatch.setattr(wave.GatedContext, "forward", leaks)
    with pytest.raises(ValueError):
        proof.compare(teacher, base, hi, x, 2e-5)
