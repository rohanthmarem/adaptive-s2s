from copy import deepcopy

import pytest
import torch

from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig
from scripts import run_v6_direction as job
from scripts import v6_direction_gpu as gpu


def fixture():
    torch.manual_seed(903)
    x = torch.randn(6, 3, 10)
    valid = torch.arange(3)[None, :] < torch.tensor((2, 1, 2, 3, 3, 2))[:, None]
    x[..., -3] = 0.32
    x[..., -4] = x[..., -3].cumsum(1)
    x[~valid] = 0
    net = (
        TimedBridge.from_chunks(SlotConfig(10, 1, 16, 32, 699), x, 0.13)
        .requires_grad_(False)
        .eval()
    )

    fields = {"small": x, "text": torch.tensor([[7], [8], [7], [8], [7], [8]])}
    bank = {k: torch.softmax(torch.randn(6, 5), -1) for k in gpu.READERS}
    bank["hard"] = torch.eye(5)[torch.arange(6) % 5]
    bank.update(axes=torch.randn(4, 32), center=torch.randn(32))
    return fields, net, bank


@pytest.mark.parametrize("name", job.PLAN["arms"])
def test_only_posteriors_are_changed_by_cue_and_placebo(name):
    fields, net, bank = fixture()
    original = fields["small"].clone()
    data, bridge, control = gpu.intervention(net, fields, bank, name)
    assert control == ("text" if name == "text" else None)
    assert data["text"] is fields["text"]
    torch.testing.assert_close(original, fields["small"], atol=0, rtol=0)
    if name in ("text", "legacy"):
        assert data is fields and net is bridge
        return
    x = data["small"]
    z = bank[name if name in gpu.READERS or name == "hard" else "wf_gated"]
    if name == "permuted":
        z = z[[2, 3, 4, 5, 0, 1]]
    assert torch.equal(x[..., :-9], original[..., :-4]) and torch.equal(
        x[..., -4:], original[..., -4:]
    )
    assert torch.equal(x[:, 0, -9:-4], z)
    assert torch.equal(bridge(x, zero=True), net(original))
    actual = bridge(x)
    assert torch.all(actual[~validate_mask(original)] == 0)
    assert (actual - net(original)).abs().max() > 0.001
    if name != "replace":
        expected = ((z[:, 1:] - 0.125) @ bank["axes"]) * {"double": 2, "reverse": -1}.get(name, 1)
        torch.testing.assert_close(actual[:, 0] - net(original)[:, 0], expected)
    else:
        mean = actual.sum(1) / validate_mask(original).sum(1, keepdim=True)
        torch.testing.assert_close((mean - bank["center"]) @ bridge.inverse, z[:, 1:])
    assert not bridge.training and not any(p.requires_grad for p in bridge.parameters())


def test_no_zero_placeholder_for_unknown_arms_and_singletons():
    fields, net, bank = fixture()
    with pytest.raises(ValueError):
        gpu.intervention(net, fields, bank, "random")
    with pytest.raises(ValueError):
        gpu.intervention(net, fields | {"text": torch.arange(6)[:, None]}, bank, "permuted")


def test_trial_validates_every_treatment_and_refuses_training():
    p = job.PLAN
    assert gpu.output_names(p) == tuple(p["arms"])
    for path, value in [
        (("decoding", "batch"), 4),
        (("primary",), "mv_small"),
        (("execution", "training"), True),
        (("arms",), p["arms"][1:]),
        (("labels",), p["labels"][::-1]),
    ]:
        trial = deepcopy(p)
        obj = trial if len(path) == 1 else trial[path[0]]
        obj[path[-1]] = value
        with pytest.raises(ValueError):
            gpu.output_names(trial)
