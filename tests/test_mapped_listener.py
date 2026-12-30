from dataclasses import replace

import pytest
import torch

from adaptive_s2s import mapped_listener as audio
from adaptive_s2s.gated_wave import Geometry


@pytest.fixture(scope="module")
def speech():
    torch.set_num_threads(1)
    torch.manual_seed(9172)
    shape = Geometry(
        width=16,
        heads=2,
        kernel=8,
        groups=2,
        buckets=16,
        distance=32,
        taps=(8, 16, 20, 24),
        rank=2,
    )
    return audio.skeleton("pair", shape)


@pytest.fixture(scope="module")
def archive(speech, tmp_path_factory):
    path = tmp_path_factory.mktemp("mapped") / "shared.pt"
    return path, audio.export(path, speech)


@pytest.mark.parametrize(
    "arm,layers", [("gated", (4, 8, 16)), ("late", (8, 12, 16)), ("pair", (8, 16, 24))]
)
def test_checkpoint_matches_unmapped_trunk_at_every_tick(arm, layers, speech, archive):
    path, receipt = archive
    shape = speech.context.shape
    original = audio.skeleton(arm, shape)
    required = set(original.state_dict())
    original.load_state_dict(
        {k: v for k, v in speech.state_dict().items() if k in required}
    )
    observed = audio.load(path, receipt, arm, shape)
    assert observed.layers == layers
    assert observed.context.shape.depth == layers[-1]
    assert not observed.training
    assert all(not t.requires_grad for t in observed.parameters())
    states = [None, None]
    inputs = torch.randn(1, 3, 1280)
    for tick in inputs.unbind(1):
        a, states[0] = original.step(tick, states[0])
        b, states[1] = observed.step(tick, states[1])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        if arm == "pair":
            torch.testing.assert_close(a.norm(dim=-1), torch.ones_like(a[..., 0]))
    first, _ = observed.step(inputs[:, 0])
    prior, _ = original.step(inputs[:, 0])
    assert torch.equal(first, prior)


def test_fingerprint_separates_upper_changes_from_prefix(speech, archive):
    path, receipt = archive
    shape = speech.context.shape
    short = audio.load(path, receipt, "late", shape)
    full = audio.load(path, receipt, "pair", shape)
    assert audio.identity(short.state_dict()) == receipt["prefix"]
    assert audio.identity(full.state_dict()) == receipt["full"]
    final = full.context.trunk.blocks[-1].q.weight
    final[0, 0] += 1
    assert audio.identity(full.state_dict()) != receipt["full"]
    assert audio.identity(short.state_dict()) == receipt["prefix"]
    assert (
        audio.identity(audio.load(path, receipt, "pair", shape).state_dict())
        == receipt["full"]
    )


def test_export_rejects_incomplete_or_overwritten_file(archive, speech, tmp_path):
    path, receipt = archive
    with pytest.raises(FileExistsError):
        audio.export(path, speech)
    with pytest.raises(ValueError):
        audio.export(
            tmp_path / "short.pt", audio.skeleton("late", speech.context.shape)
        )
    with pytest.raises(ValueError):
        audio.load(path, receipt, "unknown", speech.context.shape)
    with pytest.raises(ValueError):
        audio.load(path, receipt, "pair", replace(speech.context.shape, width=32))


@pytest.mark.parametrize("key", ["prefix", "full", "sha256", "bytes"])
def test_manifest_fails_closed(key, archive, speech):
    path, receipt = archive
    with pytest.raises(ValueError):
        audio.load(path, receipt | {key: None}, "gated", speech.context.shape)


@pytest.mark.parametrize("kind", ["extra", "missing", "shape", "dtype", "nan", "stale"])
def test_hashing_invalid_contents_cannot_authorize_them(
    kind, speech, tmp_path, archive
):
    _, receipt = archive
    state = dict(speech.state_dict())
    key = "context.trunk.blocks.23.q.weight"
    if kind == "extra":
        state["junk"] = torch.tensor(1.0)
    elif kind == "missing":
        del state[key]
    elif kind == "shape":
        state[key] = state[key].flatten()
    elif kind == "dtype":
        state[key] = state[key].double()
    elif kind == "nan":
        state[key] = torch.full_like(state[key], float("nan"))
    else:
        state[key] = state[key] + 1
    path = tmp_path / "bad.pt"
    torch.save(state, path)
    forged = receipt | {"sha256": audio.digest(path), "bytes": path.stat().st_size}
    with pytest.raises(ValueError):
        audio.load(path, forged, "late", speech.context.shape)


def test_changed_checkpoint_during_open_fails_closed(
    archive, speech, tmp_path, monkeypatch
):
    path, receipt = archive
    copy = tmp_path / "copy.pt"
    copy.write_bytes(path.read_bytes())
    read = torch.load

    def changed(*args, **kwargs):
        state = read(*args, **kwargs)
        copy.unlink()
        copy.write_bytes(path.read_bytes())
        return state

    monkeypatch.setattr(torch, "load", changed)
    with pytest.raises(ValueError, match="identity"):
        audio.load(copy, receipt, "gated", speech.context.shape)
