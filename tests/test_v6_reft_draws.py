import hashlib
import json
from pathlib import Path

import pytest
import torch

from inkling_duplex.thinking_reft import PromptEdit
from scripts import v6_reft_draws as draws
from scripts import v6_reply_reduction as audit


def test_draw_matches_real_parameter_order_and_seed():
    config = json.loads(Path("experiments/encoder_v6/thinking_reft_plan_v2.json").read_bytes())
    s = config["training"]["seed"]
    state = torch.random.get_rng_state()
    raw = draws.generate(s)
    assert torch.equal(state, torch.random.get_rng_state())
    assert raw == draws.generate(s)
    assert raw != draws.generate(s + 1)
    assert tuple(raw) == ("read", "codes", "write")
    for arm in config["training"]["arms"]:
        edit = PromptEdit(arm, 16, 248044, torch.full((1024,), 0.5), 2, s)
        assert raw == {name: t.detach().numpy().tobytes() for name, t in edit.named_parameters()}
        assert draws.digest(raw) == audit.model_hash(edit)


def test_witness(tmp_path):
    out = tmp_path / "draw.json"
    draws.write(out)
    document = json.loads(out.read_bytes())
    assert document["version"] == str(torch.__version__)
    assert document["file"] == hashlib.sha256(Path(draws.__file__).read_bytes()).hexdigest()
    assert document["before"] == draws.digest(draws.generate(291410))
    assert document["same"] is True
    assert document["seed"] == 291410
    assert len(bytes.fromhex(document["raw"])) == 16424
    with pytest.raises(FileExistsError):
        draws.write(out)


def test_different_draw_refused(monkeypatch, tmp_path):
    sequences = iter([draws.generate(291410), draws.generate(291411)])
    monkeypatch.setattr(draws, "generate", lambda seed: next(sequences))
    with pytest.raises(ValueError):
        draws.write(tmp_path / "proof")
    assert not (tmp_path / "proof").exists()


@pytest.mark.parametrize("problem", ("missing", "extra", "length", "order"))
def test_invalid_digest(problem):
    items = draws.generate(291410)
    if problem == "missing":
        items.pop("codes")
    elif problem == "extra":
        items["anchor"] = b""
    elif problem == "length":
        items["read"] = items["read"][:-1]
    else:
        items = dict(reversed(tuple(items.items())))
    with pytest.raises(ValueError):
        draws.digest(items)
