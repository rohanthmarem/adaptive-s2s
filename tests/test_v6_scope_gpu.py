import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_scope_gpu as job


def design():
    plan = json.loads(Path("experiments/encoder_v6/scope_inference_plan.json").read_bytes())
    plan["frozen"].update(
        embedding_dimension=16,
        hidden=8,
        audio_start_pad_end=[10, 11, 12],
        choices=[13, 14, 15],
        pad=16,
    )
    plan["train"].update(epochs=2, rank=2, alpha=4, targets={"mini": ["q", "v", "o", "d"]})
    return plan


def mini():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_type = "mini"
            self.q, self.v, self.o, self.d = (nn.Linear(16, 16) for _ in range(4))

        def forward(self, x):
            return self.d(self.o(self.q(x) + self.v(x)).tanh())

    class Body(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block()])

        def forward(self, inputs_embeds, use_cache):
            pos = torch.linspace(0.25, 1.75, inputs_embeds.size(1))
            y = (self.layers[0](inputs_embeds) * pos[None, :, None]).cumsum(1)
            return type("Output", (), {"last_hidden_state": y})

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Body()
            self.embed = nn.Embedding(18, 16)
            self.unembed = nn.Linear(16, 18)

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.unembed

    return LM().eval().requires_grad_(False)


def toy(n=4):
    row = [i for k in range(1, 6) for i in [k, 10, 11, 12]]
    ids = np.tile(np.asarray(row + [7, 8, 16], np.int32), (n, 12, 1))
    ids[:, :, 20] = 1 + np.arange(12) // 2
    c = np.array([[0, 0, 0, 2, -2], [0, 0, 0, -2, 2]], np.float32)
    y = np.array([2, 1, 0, 1, 1, 2, 1, 0, 0, 0, 2, 2], np.int64)
    return {"ids": ids, "cues": np.tile(c, (n, 6, 1)), "labels": np.tile(y, (n, 1))}


def test_refuse_unequal_words_and_shortcuts():
    cfg = design()["frozen"]
    for k, pos, value in [
        ("ids", (0, 0, 20), 7),
        ("ids", (0, 0, 1), 3),
        ("cues", (1, 0, 3), 1.5),
        ("cues", (0, 1, 1), np.nan),
        ("labels", (0, 9), 2),
        ("labels", (0, 11), -1),
    ]:
        x = toy()
        x[k][pos] = value
        with pytest.raises(ValueError):
            job.validate(x, 4, cfg)
    with pytest.raises(ValueError):
        job.validate(toy() | {"key": np.zeros(1)}, 4, cfg)
    with pytest.raises(ValueError):
        job.validate(toy(), 5, cfg)
    job.validate(toy(), 4, cfg)


@pytest.mark.parametrize("arm", ["salience", "text"])
def test_independent_reload_and_repeat(arm, tmp_path):
    model = mini()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = design()
    train = toy()
    dev = toy(2)
    path = tmp_path / "export.pt"
    output = job.fit(model, train, dev, cfg, arm, path)
    assert output["epoch"] == np.argmin(output["dev_loss"]) + 1
    assert output["steps"] == 4
    assert output["coverage"] == 4
    assert not hasattr(model, "_reply_adapters_connected")
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    other = tmp_path / "second.pt"
    again = job.fit(model, train, dev, cfg, arm, other)
    assert output["dev_loss"] == again["dev_loss"]
    adapter, project = job.restore(model, path, cfg, arm)
    with adapter.connected(model), torch.no_grad():
        scores = job.evaluate(model, project, dev, cfg, arm)
    assert scores["greedy"].shape == (24,)
    assert scores["choices"].shape == (24, 3)
    assert np.allclose(
        scores["loss"].mean(dtype=np.float64), output["dev_loss"][output["epoch"] - 1]
    )
    assert (np.max(abs(scores["choices"][1::2] - scores["choices"][::2])) > 0) == (
        arm == "salience"
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["bridge"]["project.0.weight"].fill_(torch.inf)
    bad = tmp_path / "bad.pt"
    torch.save(state, bad)
    with pytest.raises(ValueError):
        job.restore(model, bad, cfg, arm)
    with pytest.raises(ValueError):
        job.restore(model, path, cfg, "text" if arm == "salience" else "salience")


def test_no_held_or_duplicate_input_source(tmp_path):
    trainer = tmp_path / "worker.py"
    trainer.write_bytes(b"test")
    signature = {
        "study": "scope",
        "files": {"worker.py": job.digest(trainer)},
        "trainer": job.digest(trainer),
    }
    f = tmp_path / "source.json"
    f.write_text(json.dumps(signature))
    with pytest.raises(ValueError):
        job.read(tmp_path, job.digest(f), "scope")
    with pytest.raises(ValueError):
        job.read(tmp_path, "0" * 64, "scope")


def test_t4_child_failure_reports_original_error_before_exiting(capsys):
    import subprocess
    import sys

    from scripts import v6_scope_gpu

    script = "import sys\nprint('started')\nprint('original failure',file=sys.stderr)\nsys.exit(7)"
    with pytest.raises(subprocess.CalledProcessError) as error:
        v6_scope_gpu.execute_worker([sys.executable, "-u", "-c", script])
    assert error.value.returncode == 7
    assert capsys.readouterr().out.splitlines() == ["started", "original failure"]


def test_t4_child_preserves_registered_backend_and_does_not_emit_environment(capsys):
    import sys

    from scripts import v6_scope_gpu

    script = "import os\nprint(os.environ['CUBLAS_WORKSPACE_CONFIG'])\nprint(os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'])"
    v6_scope_gpu.execute_worker([sys.executable, "-u", "-c", script])
    assert capsys.readouterr().out.splitlines() == [":4096:8", "1"]


def test_every_projection_can_participate_without_last_batch_activity():
    adapters, _ = job.create(mini(), design())
    activity = job.ProjectionActivity(adapters)
    for step in range(2):
        for idx, b in enumerate(adapters.branches):
            b.a.grad = torch.zeros_like(b.a)
            b.b.grad = torch.full_like(b.b, float(idx % 2 == step))
        activity.record()
    assert not all(adapters.coverage())
    assert activity.result() == {"minimum": 1, "last": 2}


@pytest.mark.parametrize("missing", ["none", "nonfinite", "zero"])
def test_disconnected_invalid_or_silent_projections_cannot_pass(missing):
    adapters, _ = job.create(mini(), design())
    activity = job.ProjectionActivity(adapters)
    for b in adapters.branches:
        b.a.grad = torch.zeros_like(b.a)
        b.b.grad = torch.ones_like(b.b)
    first = adapters.branches[0]
    if missing == "none":
        first.a.grad = None
    elif missing == "nonfinite":
        first.b.grad.fill_(torch.nan)
    else:
        first.b.grad.zero_()
    with pytest.raises(ValueError):
        activity.record()
        activity.result()
