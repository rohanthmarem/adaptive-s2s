from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from inkling_duplex.tone_memory import ToneAdapter
from scripts import v6_tone_memory_fit as fit
from test_v6_tone_memory_inputs import bank


def export_pack():
    rng = np.random.default_rng(448)
    return {
        "train": rng.standard_normal((320, 1024)).astype(np.float16),
        "p45": rng.standard_normal((42, 1024)).astype(np.float16),
        "novel": rng.standard_normal((168, 1024)).astype(np.float16),
        "norm": rng.normal(0, 0.1, 1024).astype(np.float16),
        "head": rng.normal(0, 0.025, (2, 1024)).astype(np.float16),
        "eps": np.array(1e-6, np.float64),
    }


def example():
    rng = np.random.default_rng(784)
    sample = bank(True)
    return replace(
        sample, views=rng.standard_normal(sample.views.shape).astype(np.float32),
        prefix=rng.standard_normal(sample.prefix.shape).astype(np.float32),
    )


def reference(pack, training, seed, shuffled):
    layer = ToneAdapter(1024, seed=seed)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.002, weight_decay=0.01, foreach=False)
    order = np.random.default_rng(seed + 10000).permutation(len(training.pairs))
    ids = torch.from_numpy(training.pairs[order].flatten())
    h = torch.from_numpy(pack["train"])
    norm = torch.from_numpy(pack["norm"]).float()
    head = torch.from_numpy(pack["head"]).float()
    text = torch.from_numpy(training.join["text"])
    speech = torch.from_numpy(training.join["audio"])
    x = torch.from_numpy(training.bank.views)
    key = "shuffled" if shuffled else "target"
    labels = torch.from_numpy(training.join[key]).float()
    total = 0.0
    for row in ids.split(256):
        optimizer.zero_grad(set_to_none=True)
        out = layer(h[text[row]], x[speech[row]]).float()
        rms = torch.rsqrt(torch.mean(torch.pow(out, 2), dim=1, keepdim=True) + 1e-6)
        y = (out * rms * (1 + norm)).half()
        scores = F.linear(y.float(), head)
        margin = scores[:, 1] - scores[:, 0]
        loss = F.binary_cross_entropy_with_logits(margin, labels[row])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0, foreach=False)
        optimizer.step()
        total += float(loss.detach()) * len(row)
    return layer.state_dict(), total / len(ids)


def test_only_native_export_fields_and_exact_qwen_geometry():
    pack = export_pack()
    fit.validate_export(pack)
    for kw in (
        {"target": np.asarray(False)}, {"head": pack["head"].copy()[:1]},
        {"norm": pack["norm"].astype(np.float32)}, {"train": pack["train"][:-1]},
        {"p45": pack["p45"] * np.nan}, {"novel": pack["p45"]},
        {"eps": np.array([1e-6])}, {"eps": np.array(1e-5)}, {"eps": 1e-6},
        {"head": np.zeros((2, 1024), np.float16)},
    ):
        with pytest.raises(ValueError):
            fit.validate_export(pack | kw)
    with pytest.raises(ValueError):
        fit.prepare(pack, bank())


def test_native_plus_one_scaling_rounds_before_fp32_would_minus_go():
    pack = export_pack()
    pack["norm"][:] = 0
    pack["norm"][:2] = [-0.25, 0.25]
    pack["head"][:] = 0
    pack["head"][0, 0] = 0.5
    pack["head"][1, 1] = 2
    read = fit.Readout(pack)
    raw = torch.zeros(3, 1024, dtype=torch.float16)
    raw[1, :2] = torch.tensor([1.0, -2.0])
    raw[2] = -raw[1]
    x = raw.float().requires_grad_()
    expected = (x / (5 / 1024 + 1e-6) ** 0.5)
    factor = torch.ones(1024)
    factor[:2] = torch.tensor([0.75, 1.25])
    expected = (expected * factor).half().float()
    margin = read(x.half())
    assert margin.dtype == torch.float32
    assert torch.equal(margin, expected[:, 1] * 2 - expected[:, 0] / 2)
    assert torch.equal(read.normalized(raw).float(), expected)
    margin.sum().backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()
    assert read.head.grad is None and read.scale.grad is None
    with pytest.raises(ValueError):
        read(raw.float())


def test_complete_paired_schedule_preserves_sparse_rows_and_actor_alignment():
    pack = export_pack()
    sample = bank(True, {("t1", "TAI", "SAD")})
    tr = fit.prepare(pack, sample)
    assert tr.hidden is pack["train"]
    assert tr.source["rows"] == 1120 and tr.pairs.shape == (560, 2)
    assert not hasattr(tr, "novel") and not hasattr(tr, "p45")
    pairs = tr.pairs
    assert np.all(tr.join["text"][pairs[:, 0]] == tr.join["text"][pairs[:, 1]])
    for n, s in tr.join["audio"][pairs]:
        first, second = (sample.inventory.probes[i] for i in (n, s))
        assert first.key[:2] == second.key[:2] and (first.voice, second.voice) == ("NEU", "SAD")
    traces = []
    for seed in fit.SEEDS:
        orders = list(fit.permutations(pairs, seed))
        assert len(orders) == 12
        for permuted in orders:
            np.testing.assert_array_equal(np.sort(permuted.ravel()), np.arange(1120))
        traces.append(fit.fingerprint({"order": orders[0]}))
    assert len(set(traces)) == 3


@pytest.mark.parametrize("arm", ["absolute", "shuffled"])
def test_minibatch_training_matches_independent_adamw_without_using_held_data(arm):
    torch.set_num_threads(1)
    pack, sample = export_pack(), example()
    before = fit.fingerprint(pack), fit.bank_hash(sample)
    tr = fit.prepare(pack, sample)
    seed = 296311
    with patch.dict(fit.CFG, epochs=1):
        state, report = fit.train_one(tr, arm, seed)
    reference_state, loss = reference(pack, tr, seed, arm == "shuffled")
    assert report["epochs"][0]["steps"] == 5
    assert report["epochs"][0]["loss_per_available"] == pytest.approx(loss, abs=1e-6)
    assert report["reload_exact"] and report["base_parity"]
    assert report["available"] == len(tr.join["text"])
    for k, tensor in reference_state.items():
        np.testing.assert_allclose(state[k], tensor.numpy(), atol=2e-6, rtol=1e-5)
    assert before == (fit.fingerprint(pack), fit.bank_hash(sample))
    restored = fit.restore(state)
    assert not restored.training and all(not p.requires_grad for p in restored.parameters())
    assert sum(p.numel() for p in restored.parameters()) == 126976


def test_unavailable_examples_do_not_vary_the_minibatch_budget():
    torch.set_num_threads(1)
    b = example()
    codes = b.code.copy()
    codes[:2] = -1
    tr = fit.prepare(export_pack(), replace(b, code=codes))
    with patch.dict(fit.CFG, epochs=1):
        _, hard = fit.train_one(tr, "hard", fit.SEEDS[1])
        _, constant = fit.train_one(tr, "constant", fit.SEEDS[1])
    assert hard["available"] == 1120 and constant["available"] == 1280
    assert hard["initial"] == constant["initial"]
    assert hard["epochs"][0]["order"] == constant["epochs"][0]["order"]
    assert hard["epochs"][0]["steps"] == constant["epochs"][0]["steps"] == 5
    assert hard["state"] != constant["state"]


def test_invalid_checkpoints_and_disallowed_jobs_are_rejected():
    state = fit.state_arrays(ToneAdapter(1024))
    for change in (
        {"query": state["query"].astype(np.float16)},
        {"key_value": state["key_value"][:-1]},
        {"out": state["out"] * np.nan},
        {"bias": np.zeros(1024, np.float32)},
    ):
        with pytest.raises(ValueError):
            fit.restore(state | change)
    with pytest.raises(ValueError):
        fit.path_for("oracle", fit.SEEDS[0])
    with pytest.raises(ValueError):
        fit.path_for("absolute", 0)


def test_checkpoint_resume_and_binding_integrity(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    root = tmp_path.resolve()
    seed = fit.SEEDS[0]
    monkeypatch.setattr(fit, "WORK", root)
    monkeypatch.setattr(fit, "FIT", root / "fit.json")
    monkeypatch.setattr(fit, "ARMS", ("absolute", "relative"))
    monkeypatch.setattr(fit, "SEEDS", (seed,))
    monkeypatch.setitem(fit.CFG, "epochs", 1)
    tr = fit.prepare(export_pack(), example())
    binding = {"source": {"test": 1}, "training": tr.source}
    fit.fit(tr, binding, arm="absolute")
    path = fit.path_for("absolute", seed)
    with pytest.raises(ValueError):
        fit.collect(binding, tr)
    with pytest.raises(FileExistsError):
        fit.save_once(path, {}, {})
    with patch.object(fit, "train_one", wraps=fit.train_one) as run:
        fit.fit(tr, binding)
        assert run.call_count == 1
        assert run.call_args.args[1:] == ("relative", seed)
    proof = fit.collect(binding, tr)
    assert fit.collect(binding) == proof
    info = proof["jobs"]["absolute"][0]
    with pytest.raises(ValueError):
        fit.read_job("absolute", seed, binding | {"source": {"test": 2}})
    with pytest.raises(ValueError):
        fit.read_job("absolute", seed, binding, "0" * 64)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        fit.read_job("absolute", seed, binding, info["sha"])
