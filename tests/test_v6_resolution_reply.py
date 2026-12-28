import unittest
from copy import deepcopy

import numpy as np
import torch

from scripts import run_v6_resolution_reply as bench
from scripts import v6_resolution_reply_gpu as worker


class EncoderTreatments(unittest.TestCase):
    def test_matched_arms_and_controls(self):
        config = bench.PLAN
        self.assertEqual(worker.assignment("random"), ("ordered", "shuffled"))
        self.assertEqual(worker.assignment("timing"), ("ordered", "timing"))
        for name in ("ordered", "mean", "shuffled", "wide", "continued", "small", "reversed"):
            self.assertEqual(worker.assignment(name), (name, "paired"))
        with self.assertRaises(ValueError):
            worker.assignment("test")
        self.assertEqual(len(worker.output_names(config)), 19)
        self.assertEqual(len(set(worker.output_names(config))), 19)
        self.assertIn("text_random", worker.output_names(config))

    def test_aliases_keep_lengths_and_values(self):
        eps = np.ones((3, 2, 772), np.float32)
        data = worker.renamed("wide", {"wide": eps}, 768)
        self.assertEqual(set(data), {"small"})
        self.assertEqual(data["small"].dtype, torch.float32)
        self.assertTrue(np.array_equal(data["small"].numpy(), eps))
        for bad in (
            {"wide": eps[:, :, :-1]},
            {"small": eps},
            {"wide": eps, "label": eps},
            {"wide": eps.astype(float)},
        ):
            with self.assertRaises(ValueError):
                worker.renamed("wide", bad, 768)
        self.assertTrue(
            torch.equal(data["small"], worker.renamed("ordered", {"small": eps}, 768)["small"])
        )

    def test_settings_are_local(self):
        cfg = deepcopy(bench.base.scale.corpus.PLAN)
        copy_before = deepcopy(cfg)
        out = worker.settings_for(cfg, "ordered", 768)
        self.assertEqual(out["widths"]["small"], 768)
        self.assertEqual(cfg, copy_before)
        self.assertNotEqual(cfg["widths"], out["widths"])
        for name, n in (("unknown", 320), ("wide", 320), ("continued", 768), ("timing", 384)):
            with self.assertRaises(ValueError):
                worker.settings_for(cfg, name, n)


def test_all_train_then_commit_before_scoring(tmp_path, monkeypatch):
    from test_reply_lora import toy
    from test_v6_reply import synthetic_inputs

    from scripts import v6_resolution_reply_report as report

    sample = toy()
    config = deepcopy(sample.config)
    config.num_hidden_layers = 4
    config.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    torch.manual_seed(205)
    model = type(sample)(config).eval().requires_grad_(False)
    weights = deepcopy(model.state_dict())
    base = deepcopy(bench.base.scale.corpus.PLAN)
    base["frozen"].update(
        embedding_dimension=32, projector_hidden=16, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    base["training"].update(
        epochs=2, lr=0.003, batch_pairs=1, micro_pairs=1, wiring={"pairs": 1, "steps": 5}
    )
    base["widths"] = dict.fromkeys(base["widths"], 2)
    base["labels"] = ["n", "e"]
    base["decoding"].update(max_new_tokens=3, batch=2)
    manifest = synthetic_inputs(tmp_path, base)
    adapter = deepcopy(bench.base.PLAN)
    adapter["train"]["lr"] = 0.003
    adapter["studies"]["small"].update(blocks=4, full=1, micro_pairs=1, batch=2)
    settings = worker.tuning.configure(base, bench.base.scale.PLAN, adapter, "small")
    plan = deepcopy(bench.PLAN)
    plan["eval_widths"] = dict.fromkeys(worker.FAMILIES, 2)
    slots = {"parts": {}}
    for split, source in manifest["inputs"].items():
        small = source["data"]["small"]
        files = {}
        for name in ("ordered", "mean", "shuffled", "reversed"):
            path = tmp_path / f"{split}_{name}.npz"
            path.write_bytes((tmp_path / small["file"]).read_bytes())
            files[name] = small | {"file": path.name}
        slots["parts"][split] = files
    output = tmp_path / "trial"
    output.mkdir()
    access = worker.load

    def observed(root, packed, part, name):
        if part == "test":
            assert {p.stem for p in output.glob("*.pt")} == set(worker.FAMILIES)
        return access(root, packed, part, name)

    monkeypatch.setattr(worker, "load", observed)
    record = worker.experiment(model, (plan, adapter, settings, manifest, slots), tmp_path, output)
    assert set(record["arms"]) == set(worker.FAMILIES)
    assert record["wiring"]["exact_disable"]
    assert all(torch.equal(x, weights[key]) for key, x in model.state_dict().items())
    assert not any(m._forward_hooks for m in model.modules())
    assert not any(p.grad is not None for p in model.parameters())
    assert len(list(output.iterdir())) == 35
    for key in plan["training"]:
        report.tuned.weights(output / (key + ".pt"), record["arms"][key])
    for key in worker.output_names(plan):
        with np.load(output / (key + ".npz"), allow_pickle=False) as archive:
            assert archive["logp"].shape == (2, 2)
            assert np.isfinite(archive["logp"]).all()
            if key.startswith("text_"):
                np.testing.assert_array_equal(archive["logp"][0], archive["logp"][1])
    with np.load(output / "ordered.npz") as first, np.load(output / "mean.npz") as second:
        for name in first.files:
            np.testing.assert_array_equal(first[name], second[name])
