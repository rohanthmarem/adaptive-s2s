import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import v6_decoder_scale as scale
from scripts import v6_decoder_scale_gpu as gpu
from scripts import v6_reply_corpus as base


class LargerDecoder(unittest.TestCase):
    def test_preserve_schedule_protocol_and_splits(self):
        source = deepcopy(base.PLAN)
        cfg = gpu.configure(source, scale.PLAN)
        self.assertEqual(source, base.PLAN)
        self.assertEqual(cfg["cohort"], base.PLAN["cohort"])
        self.assertEqual(
            cfg["training"] | {"micro_pairs": 2, "vocab_chunk": 64}, base.PLAN["training"]
        )
        self.assertEqual(cfg["decoding"] | {"batch": 8}, base.PLAN["decoding"])
        self.assertEqual(cfg["frozen"]["embedding_dimension"], 4096)
        self.assertEqual(cfg["frozen"]["audio_start_pad_end"], [248070, 248076, 248071])
        self.assertEqual(gpu.gpu.required("language", cfg), {"language", "small"})

    def test_controls_arm_order_precision_and_seed_are_fixed(self):
        for field, key, bad in [
            ("backbone", "attention", "eager"),
            ("backbone", "weights", "int8"),
            ("backbone", "vocabulary", 246000),
            ("training", "micro_pairs", 2),
            ("training", "batch", 8),
            ("training", "seed", 0),
        ]:
            variant = deepcopy(scale.PLAN)
            variant[field][key] = bad
            with self.assertRaises(ValueError):
                gpu.configure(base.PLAN, variant)
        for field in ("arms", "controls"):
            variant = deepcopy(scale.PLAN)
            variant[field].reverse()
            with self.assertRaises(ValueError):
                gpu.configure(base.PLAN, variant)

    def test_verify_weights_and_index_mapping_before_loading(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = folder / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "text_config": {
                            "hidden_size": 4096,
                            "vocab_size": 248320,
                            "num_hidden_layers": 32,
                            "attention_dropout": 0,
                        }
                    }
                )
            )
            shard = folder / "model.safetensors"
            shard.write_bytes(b"frozen")
            index = folder / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"head": shard.name}}))
            spec = scale.MODEL | {
                "revision": folder.name,
                "model_files": {shard.name: gpu.gpu.qa.digest(shard)},
            }
            tokens = {"metadata": {x.name: gpu.gpu.qa.digest(x) for x in (config, index)}}
            self.assertEqual(len(gpu.check_snapshot(folder, spec, tokens)), 3)
            index.write_text(json.dumps({"weight_map": {"head": "other"}}))
            with self.assertRaises(ValueError):
                gpu.check_snapshot(folder, spec, tokens)
            tokens["metadata"][index.name] = gpu.gpu.qa.digest(index)
            with self.assertRaises(ValueError):
                gpu.check_snapshot(folder, spec, tokens)


class DecoderLaunch(unittest.TestCase):
    def test_public_payload_and_pinned_packages(self):
        from scripts import run_v6_decoder_scale as runner

        inputs = runner.files(scale.base())
        arrays = {k for k, v in inputs.items() if v.suffix == ".npz"}
        self.assertEqual(
            arrays,
            {f"{part}_{arm}.npz" for part in base.PLAN["cohort"] for arm in ("language", "small")},
        )
        self.assertEqual(
            set(inputs) - arrays - {k for k in inputs if k.endswith(".py")},
            {"inputs.json", "tokens.json", "scale.json", "plan.json"},
        )
        cmd = [
            "colab-pool",
            "run",
            "--account",
            "auto",
            "--gpu",
            "T4",
            "--pip",
            "transformers==5.27.1",
        ]
        result = runner.runtime(cmd)
        self.assertEqual(result[3], "auto")
        self.assertEqual(result[5], "L4")
        expected = {k + "==" + v for k, v in scale.MODEL["libraries"].items()}
        self.assertEqual(set(result[7].split()), expected)
        self.assertEqual(cmd[5], "T4")
        with self.assertRaises(ValueError):
            runner.runtime(result)
        with self.assertRaises(ValueError):
            runner.runtime([x if x != "auto" else "mac" for x in cmd])

    def test_reject_path_traversal_or_alias(self):
        from scripts import run_v6_decoder_scale as runner

        for item in ("../reply", "a" * 31, "B" * 32, "-".join(["aaaa"] * 8)):
            with self.assertRaises(ValueError):
                runner.result(item)

    def test_gate_requires_shuffle_timing_script_and_both_decoder_checks(self):
        from scripts.v6_decoder_scale_report import gate

        ranks = {"script": {"one": {"both": 1}, "two": {"both": 2}}}
        summary = {"paired": deepcopy(ranks), "shuffled": deepcopy(ranks)}
        term = {"delta": 0.05, "interval": [0.001, 0.1]}
        effects = {
            key: {"primary": {"both": deepcopy(term), "free": deepcopy(term)}}
            for key in ("shuffled", "timing", "paired_08")
        }
        self.assertTrue(gate(summary, effects)["passed"])
        for key, name, metric, value in (
            ("shuffled", "both", "delta", 0.049),
            ("shuffled", "both", "interval", [0, 0.1]),
            ("timing", "both", "interval", [-0.01, 0.1]),
            ("paired_08", "both", "delta", 0),
            ("paired_08", "free", "delta", -0.01),
        ):
            variant = deepcopy(effects)
            variant[key]["primary"][name][metric] = value
            self.assertFalse(gate(summary, variant)["passed"])
        summary["shuffled"]["script"]["two"]["both"] = 3
        self.assertFalse(gate(summary, effects)["passed"])
