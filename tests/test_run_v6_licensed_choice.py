import ast
import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import run_v6_licensed_choice as job
from scripts import run_v6_rule_transfer as previous
from scripts import v6_licensed_choice as panel
from scripts import v6_reversal_inputs as chat

JOB = "ac" * 16


class Tokenizer:
    def __init__(self):
        self.vocab = {"Go": 10533, "Would": 27083}
        self.text = {}

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected BOS")
        edges = [0]
        for block in re.finditer(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.S):
            edges.extend(block.span(1))
        edges.append(len(text))
        offsets = list(zip(edges[:-1], edges[1:], strict=True))
        ids = []
        for start, end in offsets:
            s = text[start:end]
            ids.append(self.vocab.setdefault(s, len(self.vocab) + 1))
            self.text[ids[-1]] = s
        return SimpleNamespace(ids=ids, offsets=offsets)

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Unexpected loss")
        return "".join(self.text[x] for x in ids)


class Template:
    def render(self, *, messages, add_generation_prompt, enable_thinking):
        if not add_generation_prompt or enable_thinking:
            raise AssertionError("Unexpected template switches")
        return chat.render(tuple((v["role"], v["content"]) for v in messages))


def matrices():
    return {k: np.full((seeds, 126), i / 4, np.float32) for i, (k, seeds) in enumerate(job.ARMS.items())}


class Prepare(unittest.TestCase):
    def test_exact_prompt_order_masks_and_all_three_inputs_without_fallback(self):
        tokenizer = Tokenizer()
        table, budget = job.encode(tokenizer, Template())
        self.assertEqual(set(table), {"ids", "prior", "current", "cue"})
        self.assertEqual(table["ids"].shape, (126, 192))
        self.assertEqual(budget["tokens"], 126 * 5)
        self.assertEqual(budget["backbone_tokens"], 2 * (126 + 16) * 5)
        self.assertEqual(budget["backbone_calls"], 18)
        self.assertEqual(budget["cues"], [42, 42, 42])
        for i, prompt in enumerate(panel.blind()):
            ids = table["ids"][i]
            self.assertEqual(tokenizer.decode(ids[ids >= 0], skip_special_tokens=False), chat.render(prompt))
            for name, j in (("prior", 1), ("current", 3)):
                span = ids[table[name][i]]
                self.assertEqual(tokenizer.decode(span, skip_special_tokens=False), prompt[j][1])
            text = prompt[-1][1]
            code = 0 if "delivery: neutral" in text else 1 if "delivery: sad" in text else 2
            self.assertEqual(table["cue"][i], code)
        self.assertEqual(sum(x.nbytes for x in table.values()), 242928)

    def test_template_augmentation_or_bad_numeric_packet_fails(self):
        with patch.object(Template, "render", return_value="unexpected"):
            with self.assertRaises(ValueError):
                job.encode(Tokenizer(), Template())
        table, _ = job.encode(Tokenizer(), Template())
        for replacement in (
            {"target": np.zeros(126)}, {"cue": np.zeros(126, dtype=np.int64)},
            {"ids": table["ids"].astype(np.int32)}, {"current": table["prior"]},
            {"ids": table["ids"][:, :-1]}, {"ids": np.repeat(table["ids"][:1], 126, axis=0)},
        ):
            with self.assertRaises(ValueError):
                job.budget(table | replacement)

    def test_preparation_immutable_header_binds_bytes_and_row_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            self.enterContext(patch.object(job, "ROOT", root / "local"))
            self.enterContext(patch.object(job, "INPUTS", root / "inputs.json"))
            proof = {"worker": job.digest(job.worker_source()), "sources": {"path": "f" * 64}}
            self.enterContext(patch.object(job, "provenance", return_value=proof))
            self.enterContext(patch("scripts.v6_prosem.committed", side_effect=job.sha))
            table, report = job.encode(Tokenizer(), Template())
            self.enterContext(patch.object(job, "pinned_table", return_value=(table, report)))
            manifest = job.prepare()
            self.assertEqual(job.prepare(), manifest)
            meta = job.signature(JOB)
            self.assertEqual(meta["inputs"], job.sha(job.INPUTS))
            self.assertEqual(meta["files"]["prompts.npz"], manifest["table"]["sha"])
            path = job.ROOT / "prompts.npz"
            alternative = job.packed({k: v[::-1].copy() for k, v in table.items()})
            path.write_bytes(alternative)
            with self.assertRaises(ValueError):
                job.signature(JOB)
            with self.assertRaises(ValueError):
                job.prepare()
            self.assertEqual(path.read_bytes(), alternative)
            path.write_bytes(job.packed(table))
            job.INPUTS.write_bytes(job.json_bytes(manifest | {"extra": True}))
            with self.assertRaises(ValueError):
                job.signature(JOB)

    def test_blind_worker_contains_no_local_imports_or_panel_metadata(self):
        code = job.worker_source()
        body = ast.parse(code)
        self.assertIn("worker", {v.name for v in body.body if isinstance(v, ast.FunctionDef)})
        for phrase in (b"scripts.", b"licensed", b"appointment", b"calendar", b"meeting",
                       b"CREMA", b"choice_inputs", b"experiments/", b".fit(", b"train.npz", b"outputs.json"):
            self.assertNotIn(phrase, code)
        meta = job.header(JOB, job.digest(code), "e" * 64, "7" * 64)
        self.assertEqual(set(meta), {"study", "job", "files", "trainer", "inputs", "tokenizer", "model"})
        self.assertEqual({k for k in meta["files"] if not k.endswith(".py")},
                         {"prompts.npz", "readers.pt", "reader.pt"})
        self.assertEqual(meta["files"]["readers.pt"], previous.ASSETS["readers.pt"])
        self.assertEqual(meta["files"]["reader.pt"],
                         json.loads(previous.PRED.read_bytes())["record"]["outputs"]["reader.pt"])
        self.assertEqual(job.BASE, previous.BASE)
        self.assertEqual(job.CONFIG, previous.CONFIG)
        for name, pin in job.CODE.items():
            self.assertEqual(job.sha(previous.FILES[name]), pin)
        for bad in ("", JOB + "1", JOB.upper(), "../" + JOB, "a" * 31):
            with self.assertRaises(ValueError):
                job.folder(bad)

    def test_stage_only_exact_files_and_detect_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            work = root / "stage"
            work.mkdir()
            targets = root / "destination"
            files = {k: root / k for k in (job.WORKER, "prompts.npz", "readers.pt", "reader.pt", "src/mod.py")}
            for k, path in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(k.encode())
            with patch.object(job, "CODE", {"src/mod.py": job.sha(files["src/mod.py"])}), patch.object(
                job, "STATES", {k: job.sha(v) for k, v in files.items() if k.endswith(".pt")}
            ):
                meta = job.header(JOB, job.sha(files[job.WORKER]), "f" * 64, job.sha(files["prompts.npz"]))
                cmd = job.stage(work, targets, meta, files)
                self.assertEqual(cmd[:6], ["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
                self.assertEqual(cmd.count("--upload"), 6)
                source = job.sha(targets / "source.json")
                self.assertEqual(job.verify(work, JOB, job.STUDY, source), meta)
                marker = work / "source.json"
                marker.write_bytes(job.json_bytes(meta | {"target": "extra"}))
                with self.assertRaises(ValueError):
                    job.verify(work, JOB, job.STUDY, job.sha(marker))
                marker.write_bytes(job.json_bytes(meta))
                item = work / "src/mod.py"
                item.unlink()
                item.symlink_to(files["src/mod.py"])
                with self.assertRaises(ValueError):
                    job.verify(work, JOB, job.STUDY, source)
                item.unlink()
                item.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    job.verify(work, JOB, job.STUDY, source)


class Verification(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(job, "ROOT", Path(directory.name).resolve()))
        self.dest = job.folder(JOB)
        self.dest.mkdir(parents=True)
        self.meta = job.header(JOB, job.digest(job.worker_source()), "5" * 64, "7" * 64)
        self.enterContext(patch.object(job, "signature", return_value=self.meta))
        (self.dest / "source.json").write_bytes(job.json_bytes(self.meta))
        self.write(matrices())

    def write(self, values):
        stream = io.BytesIO()
        np.savez(stream, **values)
        payload = stream.getvalue()
        (self.dest / "outputs.npz").write_bytes(payload)
        self.record = job.receipt(
            self.meta, job.digest(payload), "Tesla T4", "2.14.1+cu130", 123456, 74.0,
            {"init": 30.0, "first": 18.0, "replay": 22.0}, "c" * 64,
        )
        self.complete = self.dest / "complete.json"
        self.complete.write_bytes(job.json_bytes(self.record))

    def test_roundtrip_is_local_and_preserves_all_arms_and_dtypes(self):
        proof, scores = job.verified(JOB)
        self.assertEqual(proof["record"], self.record)
        self.assertEqual(proof["job"], JOB)
        self.assertEqual(set(scores), {"attention", "mean", "shuffled", "reader", "base"})
        self.assertEqual(sum(v.nbytes for v in scores.values()), 6552)
        for k, v in matrices().items():
            np.testing.assert_array_equal(scores[k], v, strict=True)

    def test_mutated_receipt_or_source_fails(self):
        for edit in (
            {"replay": 1}, {"unchanged": False}, {"model_sha": "a" * 64}, {"tap": 21},
            {"study": "foreign"}, {"job": "a" * 32}, {"source": "a" * 64}, {"device": "A100"},
            {"seeds": [1, 2, 3]}, {"row_order": "2" * 64}, {"training_steps": 1},
            {"outputs": {}}, {"seconds": 20}, {"peak_bytes": True}, {"passes": 1},
            {"timing": {"init": 12}}, {"other": []}, {"transformers": "1.0.0"},
        ):
            self.complete.write_bytes(job.json_bytes(self.record | edit))
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                job.verified(JOB)
        wrong = copy.deepcopy(self.meta)
        wrong["files"]["reader.pt"] = "e" * 64
        (self.dest / "source.json").write_bytes(job.json_bytes(wrong))
        self.complete.write_bytes(job.json_bytes(self.record | {"source": job.digest(job.json_bytes(wrong))}))
        with self.assertRaises(ValueError):
            job.verified(JOB)

    def test_output_hash_and_exact_directory(self):
        extra = self.dest / "other"
        extra.write_bytes(b"foreign")
        with self.assertRaises(ValueError):
            job.verified(JOB)
        extra.unlink()
        data = self.dest / "outputs.npz"
        mirror = self.dest.parent / "mirror.npz"
        data.rename(mirror)
        data.symlink_to(mirror)
        with self.assertRaises(ValueError):
            job.verified(JOB)
        data.unlink()
        data.write_bytes(mirror.read_bytes() + b"x")
        with self.assertRaises(ValueError):
            job.verified(JOB)

    def test_valid_hash_cannot_hide_malformed_scores(self):
        values = matrices()
        for delta in (
            {"reader": values["reader"][:, :-1]},
            {"attention": values["attention"][:1]},
            {"base": values["base"].astype(np.float64)},
            {"mean": np.full_like(values["mean"], np.nan)},
            {"shuffled": np.full_like(values["shuffled"], np.inf)},
            {"extra": values["base"]},
        ):
            self.write(values | delta)
            with self.assertRaises(ValueError):
                job.verified(JOB)
        self.write({k: v for k, v in values.items() if k != "reader"})
        with self.assertRaises(ValueError):
            job.verified(JOB)

    def test_replay_checks_values_not_only_valid_shapes(self):
        first = matrices()
        second = matrices()
        job.replayed(first, second)
        second["reader"][1, 5] += 0.01
        with self.assertRaises(ValueError):
            job.replayed(first, second)
        second = matrices()
        second["attention"][0, 0] = -0.0
        with self.assertRaises(ValueError):
            job.replayed(first, second)


if __name__ == "__main__":
    unittest.main()
