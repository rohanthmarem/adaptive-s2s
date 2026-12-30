import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import run_v6_prefix_reuse as job
from scripts import v6_prefix_reuse as reuse


RUN = "a" * 32


class RegistrationTests(unittest.TestCase):
    def test_uses_frozen_p46_base_and_registered_worker(self):
        from scripts import run_v6_free_reply as p46

        self.assertEqual((job.MODEL, job.BASE, job.CONFIG, job.SEALED), (p46.MODEL, p46.BASE, p46.CONFIG, p46.SEALED))
        self.assertEqual(job.PINS["dev.npz"], p46.ASSETS["dev.npz"])
        self.assertEqual(job.sha(job.PLAN), job.PROTOCOL)
        plan = json.loads(job.PLAN.read_bytes())
        self.assertEqual(job.BUDGET, plan["schedule"]["budget_seconds_max"])
        self.assertEqual(set(job.RUNTIME.values()), {
            plan["sources"]["inspected_cache_sha256"], plan["sources"]["inspected_model_sha256"],
        })
        for k, v in job.LOCAL.items():
            self.assertEqual(job.sha(job.HERE.parent / k), v, k)
        for k, v in job.PINS.items():
            if k.endswith(".py"):
                self.assertEqual(job.sha(job.FILES[k]), v, k)


def synthetic(rows):
    lengths, selected, info = reuse._select(rows, job.MODEL["stops"])
    cut, first, other = selected[0]
    pairs = []
    for j, index in enumerate((first, other)):
        pairs.append({
            "orders": ["AB" if (j + i) % 2 == 0 else "BA" for i in range(3)],
            "A_ns": [20] * 3, "B_ns": [17] * 3, "fork_ns": [3] * 3,
            "A_total_ns": 21, "B_total_ns": 18, "prompt_tokens": int(lengths[index]),
            "A_tokens": 1, "B_tokens": 1, "A_stop": reuse.STOPS[0], "B_stop": reuse.STOPS[1],
            "first_mismatch": 0, "matching_tokens": 0, "union_tokens": 1, "contexts": 1,
            "compared_logits": reuse.VOCAB, "outside_tolerance": 1, "max_abs": 0.25, "max_normalized": 2.0,
        })
    histories = [{
        "prefix_tokens": cut, "prefill_ns": 90, "ready_ns": 100, "recurrent_element_bytes": 4,
        "resident_bytes": 12 * 2 * 256 * cut * 2 + 18 * (6144 * 4 * 2 + 16 * 128 * 128 * 4 + 8),
        "partial_tokens": 1, "replay_tokens": 1, "interrupted": False, "partial_ns": 12, "replay_ns": 13,
        "pairs": pairs, "controls": dict.fromkeys(reuse.CONTROLS, True),
    }]
    return {
        "study": "D35", "selection": info, "budget_s": job.BUDGET,
        "upload_ns": 1, "warmup_ns": 100, "warmup_forwards": 3, "forward_calls": 18,
        "wall_ns": 1000, "histories": histories, "summary": reuse._summary(histories),
    }


class ControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.files = tmp / "staged"
        self.files.mkdir()
        files = {k: self.files / k for k in job.FILES}
        for name, path in files.items():
            if name.endswith(".py"):
                path.write_text(name)
        s, e = reuse.START, reuse.STOPS[0]
        rows = np.array([[s, 1, e, s, 2, e, s, 3, e, s, i, e, s, 4] for i in (5, 6)], np.int64)
        self.rows = rows
        unused = dict.fromkeys(("cue", "current", "prior", "direct", "permission", "ids"), np.array([None]))
        np.savez(files["dev.npz"], plain=rows, **unused)
        pins = {k: job.sha(files[k]) for k in job.PINS}
        self.enterContext(patch.multiple(
            job, HERE=files[job.HERE.name], FILES=files, PINS=pins, ROOT=tmp / "private", RESULT=tmp / "result.json",
            RUNTIME={"v6_prefix_reuse.py": pins["v6_prefix_reuse.py"]},
        ))
        self.enterContext(patch.multiple(reuse, POPULATION=(2, 14, 28, 14), HISTORIES=1))
        self.enterContext(patch.object(job, "signature", side_effect=lambda key: job.header(key, job.sha(job.HERE))))
        self.enterContext(patch.object(job, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=RUN))))
        self.enterContext(patch.dict(os.environ))
        self.execute = self.enterContext(patch("scripts.v6_study_job.execute", side_effect=self.remote))
        self.output = job.folder(RUN)

    def remote(self, cmd):
        base = Path(cmd[cmd.index("--upload") + 1].split(":/content/")[0]).parent.resolve()
        self.assertEqual({p.name for p in base.iterdir()}, {*job.FILES, "source.json", "colab_entry.py"})
        self.assertEqual(cmd[cmd.index("--timeout") + 1], "900")
        self.assertEqual(cmd[-6:], ["--job", RUN, "--study", job.STUDY, "--source", job.sha(base / "source.json")])
        cuda = SimpleNamespace(get_device_name=lambda: "Tesla T4", max_memory_allocated=lambda: 2**31)
        run = Mock(return_value=synthetic(self.rows))
        hashes = Mock(side_effect=[job.BASE, job.BASE])
        modules = {
            "torch": SimpleNamespace(__version__="2.10.0+cu128", cuda=cuda),
            "transformers": SimpleNamespace(__file__=base / "__init__.py", __version__=job.MODEL["transformers"]),
            "v6_prefix_reuse": SimpleNamespace(__file__=base / "v6_prefix_reuse.py", run=run),
            "v6_reply_reduction": SimpleNamespace(__file__=base / "v6_reply_reduction.py", model_hash=hashes),
            "scripts": None,
        }
        clock = SimpleNamespace(perf_counter_ns=Mock(side_effect=[0, 1, 100, 2000]))
        with (
            patch.dict(sys.modules, modules), patch.object(job, "load_model", return_value="base"),
            patch.object(job, "time", clock),
        ):
            job.worker(RUN, job.STUDY, cmd[-1], base, base / "results")
        self.assertEqual(hashes.call_count, 2)
        self.assertEqual(run.call_args.args[0], "base")
        np.testing.assert_array_equal(run.call_args.args[1], self.rows)
        self.assertEqual(run.call_args.kwargs, {"stops": job.MODEL["stops"], "budget_s": 300})
        for path in (base / "results").iterdir():
            shutil.copyfile(path, self.output / path.name)

    def test_preview_stages_only_plain_archive_and_the_three_flat_sources(self):
        self.assertEqual(set(job.FILES), {
            "run_v6_prefix_reuse.py", "v6_prefix_reuse.py", "v6_reply_reduction.py", "dev.npz",
        })
        job.main(["--preview"])
        self.execute.assert_not_called()
        self.assertFalse(job.ROOT.exists())
        np.testing.assert_array_equal(job.plain(job.FILES["dev.npz"]), self.rows)

    def test_changed_launch_arguments_rejected_before_execution(self):
        from scripts import v6_frozen_job

        stage = v6_frozen_job.stage
        with patch.object(v6_frozen_job, "stage", side_effect=lambda *args: stage(*args) + ["--unregistered"]):
            with self.assertRaisesRegex(ValueError, "launch"):
                job.launch(False)
        self.execute.assert_not_called()

    def test_scope_and_changed_source_rejected(self):
        for invalid in ("", "A" * 32, "f" * 31, "../" + RUN, None):
            with self.assertRaises(ValueError):
                job.folder(invalid)
        source = self.files / "source.json"
        job.write(source, job.signature(RUN))
        digest = job.sha(source)
        job.verify(self.files, RUN, job.STUDY, digest)
        for args in (("b" * 32, job.STUDY, digest), (RUN, "free_reply", digest), (RUN, job.STUDY, "0" * 64)):
            with self.assertRaises(ValueError):
                job.verify(self.files, *args)
        job.FILES["v6_prefix_reuse.py"].write_bytes(b"edited")
        with self.assertRaises(ValueError):
            job.verify(self.files, RUN, job.STUDY, digest)

    def test_changed_development_asset_or_target_key_cannot_enter(self):
        path = job.FILES["dev.npz"]
        np.savez(path, plain=self.rows, targets=self.rows)
        with self.assertRaises(ValueError):
            job.plain(path)
        with patch.dict(job.PINS, {"dev.npz": job.sha(path)}), self.assertRaises(ValueError):
            job.plain(path)

    def test_numerical_mismatch_keeps_raw_proof_and_freezes_only_aggregates(self):
        job.main(["--launch"])
        self.execute.assert_called_once()
        self.assertFalse(job.RESULT.exists())
        report = self.output / "receipt.json"
        original = report.read_bytes()
        job.main(["--freeze", RUN])
        saved = json.loads(job.RESULT.read_bytes())
        self.assertEqual(saved["summary"]["status"], "numerical_mismatch")
        self.assertFalse(saved["summary"]["speedup"])
        self.assertEqual(saved["clocks"]["wall_ns"], 1000)
        self.assertEqual(saved["run"]["elapsed_ns"], 2000)
        self.assertNotIn("histories", saved)
        self.assertEqual(original, report.read_bytes())
        with self.assertRaises(FileExistsError):
            job.freeze(RUN)
        with self.assertRaises(FileExistsError):
            job.launch(False)
        with patch("scripts.v6_prosem.committed", side_effect=ValueError("not committed")), self.assertRaises(ValueError):
            job.main(["--verify"])
        with patch("scripts.v6_prosem.committed", side_effect=job.sha) as commit:
            job.main(["--verify"])
            commit.assert_called_once_with(job.RESULT)
            saved["summary"]["speedup"] = True
            job.RESULT.write_bytes(job.encode(saved))
            with self.assertRaises(ValueError):
                job.main(["--verify"])

    def test_structural_replay_even_after_redigest(self):
        job.launch(False)
        complete = self.output / "complete.json"
        record = json.loads(complete.read_bytes())
        for key, value in (
            ("device", "A100"), ("peak_bytes", 0), ("load_ns", 1500), ("elapsed_ns", 901 * 10**9),
            ("job", "b" * 32), ("source", "0" * 64), ("receipt", "0" * 64), ("backbone", "0" * 64),
            ("text", "unexpected"),
        ):
            complete.write_bytes(job.encode(record | {key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                job.replay(RUN)
        report = self.output / "receipt.json"
        data = json.loads(report.read_bytes())
        data["histories"][0]["controls"]["first_reply_replay"] = False
        report.write_bytes(job.encode(data))
        complete.write_bytes(job.encode(record | {"receipt": job.sha(report)}))
        with self.assertRaisesRegex(ValueError, "controls"):
            job.freeze(RUN)
        self.assertFalse(job.RESULT.exists())
