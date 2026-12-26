from __future__ import annotations

import json
import math
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import decode_opening_smoke as smoke


def simulated(job, trial):
    times = [*trial.tokens["token_times"], trial.tokens["total_s"]]
    start = 2 if job["mode"] == "comma" else 1
    bonus = start + job["accepted"]
    advance = times[bonus] - times[start]
    for i in range(start + 1, len(times)):
        times[i] = times[start] if i <= bonus else times[i] - advance
    return {
        **{k: job[k] for k in ("index", "drafted", "accepted", "removed", "generated")},
        "mode": smoke.MODES.index(job["mode"]),
        "valid": True,
        "text_equal": True,
        "pieces_equal": True,
        "setup_s": 0.001,
        "prime_s": trial.tokens["prime_s"],
        "verification_s": 0.001 if job["drafted"] else 0.0,
        "rollback_s": 0.0001 if job["removed"] else 0.0,
        "steps": job["generated"] - job["accepted"] - 1,
        "times": times,
        "total_s": times[-1],
    }


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.payload, cls.trials = smoke.plan()
        cls.jobs = cls.plan["jobs"]
        cls.rows = [simulated(j, cls.trials[j["case"]]) for j in cls.jobs]

    def test_reference_inputs(self):
        self.assertEqual(len(self.jobs), 25)
        self.assertEqual(len({j["case"] for j in self.jobs}), 4)
        self.assertEqual(self.plan["payload_sha256"], smoke.key(self.payload))
        for job, line in zip(self.jobs, self.payload.splitlines(), strict=True):
            index, kind, prefix, tail, a, b, text, pieces, drafted, accepted = line.split()
            self.assertEqual(smoke.key(bytes.fromhex(a + b).decode()), job["prompt_sha256"])
            self.assertEqual(smoke.MODES[int(kind)], job["mode"])
            self.assertEqual((text, pieces), (job["text_sha256"], job["pieces_sha256"]))
            self.assertEqual(
                tuple(map(int, (index, prefix, tail, drafted, accepted))),
                tuple(job[k] for k in ("index", "prefix", "suffix", "drafted", "accepted")),
            )
            self.assertLessEqual(max(int(prefix), int(tail)), 256)

    def test_forced_and_natural_rollback(self):
        forced = [j for j in self.jobs if j["mode"].startswith("reject")]
        self.assertEqual(sorted((j["accepted"], j["removed"]) for j in forced), [(0, 4), (1, 3), (2, 2), (3, 1)])
        self.assertEqual(
            Counter((j["drafted"], j["accepted"]) for j in self.jobs if j["mode"] in ("early", "comma")),
            Counter({(0, 0): 2, (4, 0): 1, (4, 1): 1, (4, 4): 1, (3, 0): 1, (3, 3): 1}),
        )

    def test_scorer(self):
        report = smoke.summarize(self.plan, self.trials, self.rows)
        self.assertEqual((report["passed"], report["warmups"]), (25, 3))
        self.assertEqual(len(report["draft"]), 10)
        self.assertTrue(all(v["content_ms"] == 0 for v in report["armed_minus_plain"]))
        for job, row in zip(self.jobs, self.rows, strict=True):
            if not job["drafted"]:
                trial = self.trials[job["case"]]
                scores = smoke.replay(trial, row)
                self.assertAlmostEqual(scores["content_ms"], trial.metrics["content_word_ms"])
                self.assertAlmostEqual(scores["onset_ms"], trial.metrics["onset_ms"])
        self.assertTrue(any(v["content_saved_vs_armed_ms"] > 0 for v in report["draft"]))

    def test_fixed_cost(self):
        rows = [
            {**row, "times": [t + 0.032 for t in row["times"]], "total_s": row["total_s"] + 0.032}
            if row["mode"] == 1
            else row
            for row in self.rows
        ]
        scores = smoke.summarize(self.plan, self.trials, rows)
        for change in scores["armed_minus_plain"]:
            self.assertAlmostEqual(change["onset_ms"], 32)
            self.assertAlmostEqual(change["content_ms"], 32)

    def test_failure_stops(self):
        job, row = next((j, r) for j, r in zip(self.jobs, self.rows, strict=True) if j["mode"] == "reject2")
        for field, invalid in (
            ("text_equal", False),
            ("pieces_equal", False),
            ("valid", False),
            ("removed", 0),
            ("accepted", 0),
            ("drafted", 10),
            ("mode", 0),
            ("steps", 1),
            ("index", -1),
            ("generated", 0),
            ("raw", "x"),
            ("times", row["times"][:-1]),
            ("rollback_s", 0),
            ("verification_s", 9),
            ("total_s", math.nan),
            ("times", [0.00001] * len(row["times"])),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                smoke.validate(job, {**row, field: invalid})
        for invalid in [self.rows[:-1], self.rows + [self.rows[0]], self.rows[::-1]]:
            with self.assertRaises(ValueError):
                smoke.summarize(self.plan, self.trials, invalid)

    def test_success_and_pressure_abort(self):
        for pressure in (1, 2):
            with self.subTest(pressure=pressure):
                self.check_lifecycle(pressure)

    def check_lifecycle(self, pressure):
        ok = {"pressure": 1, "free_pct": smoke.MIN_FREE, "swap_mib": 7000}
        process = Mock(returncode=0)
        process.poll.side_effect = [None, 0]
        paths = []

        @contextmanager
        def fake_server(command, log):
            request, result = command[-2:]
            self.assertEqual(request.read_text(), self.payload)
            paths.append(request)
            count = 1 if pressure == 2 else len(self.rows)
            result.write_text("".join(json.dumps(r) + "\n" for r in self.rows[:count]))
            yield process

        with (
            TemporaryDirectory(dir=smoke.ARTIFACTS) as tmp,
            patch.object(smoke, "OUTPUT", Path(tmp)),
            patch.object(smoke, "FROZEN", Path(tmp) / "lock.json"),
            patch.object(smoke, "memory_sample", return_value=ok),
            patch.object(smoke, "headroom", return_value=20),
            patch.object(smoke, "compile_target", return_value="fixture"),
            patch.object(smoke, "file_sha256", side_effect=[smoke.ADAPTER_SHA, smoke.Q2_SHA256]),
            patch.object(smoke, "local_server", fake_server),
            patch.object(smoke.subprocess, "run"),
            patch("inkling_decode.memory_sample", return_value=ok | {"pressure": pressure}),
        ):
            smoke.write_json(smoke.FROZEN, self.plan)
            folder = Path(tmp) / "attempt-0000"
            if pressure == 2:
                with self.assertRaisesRegex(RuntimeError, "memory pressure"):
                    smoke.execute(self.plan, self.payload, self.trials)
                process.terminate.assert_called_once()
                self.assertFalse((folder / "summary.json").exists())
                self.assertEqual(len(smoke.lines(folder / "rows.jsonl")), 1)
            else:
                self.assertEqual(smoke.execute(self.plan, self.payload, self.trials), folder)
                self.assertEqual(smoke.read(folder / "summary.json")["passed"], 25)
            self.assertEqual(smoke.read(folder / "memory.json")["samples"][-1]["pressure"], pressure)
            self.assertFalse(paths[0].exists())

    def test_preflight(self):
        ok = {"pressure": 1, "free_pct": smoke.MIN_FREE, "swap_mib": 7000}
        smoke.guard(ok, smoke.MIN_GIB)
        for patch_value, amount in (
            ({"pressure": 2}, 20),
            ({"free_pct": smoke.MIN_FREE - 1}, 20),
            ({}, smoke.MIN_GIB - 0.01),
            ({"swap_mib": 7300}, 20),
            ({"swap_mib": 7129}, 20),
            ({}, math.nan),
        ):
            with self.assertRaises(RuntimeError):
                smoke.guard(ok | patch_value, amount, ok)
        with (
            patch.object(smoke, "memory_sample", return_value=ok | {"pressure": 2}),
            patch.object(smoke, "headroom", return_value=20),
            patch.object(smoke, "compile_target") as build,
            patch.object(smoke, "file_sha256") as weights,
            patch.object(smoke, "local_server") as launch,
            patch.object(smoke.subprocess, "run") as external,
            self.assertRaises(RuntimeError),
        ):
            smoke.execute(self.plan, self.payload, self.trials)
        for operation in (build, weights, launch, external):
            operation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
