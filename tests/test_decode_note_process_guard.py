from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_note_process_probe as probe
import decode_note_process_study as experiment


def reading(rss, physical):
    return SimpleNamespace(resident_bytes=rss, peak_physical_bytes=physical, physical_bytes=physical)


def isolated():
    return {
        "arm": "B",
        "duration": 600,
        "guard": {},
        "stages": {"finish": [12, 500]},
        "asr_worker": {"pid": 7, "stages": {"finish": [10, 570]}, "reaped_peak": 580},
    }


class TreeAccounting(unittest.TestCase):
    def test_simultaneous_rss_counts_both_and_excludes_later_parent_peak(self):
        tree = experiment.Tree()
        first = {4: reading(70, 60), 7: reading(555, 560)}
        with (
            patch.object(experiment, "members", return_value={4, 7}),
            patch.object(experiment, "usage", side_effect=first.__getitem__),
        ):
            tree.update(4)
        with (
            patch.object(experiment, "members", return_value={4}),
            patch.object(experiment, "usage", return_value=reading(490, 471)),
        ):
            tree.update(4)
        self.assertEqual(tree.peak, 625)
        self.assertEqual(tree.bound, 630)
        self.assertEqual(tree.values()["rss_at_peak_bytes"], [70, 555])
        row = isolated()
        tree.qualify(row)
        self.assertEqual(row["guard"]["peak_bytes"], 650)
        self.assertEqual(row["guard"]["concurrent_parent_bytes"], 70)

    def test_missing_concurrent_observation_rejected(self):
        with self.assertRaisesRegex(ValueError, "concurrent"):
            experiment.Tree().qualify(isolated())

    def test_refuse_unexpected_short_child(self):
        row = isolated()
        row["duration"] = 60
        with self.assertRaisesRegex(ValueError, "process path"):
            experiment.Tree().qualify(row)

    def test_guard_rejects_excess_even_if_individual_peaks_below_cap(self):
        tree = experiment.Tree()
        tree.overlap[7] = 700 * 2**20
        row = isolated()
        row["asr_worker"]["reaped_peak"] = 2151 * 2**20
        with self.assertRaisesRegex(ValueError, "above limit"):
            tree.qualify(row)

    def test_worker_and_probe_refuse_unguarded_launch(self):
        with patch.dict(os.environ, DECODE_NOTE_PARENT="wrong", DECODE_NOTE_ASR_PARENT="wrong"):
            with self.assertRaisesRegex(SystemExit, "guard"):
                experiment.worker(0)
            with self.assertRaisesRegex(SystemExit, "guard"):
                probe.main()

    @unittest.skipUnless(sys.platform == "darwin", "Darwin process group meter")
    def test_disjoint_session_samples_both_pids(self):
        code = """
import sys, subprocess
with subprocess.Popen([sys.executable,"-B","-c","import sys; sys.stdin.read()"], stdin=subprocess.PIPE) as p:
    print(p.pid,flush=True)
    sys.stdin.read()
    p.stdin.close()
"""
        command = [sys.executable, "-B", "-c", code]
        with subprocess.Popen(
            command, start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as child:
            second = int(child.stdout.readline())
            try:
                sample, rss, bound, parent = experiment.snapshot(child.pid)
                self.assertEqual(set(sample), {child.pid, second})
                self.assertGreater(parent, 0)
                self.assertEqual(rss, parent + sample[second].resident_bytes)
                self.assertGreaterEqual(bound, rss)
            finally:
                child.stdin.close()
                child.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
