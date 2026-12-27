import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_floor_data import digest
from reasoning_floor_time.reasoning_floor_time_controls import decisions
from reasoning_floor_time.reasoning_floor_time_data import LOCK, RESULT
from reasoning_floor_time.reasoning_floor_time_evidence import META, TRUTH
from reasoning_floor_time.reasoning_floor_time_fit import checkpoint
from reasoning_floor_time.reasoning_floor_time_heads import FORECAST
from reasoning_floor_time.reasoning_floor_time_metrics import COLUMNS, bound
from reasoning_floor_time.reasoning_floor_time_score import readout, serialize, standard
from reasoning_floor_time_checks.reasoning_floor_time_acoustic import (
    ADAPT,
    THRESHOLDS,
    acoustic_policies,
    choose,
    oracle,
)
from reasoning_floor_time_checks.reasoning_floor_time_boundaries import (
    AFTER,
    PRE,
    channel,
    count_gap,
    descriptors,
    successor,
)
from reasoning_floor_time_checks.reasoning_floor_time_transfer import (
    EXPECTED,
    PLAN,
    delay_aware,
)
from reasoning_floor_time_checks.reasoning_floor_time_transfer import (
    readout as sensitivity,
)


def fixture(n=80):
    rng = np.random.default_rng(3327)
    meta = np.zeros(n, dtype=META)
    meta["id"] = [f"tick_{j}" for j in range(n)]
    meta["team"] = [f"team{j % 4}" for j in range(n)]
    meta["speaker"] = meta["team"]
    meta["word"] = ["yeah" if j % 5 else "uh" for j in range(n)]
    meta["partner"] = True
    meta["overlap"] = np.arange(n) % 3 == 0
    meta["onset"] = np.arange(n) % (AFTER + 1)
    target = np.zeros(n, TRUTH)
    target["role"] = rng.integers(0, 4, n)
    target["continuation"] = rng.integers(0, 2, n)
    scores = np.empty(n, FORECAST)
    scores["onset"] = rng.dirichlet(np.ones(AFTER + 1), n)
    for task, k in (("role", 4), ("continuation", 2)):
        scores[task] = rng.dirichlet(0.2 * np.ones(k), (n, AFTER + 1))
        scores[task + "_bit"] = rng.dirichlet(0.2 * np.ones(k), (n, AFTER + 1, 2))
        scores[task + "_bit"][:, 0, 1] = scores[task + "_bit"][:, 0, 0]
    prob = rng.uniform(size=(n, AFTER + 1))
    prob[:, 0] = 1 - scores["onset"][:, -1]
    return meta, target, scores, prob


class TimeBoundaryTests(unittest.TestCase):
    def test_independent_clock_conversion_and_exclusions(self):
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(
                "words/meeting.A.words.xml",
                """<words xmlns:n="http://nite.sourceforge.net/">
<w starttime="1.250" endtime="1.4300" n:id="a">yeah</w>
<w punc="true" starttime="1.42" endtime="1.48" n:id="p">?</w>
<vocalsound starttime="1.43" endtime="1.85" n:id="b"/>
<w starttime="1.45" endtime="1.45" n:id="c">skip</w>
<w starttime="1.5899999" endtime="1.67" n:id="d">right</w>
</words>""",
            )
        with ZipFile(data) as archive:
            rows = channel(archive, "meeting", "A")
        starts = [x[0] for x in rows]
        self.assertEqual(starts, [1_250_000, 1_430_000, 1_589_999])
        self.assertEqual(successor(starts, rows[0][1]), 0)
        self.assertEqual(successor(starts, rows[0][1], strict=True), 159999)
        self.assertIsNone(successor(starts, rows[-1][1]))

    def test_zero_and_160ms_are_distinct_states(self):
        counts = Counter()
        for delta in [0, 1, 19999, 20000, 159999, 160000, 199999, 200000, None]:
            count_gap(counts, delta)
        self.assertEqual(counts["n"], 9)
        self.assertEqual(counts["at_zero"], 1)
        self.assertEqual(counts["positive_under_20"], 2)
        self.assertEqual(counts["20_to_under_160"], 2)
        self.assertEqual(counts["160_to_under_200"], 2)

    def test_spectral_summary_has_no_access_to_later_frames(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(525, PRE + AFTER, 42)).astype(np.float16)
        overlap = np.arange(len(x)) % 2 == 0
        for end in range(1, AFTER + 1):
            masked = x.copy()
            masked[:, PRE + end :] = np.nan
            past = descriptors(masked, end, overlap)
            np.testing.assert_array_equal(past, descriptors(x, end, overlap))
            self.assertTrue(np.isfinite(past).all())

    def test_separate_paths_reconstruct_primary_actions(self):
        meta, truth, scores, prob = fixture()
        for task in ("role", "continuation"):
            first = meta["onset"]
            original = decisions(scores, first, task)
            for name, p in oracle(scores, first, task, 0.75).items():
                np.testing.assert_array_equal(p.action, original[name].action)
                np.testing.assert_array_equal(p.delay, original[name].delay)
            acoustic = acoustic_policies(scores, prob, task, 0.75)
            np.testing.assert_array_equal(
                acoustic["audio0"].action, original["tree0"].action
            )
            self.assertEqual(len(truth), len(first))

    def test_acoustic_release_cannot_depend_on_uncharged_frames(self):
        _, _, scores, prob = fixture()
        for task in ("role", "continuation"):
            for q in THRESHOLDS:
                all_rows = acoustic_policies(scores, prob, task, q)
                np.testing.assert_array_equal(
                    all_rows["audio_exact"].action, all_rows["audio160"].action
                )
                for t in range(AFTER):
                    altered = prob.copy()
                    altered[:, t + 1 :] = 1 - altered[:, t + 1 :]
                    other = acoustic_policies(scores, altered, task, q)
                    for name in (*ADAPT, "audio_exact"):
                        done = all_rows[name].delay <= t * 20
                        np.testing.assert_array_equal(
                            other[name].delay[done], all_rows[name].delay[done]
                        )
                        np.testing.assert_array_equal(
                            other[name].action[done], all_rows[name].action[done]
                        )


class AuditTests(unittest.TestCase):
    def test_readouts_reconcile_and_have_stable_serialization(self):
        meta, truth, scores, prob = fixture()
        for task in ("role", "continuation"):
            choices = choose(scores, prob, meta, truth, task)
            panel = readout(scores, meta, truth, "scenario", task, "direct20")
            keep = meta["word"] == "yeah"
            result = sensitivity(
                scores[keep],
                meta[keep],
                truth[keep],
                prob[keep],
                meta["onset"][keep],
                task,
                choices,
                panel,
            )
            self.assertEqual(result, json.loads(serialize(result)))
            if task == "role":
                self.assertEqual(len(standard(panel)["criteria"]), 4)
            for row in result["calibration_chosen"].values():
                self.assertEqual(sum(row[:3]), keep.sum())
            self.assertEqual(len(COLUMNS), len(panel["policies"]["exact"]))

    def test_added_lag_is_only_charged_to_positive_delays(self):
        meta, truth, scores, _ = fixture()
        panel = readout(scores, meta, truth, "scenario", "role", "direct160")
        lag = delay_aware(panel)
        self.assertEqual(
            lag["direct20"]["all_at_delay"]["mean_with_known_80ms_evidence_lag"], 100
        )
        self.assertEqual(
            lag["tree160"]["all_at_delay"]["after_wall_160"],
            panel["feedback"]["triggers"],
        )

    def test_same_budget_bound_allows_cheaper_controls(self):
        controls = {"short": (0, 0), "middle": (60, 8), "late": (120, 10)}
        self.assertAlmostEqual(bound(controls, 30)["value"], 4)
        self.assertAlmostEqual(bound(controls, 90)["value"], 9)
        self.assertAlmostEqual(bound(controls, 150)["value"], 10)

    def test_cache_refuses_corrupted_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            checkpoint(path, "run", lambda: ({"x": np.array([4])}, {"n": 1}))
            arrays, meta = checkpoint(
                path, "run", lambda: self.fail("Redundant computation")
            )
            self.assertEqual(arrays["x"][0], 4)
            self.assertEqual(meta, {"n": 1})
            (path / "run.npz").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                checkpoint(path, "run", lambda: self.fail("Invalid data reused"))

    def test_old_readout_is_preserved(self):
        plan = json.loads(PLAN.read_text())
        self.assertEqual(digest(PLAN), EXPECTED)
        self.assertEqual(digest(RESULT), plan["prior_readout_sha256"])
        self.assertEqual(digest(LOCK), plan["prior_lock_sha256"])
        original = json.loads(RESULT.read_text())
        for key in ("scenario_role", "scenario_continuation", "natural_continuation"):
            panel = original[key]
            for name, report in panel["diagnostic"]["by_arm"].items():
                fields = dict(
                    zip(
                        original["policy_columns"], panel["policies"][name], strict=True
                    )
                )
                self.assertEqual(
                    sum(report["all_at_delay"]), panel["feedback"]["triggers"]
                )
                self.assertEqual(
                    sum(report["selected_at_delay"]), fields["right"] + fields["wrong"]
                )
                self.assertEqual(
                    sum(sum(row) for row in report["gold_by_action"]),
                    panel["feedback"]["triggers"],
                )
