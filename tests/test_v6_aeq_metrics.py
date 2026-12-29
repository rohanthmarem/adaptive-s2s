import json
from pathlib import Path
from unittest import TestCase

import numpy as np

from scripts.v6_aeq_metrics import evaluate


def voices(triples=10):
    speakers = (np.arange(109, dtype=np.int64)[:, None] + np.arange(3)) % 4
    speakers[:triples] = speakers[:triples, :1]
    start = triples
    for first, second, count in ((0, 1, 49), (0, 2, 27), (1, 2, 31)):
        stop = start + count - triples
        speakers[start:stop, second] = speakers[start:stop, first]
        start = stop
    return speakers


def acoustic():
    x = np.zeros((109, 3, 8), dtype=np.float32)
    x[:, np.arange(3), [4, 3, 0]] = 1
    return x


def packet():
    x = acoustic()
    control = x.copy()
    control[..., 5] = 2
    scores = np.broadcast_to(np.eye(3) - 2, (109, 3, 3)).copy()
    overlap = np.broadcast_to(100 * np.eye(3), scores.shape).copy()
    return (
        {"gated": x, "control": control},
        {"gated": scores, "control": scores[:, ::-1].copy()},
        {"gated": overlap, "control": np.zeros_like(overlap)},
        voices(),
    )


class AeqMetrics(TestCase):
    def test_registered_panels_are_paired_within_script_and_retain_all_deliveries(self):
        args = packet()
        for panel in args[:3]:
            for x in panel.values():
                x.flags.writeable = False
        args[3].flags.writeable = False
        result = evaluate(*args)
        json.dumps(result, allow_nan=False)
        plan = json.loads(Path("experiments/encoder_v6/aeq_metrics_plan.json").read_bytes())
        self.assertEqual(result["design"]["bootstrap"], plan["bootstrap"])
        self.assertEqual(result["design"]["focus"], "gated")
        self.assertEqual(result["design"]["primary_population"], "same")
        self.assertFalse(result["design"]["listener_ratings"])
        self.assertIn("happy", result["design"]["acoustic_targets"])
        individual = result["individual"]
        self.assertEqual((individual["clips"], individual["scripts"]), (327, 109))
        self.assertEqual(individual["arms"]["gated"]["raw"]["successes"], 327)
        self.assertEqual(individual["arms"]["control"]["relative_top1"]["rate"], 1)
        self.assertEqual(individual["arms"]["control"]["likelihood_top1"]["rate"], 1 / 3)
        self.assertEqual(individual["paired"]["control"]["raw"]["gated_only"], 327)
        for name, count, scripts, cells in (
            ("same", 107, 87, [49, 27, 31]),
            ("cross", 220, 99, [60, 82, 78]),
            ("all", 327, 109, [109, 109, 109]),
        ):
            table = result["populations"][name]
            self.assertEqual((table["pairs"], table["scripts"]), (count, scripts))
            self.assertEqual(table["usable_draws"], 10_000)
            self.assertEqual([v["pairs"] for v in table["by_pair"].values()], cells)
            for v in table["by_pair"].values():
                self.assertEqual(v["arms"]["gated"]["raw_both"], 1)
                self.assertEqual(v["arms"]["control"]["raw_both"], 0)
            for metric in (
                "raw_both", "routed_both", "relative_both", "relative_sum",
                "likelihood_both", "overlap_both",
            ):
                entry = table["arms"]["gated"][metric]
                self.assertEqual((entry["successes"], entry["total"]), (count, count))
                self.assertEqual((entry["rate"], entry["low"], entry["high"]), (1, 1, 1))
            self.assertEqual(table["arms"]["control"]["relative_both"]["rate"], 1)
            self.assertEqual(table["arms"]["control"]["raw_both"]["rate"], 0)
            self.assertEqual(table["arms"]["gated"]["raw_each"]["total"], 2 * count)
            contrast = table["paired"]["control"]["overlap_both"]
            self.assertEqual(contrast["gated_only"], count)
            self.assertEqual(contrast["control_only"], 0)
            self.assertEqual((contrast["delta"], contrast["low"], contrast["high"]), (1, 1, 1))

    def test_unsupported_winners_map_to_neutral_without_pooling_soft_weights(self):
        x = acoustic()
        x[:, 0, 1] = 2
        result = evaluate({"gated": x}, None, None, voices())
        cases = result["individual"]
        self.assertEqual(cases["arms"]["gated"]["raw"]["rate"], 2 / 3)
        self.assertEqual(cases["arms"]["gated"]["routed"]["rate"], 1)
        self.assertEqual(cases["by_delivery"]["neutral"]["arms"]["gated"]["raw"], 0)
        self.assertEqual(cases["by_delivery"]["amused"]["arms"]["gated"]["routed"], 1)
        confusion = cases["confusion"]["gated"]
        self.assertEqual(
            confusion["raw"],
            [[0, 109, 0, 0, 0, 0, 0, 0], [0, 0, 0, 109, 0, 0, 0, 0], [109] + [0] * 7],
        )
        self.assertEqual(confusion["routed"], [[109, 0, 0, 0], [0, 109, 0, 0], [0, 0, 0, 109]])
        table = result["populations"]["same"]["arms"]["gated"]
        self.assertEqual(table["raw_both"]["successes"], 31)
        self.assertEqual(table["routed_both"]["successes"], 107)
        self.assertEqual(table["raw_each"]["successes"], 49 + 27 + 2 * 31)
        self.assertNotIn("overlap_both", table)
        self.assertNotIn("likelihood_both", table)

    def test_strict_row_matching_differs_from_sum_and_ties_follow_hard_argmax(self):
        logits, scores, overlap, speakers = packet()
        logits["gated"][:, 0, 3] = 1
        scores["gated"][:, 0, :2] = [0, -1e-6]
        overlap["gated"][:, 1, :2] = [0, 1e-6]
        result = evaluate(logits, scores, overlap, speakers)
        pair = result["populations"]["same"]["by_pair"]["neutral_amused"]["arms"]["gated"]
        for metric in ("relative", "likelihood", "overlap"):
            self.assertEqual(pair[metric + "_both"], 0)
            self.assertEqual(pair[metric + "_each"], 0.5)
            self.assertEqual(pair[metric + "_sum"], 1)
        self.assertEqual(result["individual"]["confusion"]["gated"]["raw"][0][3], 109)
        all_pairs = result["populations"]["all"]["arms"]["gated"]
        self.assertEqual(all_pairs["relative_both"]["successes"], 218)

    def test_bootstrap_samples_scripts_but_reweights_by_eligible_pairs_on_each_draw(self):
        speakers = voices(27)
        gated, other = acoustic(), acoustic()
        gated[27:, :, 5] = 10
        other[:27, :, 5] = 10
        result = evaluate({"control": other, "gated": gated}, None, None, speakers)
        table = result["populations"]["same"]
        self.assertEqual(table["scripts"], 53)
        self.assertEqual(table["arms"]["gated"]["raw_both"]["rate"], 81 / 107)
        diff = table["paired"]["control"]["raw_both"]
        self.assertEqual((diff["gated_only"], diff["control_only"]), (81, 26))
        self.assertEqual((diff["both_correct"], diff["neither_correct"]), (0, 0))
        self.assertEqual(diff["delta"], 55 / 107)
        rng = np.random.default_rng(291960)
        indices = rng.integers(109, size=(10000, 109))
        wins = (indices < 27).sum(axis=1) * 3
        losses = ((indices >= 27) & (indices < 53)).sum(axis=1)
        for counts, row in (
            (wins, table["arms"]["gated"]["raw_both"]),
            (wins - losses, diff),
        ):
            bounds = np.percentile(counts / (wins + losses), [2.5, 97.5], method="linear")
            np.testing.assert_allclose([row["low"], row["high"]], bounds, rtol=0, atol=1e-15)
        self.assertEqual(table["paired"]["control"]["routed_both"], diff)
        clips = result["individual"]["paired"]["control"]["raw"]
        bounds = np.percentile(2 * (indices < 27).mean(1) - 1, [2.5, 97.5])
        np.testing.assert_allclose([clips["low"], clips["high"]], bounds, rtol=0, atol=1e-15)

    def test_speaker_ids_are_opaque_and_removing_a_voice_removes_both_ends(self):
        logits, _, _, speakers = packet()
        first = evaluate(logits, None, None, speakers)
        ids = np.array([4500098123, -7200460000, 9142892123, -9188222122], dtype=np.int64)
        second = evaluate(logits, None, None, ids[speakers])
        self.assertEqual(first, second)
        text = json.dumps(first, allow_nan=False)
        self.assertTrue(all(str(i) not in text for i in ids))
        folds = first["leave_one_speaker_out"]
        self.assertEqual(len(folds), 4)
        self.assertEqual(sum(f["individual"]["clips"] for f in folds), 3 * 327)
        for name, total in (("same", 3 * 107), ("cross", 2 * 220), ("all", 3 * 107 + 2 * 220)):
            self.assertEqual(sum(f["populations"][name]["pairs"] for f in folds), total)
        speakers = np.array(
            [[0, 0, 1]] * 49 + [[0, 1, 0]] * 27 + [[1, 0, 0]] * 31 + [[1, 2, 3]] * 2,
            dtype=np.int64,
        )
        report = evaluate(logits, None, None, speakers)
        same = report["leave_one_speaker_out"][0]["populations"]["same"]
        self.assertEqual(same["pairs"], 0)
        self.assertIsNone(same["arms"]["gated"]["raw_both"])
        self.assertIsNone(same["paired"]["control"]["raw_both"])
        json.dumps(report, allow_nan=False)

    def test_optional_original_rates_only_narrow_the_supplement(self):
        logits = {"gated": acoustic(), "control": acoustic()}
        logits["gated"][0, 0, 5] = 4
        speakers = voices(0)
        rates = np.full((109, 3), 16000, dtype=np.int64)
        rates[1:49, 1] = 44100
        rates[49:76, [0, 2]] = 44100
        rates[76:, 2] = 44100
        base = evaluate(logits, None, None, speakers)
        result = evaluate(logits, None, None, speakers, rates=rates)
        supplement = result["populations"].pop("same_speaker_same_rate")
        self.assertEqual(result, base)
        self.assertEqual(supplement["pairs"], 28)
        self.assertEqual([p["pairs"] for p in supplement["by_pair"].values()], [1, 27, 0])
        self.assertEqual(supplement["arms"]["gated"]["raw_both"]["successes"], 27)
        self.assertEqual(supplement["paired"]["control"]["raw_both"]["delta"], -1 / 28)
        rates[0, 1] = 44100
        rates[49:76, 0] = 16000
        empty = evaluate(logits, None, None, speakers, rates)
        subset = empty["populations"]["same_speaker_same_rate"]
        self.assertEqual((subset["pairs"], subset["usable_draws"]), (0, 0))
        self.assertIsNone(subset["arms"]["gated"]["raw_both"]["rate"])
        self.assertIsNone(subset["paired"]["control"]["raw_both"]["low"])
        json.dumps(empty, allow_nan=False)
        for malformed in (rates.astype(np.int32), rates[:, :2], rates + 1, np.ma.array(rates)):
            with self.assertRaises(ValueError):
                evaluate(logits, None, None, speakers, malformed)

    def test_alignment_and_exact_schema(self):
        for fault in (
            "no focus", "empty name", "model mismatch", "incomplete", "logit dtype",
            "four deliveries", "probability dtype", "support", "score bound", "mask",
            "infinity", "nan", "identity dtype", "identity shape", "three voices",
            "missing pairs", "wrong counts", "non array",
        ):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                logits, scores, overlap, speakers = packet()
                if fault == "no focus":
                    del logits["gated"]
                elif fault == "empty name":
                    logits[""] = acoustic()
                elif fault == "model mismatch":
                    del scores["control"]
                elif fault == "incomplete":
                    overlap = None
                elif fault == "logit dtype":
                    logits["gated"] = acoustic().astype(np.float64)
                elif fault == "four deliveries":
                    logits["gated"] = np.zeros((109, 4, 8), dtype=np.float32)
                elif fault == "probability dtype":
                    scores["gated"] = scores["gated"].astype(np.float32)
                elif fault == "support":
                    overlap["control"][0, 0, 0] = 100.01
                elif fault == "score bound":
                    scores["control"][0, 0, 0] = 0.001
                elif fault == "mask":
                    speakers = np.ma.array(speakers)
                elif fault == "infinity":
                    logits["gated"][0, 0, 0] = np.inf
                elif fault == "nan":
                    overlap["gated"][0, 0, 0] = np.nan
                elif fault == "identity dtype":
                    speakers = speakers.astype(np.int32)
                elif fault == "identity shape":
                    speakers = speakers[:, :2]
                elif fault == "three voices":
                    speakers = speakers % 3
                elif fault == "missing pairs":
                    speakers[0, 0] = 10
                elif fault == "wrong counts":
                    speakers = speakers[:, [1, 2, 0]]
                else:
                    logits["control"] = acoustic().tolist()
                evaluate(logits, scores, overlap, speakers)
