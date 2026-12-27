import copy
import json
import unittest
from pathlib import Path

from scripts import v6_width_charts as charts


def metric(score):
    return {"score": score, "by_document": [score + 0.01, score - 0.01, -0.03], "documents": 15}


def trial():
    fits = {}
    for name, gain, weights in [("wide", 0.05, 70_000_000), ("continued", 0.03, 18_000_000)]:
        curve = [
            {"epoch": i, "step": 5631 * i, "dev": metric(s + gain), "elapsed": i * 16.0}
            for i, s in enumerate([0.52, 0.57, 0.56], 1)
        ]
        fits[name] = {
            "epoch": 2,
            "curve": curve,
            "batches": "f" * 64,
            "updates": 16893,
            "weights": weights,
            "trainable": weights - 600_000,
            "best": 0.57 + gain,
        }
    dev = {
        "fits": fits,
        "phase": "dev",
        "supervision": "automatic_WavLM",
        "primary": ["wide", "continued"],
        "coverage": {
            k: {"clips": n} for k, n in [("train", 540558), ("dev", 68517), ("hold", 57763)]
        },
        "metrics": {
            "arms": {"wide": metric(0.62), "continued": metric(0.60), "parent": metric(0.51)}
        },
    }
    pair = {
        "delta": 0.02,
        "dimensions": [0.02, 0.02, 0.0],
        "improved": 11,
        "paired95": [0.01, 0.03],
        "paired95_dimensions": [[-0.01, 0.03], [0.01, 0.05], [-0.1, 0.01]],
    }
    hold = {
        "phase": "hold",
        "primary": ["wide", "continued"],
        "supervision": "automatic_WavLM",
        "metrics": {
            "primary": pair,
            "clips": 57763,
            "documents": 15,
            "arms": {"wide": metric(0.60), "continued": metric(0.58), "parent": metric(0.52)},
        },
    }
    return dev, hold


class WidthChartsTests(unittest.TestCase):
    def test_displays_dev_trajectory_separately_and_paired_effects(self):
        dev, held = trial()
        charts_dev = charts.learning(dev)
        self.assertEqual(len(charts_dev), 2)
        change = charts.recordings(dev, held)
        wide = next(row for row in change["rows"] if row["id"] == "wide")
        self.assertEqual(change["baseline"], "continued")
        self.assertEqual(wide["paired"][0], [0.01, 0.03])
        self.assertEqual(wide["values"][-1], -0.03)
        self.assertEqual(charts_dev[1]["unit"], "seconds")

    def test_rejects_different_batches_and_reselection(self):
        dev, held = trial()
        for k, bad in [("batches", "g" * 64), ("epoch", 3), ("weights", 18_000_000)]:
            copied = copy.deepcopy(dev)
            copied["fits"]["wide"][k] = bad
            with self.assertRaises(ValueError):
                charts.learning(copied)
        held["metrics"]["primary"]["dimensions"][1] += 0.1
        with self.assertRaises(ValueError):
            charts.recordings(dev, held)

    def test_catches_unpaired_test_populations(self):
        dev, held = trial()
        held["metrics"]["arms"]["continued"]["documents"] -= 1
        with self.assertRaises(ValueError):
            charts.recordings(dev, held)

    def test_paper_uses_matching_splits_and_retains_published_line_only_for_clip(self):
        doc = json.loads(Path("experiments/encoder_v6/nv_paper_eval.json").read_bytes())
        doc.update(replayed_joint=True, controls=["joint", "emotion2vec_base", "frozen12"])
        for s in ["clip", "speaker"]:
            for key in ["models", "comparisons"]:
                stage = doc[s][key]
                if key == "models":
                    stage["continued"] = stage["frozen12"]
                    stage["wide"] = stage["joint"]
                else:
                    stage["continued"] = copy.deepcopy(stage["frozen12"])
                    for part in stage["continued"].values():
                        part["wide"] = part["joint"]
                        part["continued"] = part["frozen12"]
        spk, clip = charts.paper(doc)
        self.assertEqual(
            next(r for r in clip["rows"] if r["id"] == "published")["values"][0],
            doc["published"]["WA"],
        )
        self.assertNotIn("published", {r["id"] for r in spk["rows"]})
        target = next(r for r in spk["rows"] if r["id"] == "wide")
        self.assertEqual(
            target["paired"][0],
            doc["speaker"]["comparisons"]["frozen12"]["all"]["joint"]["delta_reference_ci95"],
        )
        doc["speaker"]["models"]["wide"]["seeds"][0]["WA"] += 0.2
        with self.assertRaises(ValueError):
            charts.paper(doc)

    def test_paired_transfers_validate_group_and_pair_counts(self):
        data = json.loads(Path("experiments/encoder_v6/lego_eval.json").read_bytes())["subsets"]
        for part in data.values():
            part["arms"]["wide"] = part["arms"]["joint"]
            part["arms"]["continued"] = part["arms"]["v5"]
            part["arms"]["shifted_wide"] = part["arms"]["shifted"]
            part["comparisons"]["wide-continued"] = part["comparisons"]["joint-v5"]
        panel = charts.ordering("lego", data)
        self.assertEqual(len(panel["metrics"]), 4)
        data["equal_asr"]["pairs"] -= 1
        with self.assertRaises(ValueError):
            charts.ordering("lego", data)

    def test_listener_package_charts_distinguish_float_control_and_live_speed(self):
        rav = {
            "majority": 0.75,
            "raw": 0.51,
            "actor": 0.71,
            "unmixed_actor": 0.83,
            "ce": 1.4,
            "Time1_ce": 1.42,
            "Time2_ce": 1.41,
            "predicted": [300] + [0] * 7,
        }
        votes = {
            "ravdess": rav,
            "cremad": {"listener": 0.73, "unrestricted": 0.68, "listener_ce": 1.6},
        }
        contrasts = {
            corpus: {k: {"mean": 0.0, "ci95": [-0.1, 0.1]} for k in metrics}
            for corpus, metrics in votes.items()
        }
        timing = {
            "ticks": 59874,
            "files": 1776,
            "misses_80ms": 0,
            "tick_ms": {"p50": 0.5, "p95": 0.6, "p99": 0.81},
        }
        doc = {
            "estimates": {key: copy.deepcopy(votes) for key in ["updated", "reference", "current"]},
            "contrasts": {"updated_vs_current": contrasts},
            "ticks": {key: copy.deepcopy(timing) for key in ["updated", "current"]},
        }
        heard, loss, ticks = charts.listeners(doc)
        self.assertEqual(len(heard["rows"]), 3)
        self.assertNotIn("float", str(heard["rows"]))
        self.assertEqual(loss["rows"][0]["paired"][0], [-0.1, 0.1])
        self.assertEqual([r["id"] for r in ticks["rows"]], ["updated", "current"])
        doc["estimates"]["updated"]["ravdess"]["ce"] = 1.0
        with self.assertRaises(ValueError):
            charts.listeners(doc)
        doc["estimates"]["updated"]["ravdess"]["ce"] = 1.4
        doc["ticks"]["updated"]["ticks"] -= 1
        with self.assertRaises(ValueError):
            charts.listeners(doc)
