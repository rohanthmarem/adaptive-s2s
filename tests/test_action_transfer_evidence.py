import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments/reasoning"


def read(name):
    return json.loads((EXPERIMENTS / f"action_transfer_{name}.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AggregateEvidenceTest(unittest.TestCase):
    def test_trigger_fingerprints_and_denominators(self):
        data = read("draft_dev")
        report = data["development"]
        self.assertEqual(report["plan_sha256"], sha(EXPERIMENTS / "action_transfer_draft.json"))
        for kind, file in (("extractor", "draft"), ("readout", "readout")):
            self.assertEqual(report[kind + "_sha256"], sha(ROOT / f"scripts/action_transfer_{file}.py"))
        for part in ("train", "dev"):
            row = report[part]
            self.assertEqual(row["gates"], row["scored"] + sum(row["excluded"].values()))
            self.assertEqual(row["scored"], row["safe"] + row["unsafe"])
            self.assertEqual(row["scored"], sum(row["manual"].values()))
        for name, table in report["metrics"].items():
            self.assertEqual(table["true"] + table["false"], table["launch"])
            if name in report["heads"]:
                self.assertLessEqual(table["fpr"], read("draft")["training"]["max_false_rate"])

    def test_locked_selection_and_same_development_decisions(self):
        report = read("contour_dev")
        protocol = read("contour")
        self.assertEqual(
            protocol["prior_development_report_sha256"], sha(EXPERIMENTS / "action_transfer_draft_dev.json")
        )
        train = report["training"]
        self.assertEqual(train["inputs"]["code"], sha(ROOT / "scripts/action_transfer_contour.py"))
        self.assertEqual(train["inputs"]["protocol"], sha(EXPERIMENTS / "action_transfer_contour.json"))
        rank = lambda k: (train["results"][k]["mean_coverage"], train["results"][k]["coverage"])
        self.assertEqual(max(protocol["candidates"], key=rank), train["selected"])
        dev = report["development"]
        self.assertEqual(report["lock_sha256"], dev["lock_sha256"])
        self.assertEqual(dev["selected"], train["selected"])
        self.assertEqual(
            dev["data"]["decision_digest"], read("draft_dev")["development"]["dev"]["decision_digest"]
        )
        for name in ("raw", dev["selected"]):
            for policy in ("frozen", "matched"):
                result = report["exposure"]["metrics"][name][policy]
                table = dev[policy]["metrics"][name]
                self.assertEqual(result["launched"], table["launch"] + result["launched_unscored"])
                self.assertEqual(result["known_false"], table["false"])

    def test_observability_never_converts_unknown_labels_to_failures(self):
        protocol = read("support")
        result = read("support_dev")
        lock = result["training"]
        reference = read("contour_dev")
        self.assertEqual(protocol["training_lock"], reference["lock_sha256"])
        self.assertEqual(protocol["original_validation"], reference["exposure"]["validation_sha256"])
        self.assertEqual(
            lock["provenance"]["implementation"], sha(ROOT / "scripts/action_transfer_support.py")
        )
        self.assertEqual(lock["provenance"]["protocol"], sha(EXPERIMENTS / "action_transfer_support.json"))
        for metadata in lock["results"].values():
            self.assertGreaterEqual(metadata["retained_true_launches"]["rate"], protocol["keep_training"])
        record = result["development"]
        self.assertEqual(record["lock_sha256"], result["guards"][1]["args"][-1])
        before = record["tables"]["original"]
        self.assertEqual(
            before["launched"], reference["exposure"]["metrics"][protocol["base"]]["frozen"]["launched"]
        )
        for name, row in record["tables"].items():
            verified = row["coverage"]["starts"] + row["known_false"]
            self.assertEqual(row["launched"], verified + row["launched_unscored"])
            self.assertEqual(row["known_false"], row["fpr"]["starts"])
            self.assertEqual(row["coverage"]["decisions"] + row["fpr"]["decisions"], record["data"]["scored"])
            if name == "original":
                continue
            self.assertEqual(row["retention"]["retained_true"]["before"], before["coverage"]["starts"])
            self.assertEqual(row["retention"]["retained_unscored"]["before"], before["launched_unscored"])
            for condition in row["retention"].values():
                self.assertLessEqual(condition["after"], condition["before"])
        for field, contrast in record["acoustic_minus_duration_strength"].items():
            left = record["tables"][protocol["primary"]]["retention"][field]
            right = record["tables"][protocol["control"]]["retention"][field]
            self.assertAlmostEqual(left["fraction"] - right["fraction"], contrast["delta"])
