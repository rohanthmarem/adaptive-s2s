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

    def test_request_order_never_changes_a_decision_or_claims_shared_encoder_savings(self):
        report = read("replay_dev")
        protocol = read("replay")
        data = report["result"]
        self.assertEqual(data["implementation_sha256"], sha(ROOT / "scripts/action_transfer_replay.py"))
        self.assertEqual(data["protocol_sha256"], sha(EXPERIMENTS / "action_transfer_replay.json"))
        self.assertEqual(data["gate_digest"], read("support_dev")["development"]["all_gate_digest"])
        self.assertEqual(protocol["decisions"], data["gates"])
        self.assertLessEqual(data["max_score_error"], 1e-5)
        self.assertEqual(data["new_encoder_runs"], 0)
        self.assertEqual(
            report["historical_cost_sha256"], sha(EXPERIMENTS / "action_transfer_draft_dev.json")
        )
        self.assertEqual(
            protocol["support_report_sha256"], sha(EXPERIMENTS / "action_transfer_support_dev.json")
        )
        self.assertEqual(protocol["frozen_cost_scenarios"]["shared_continuous_encoder_incremental_us"], 0)
        self.assertAlmostEqual(
            data["proxy_us"], protocol["frozen_cost_scenarios"]["trigger_only_encoder_proxy_us"]
        )
        guard = report["guards"][-1]
        self.assertEqual(guard["status"], 0)
        self.assertIsNone(guard["stop"])
        self.assertLessEqual(guard["peak_mib"], 200)
        self.assertLess(guard["growth_mib"], 16)
        self.assertGreaterEqual(guard["available_before_gb"], 6)
        self.assertGreaterEqual(guard["preflight"]["seconds"], 5)
        self.assertGreaterEqual(guard["preflight"]["free_mib"], 900)
        self.assertEqual(guard["preflight"]["swapouts"], 0)
        self.assertLessEqual(guard["pressure"], 2)
        arms = data["timings"]
        self.assertEqual(set(arms), set(protocol["cost_arms"]))
        tables = read("support_dev")["development"]["tables"]
        for name, arm in arms.items():
            role = "original" if name == "base" else name.rpartition("_")[0]
            self.assertEqual(arm["launched"], tables[role]["launched"])
            self.assertEqual(arm["calls"], data["gates"] * protocol["passes"])
            self.assertLessEqual(arm["unit_requests"], arm["raw_requests"])
            self.assertLessEqual(arm["raw_requests"], data["gates"])
            self.assertEqual(sum(part["n"] for part in arm["unit_request_subsets"].values()), data["gates"])
        for eager, first in protocol["same_policy_pairs"]:
            for comparator, table in [
                (eager, "paired"),
                (first.removesuffix("_first") + "_post", "paired_against_post"),
            ]:
                self.assertEqual(arms[comparator]["decision_digest"], arms[first]["decision_digest"])
                observed = data[table][first]
                self.assertEqual(observed["shared_stream_encoder_saved_us"], 0.0)
                self.assertEqual(
                    observed["skipped_requests"],
                    arms[comparator]["unit_requests"] - arms[first]["unit_requests"],
                )
                self.assertAlmostEqual(
                    observed["policy_saved_us"]["mean"], arms[comparator]["mean_us"] - arms[first]["mean_us"]
                )
                proxy = protocol["frozen_cost_scenarios"]["trigger_only_encoder_proxy_us"]
                self.assertAlmostEqual(
                    observed["trigger_only_projected_total_saved_us"]["mean"],
                    observed["policy_saved_us"]["mean"] + observed["skipped_fraction"]["mean"] * proxy,
                )
