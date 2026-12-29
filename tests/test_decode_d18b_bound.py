from __future__ import annotations

import unittest
from datetime import datetime, timedelta

from scripts import decode_d18b_bound as binding
from scripts.decode_d18_pilot_guard import Refused


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.plan = binding.bridge.parse(binding.PLAN.read_bytes())
        self.grant = dict(self.plan["links"], explicit_go=True, guard=self.plan["guard"])
        self.original = binding.bridge.read(binding.bridge.PLAN, self.grant["bridge_sha256"])
        self.end = datetime.fromisoformat(self.plan["checks_end"])
        self.after = self.end + timedelta(seconds=1)

    def sample_slot(self):
        root = binding.success.ROOT
        slot = binding.bridge.read(root / "pilot.synthetic.slot.json", self.grant["bridge_slot_sha256"])
        return slot | self.grant | {
            "entry": str(binding.ENTRY), "suites": self.plan["suites"],
            "required_checks": sum(self.plan["suites"].values()), "binding_sha256": "b" * 64,
        }

    def test_exclusive_checks_reject_wider_scope(self):
        slot = self.sample_slot()
        binding.check_scope(slot, self.plan)
        for key, bad in (("suites", self.original["suites"]), ("guard", {}), ("files", {}),
                         ("controllers_absent", False), ("explicit_go", False), ("attempts", True),
                         ("synthetic_only", False), ("cpu_only", False), ("pilot_authorized", True),
                         ("retries", 1), ("stop_on_first_failure", False), ("cap_mib", {}), ("wall_s", {})):
            with self.subTest(key=key), self.assertRaises(Refused):
                binding.check_scope(slot | {key: bad}, self.plan)

    def test_measurement_needs_distinct_later_evidence(self):
        slot = self.sample_slot()
        grant = self.grant | {"binding_sha256": slot["binding_sha256"], "status_checked_at": self.after.isoformat()}
        with self.assertRaisesRegex(Refused, "binding_checks_plan"):
            binding.check_evidence(slot, {}, {}, self.plan, grant, {})
        later = slot | {"starts": {"synthetic": self.after.isoformat()}, "binding_sha256": "c" * 64}
        with self.assertRaisesRegex(Refused, "binding_checks_plan"):
            binding.check_evidence(later, {}, {}, self.plan, grant, {})

    def test_proof_file_and_end_cannot_be_omitted_or_rewritten(self):
        for name in binding.bridge.ISOLATED:
            path = binding.success.ROOT / f"pilot.synthetic.{name}.json"
            files = self.plan["files"].copy()
            del files[str(path)]
            with self.subTest(name=name), self.assertRaises(Refused):
                binding.validate(self.plan | {"files": files}, self.grant)
        with self.assertRaises(Refused):
            binding.validate(self.plan | {"checks_end": self.after.isoformat()}, self.grant)

    def test_exact_second_slot_is_verified_at_the_real_path(self):
        binding.validate(self.plan, self.grant)
        result = binding.at_success(binding.bridge.bridge_proof, self.grant, self.original, self.after)
        self.assertEqual(result, self.end)
        self.assertNotEqual(binding.bridge.ROOT, binding.success.ROOT)

    def test_previous_refusal_survives_and_cannot_replace_proof(self):
        previous = binding.bridge.ROOT / "pilot.synthetic.result.json"
        refused = binding.bridge.read(previous, self.plan["files"][str(previous)])
        self.assertEqual(refused["exit"], 75)
        self.assertEqual(refused["stop"]["reason"], "other_job")
        self.assertEqual(refused["guard"]["launches"], 0)
        with self.assertRaises(ValueError):
            binding.bridge.bridge_proof(self.grant, self.original, self.after)

    def test_reject_each_substituted_link(self):
        for key in self.plan["links"]:
            with self.subTest(key=key), self.assertRaises(Refused):
                binding.validate(self.plan, self.grant | {key: "f" * 64})

    def test_wrong_location_or_manifest_rejected(self):
        for key, value in (("proof_root", str(binding.bridge.ROOT)), ("result_commit", "3a2dbe6c"),
                           ("slot_commit", "6aaa75d6"), ("promotion", True), ("guard", {})):
            with self.subTest(key=key), self.assertRaises(Refused):
                binding.validate(self.plan | {key: value}, self.grant)

    def test_failure_restores_original_paths(self):
        original = binding.bridge.ROOT
        with self.assertRaises(Refused):
            binding.at_success(binding.bridge.bridge_proof, self.grant, self.original, self.end - timedelta(seconds=1))
        self.assertEqual(binding.bridge.ROOT, original)
        self.assertEqual(binding.bridge.PLAN, original / "registration.json")

    def test_immutable_inputs_and_exclusive_result_paths(self):
        for stage in ("synthetic", "measurement"):
            for key in ("attempt", "result"):
                path = binding.output(stage, stage, key)
                self.assertEqual(path, binding.OUTPUT / f"pilot.{stage}.{key}.json")
                self.assertNotIn(path.parent, (binding.bridge.ROOT, binding.success.ROOT, binding.pilot.ROOT))
        for prior in ("synthetic", "preparation"):
            self.assertEqual(binding.output("measurement", prior, "result"),
                             binding.pilot.ROOT / f"pilot.{prior}.result.json")
        with self.assertRaises(Refused):
            binding.output("preparation", "preparation", "result")

    def test_read_only_sources_and_guard_match(self):
        self.assertEqual(self.plan["guard"], self.original["guard"])
        self.assertEqual(self.plan["guard"]["free_inactive_gib"], [9.9, 8.9])
        self.assertEqual(self.plan["guard"]["file_backed_gib"], [5.3, 4])
        self.assertEqual(self.plan["guard"]["owned_combined_rss_mib"], 3072)
        self.assertIs(binding.bridge.supervisor("measurement"), binding.bridge.continuation.Supervisor)
        self.assertIs(binding.bridge.supervisor("synthetic"), binding.bridge.isolated.SyntheticSupervisor)
        for path in (binding.success.ENTRY, binding.ENTRY, binding.bridge.ENTRY, binding.bridge.PLAN):
            files = self.plan["files"] | {str(path): "e" * 64}
            with self.subTest(path=path), self.assertRaises(Refused):
                binding.validate(self.plan | {"files": files}, self.grant)
