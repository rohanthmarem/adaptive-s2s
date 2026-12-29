from __future__ import annotations

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import decode_d18c as proof
from scripts import decode_d18c_guard as guard
from scripts.decode_d18_pilot_guard import Refused, Sample
from scripts.decode_d18_shadow_contract import digest

MIB = 2**20
BEFORE = Sample(9.5, 5.0, 832, 900, 53, 1, 192 * MIB - 1)
ACTIVE = replace(BEFORE, free_inactive_gib=7.5, file_backed_gib=4.03125, rss_bytes=2560 * MIB - 1)
PIN = "a" * 64
IDS = [f"private-{i}" for i in range(12)]


def receipt(phase="setup", previous=None):
    budget = guard.Budget(phase, previous)
    row = budget.report
    budget.observe(BEFORE, active=False)
    absent = dict(admitted=True, present=False)
    row.update(launches=0, stable_s=10, max_interval_s=.04, service_checks=[absent], archiver=False)
    row["preflight"] = deepcopy(row)
    row["service_checks"].append(absent)
    if phase != "setup":
        row["launches"] = 1
        row["service_checks"].append(absent)
        row["departures"] = [dict(root=12, empty=2, polls=2, elapsed_ms=1)]
        budget.observe(ACTIVE, active=True)
    else:
        budget.observe(BEFORE, active=False)
    return row


class GuardTests(unittest.TestCase):
    def test_exact_boundaries_and_sequential_carry(self):
        setup = receipt()
        stock = receipt("stock", setup)
        tap = receipt("tap", stock)
        guard.verify(tap, "tap")
        self.assertEqual(tap["peak_bytes"], ACTIVE.rss_bytes)
        self.assertEqual(tap["low_used_mib"], setup["low_used_mib"])

    def test_admission_is_stricter_than_active_for_both_workers(self):
        setup = receipt()
        for phase, earlier in (("stock", setup), ("tap", receipt("stock", setup))):
            for sample in (replace(BEFORE, free_inactive_gib=9.4999), replace(BEFORE, file_backed_gib=4.9999)):
                with self.assertRaises(Refused):
                    guard.Budget(phase, earlier).observe(sample, active=False)

    def test_rejects_active_floor_shortfall(self):
        for sample in (replace(ACTIVE, free_inactive_gib=7.4999), replace(ACTIVE, file_backed_gib=4.03124)):
            with self.assertRaises(Refused):
                guard.Budget("stock", receipt()).observe(sample, active=True)

    def test_caps_are_exclusive(self):
        for sample, phase, prior in ((BEFORE, "setup", None), (ACTIVE, "stock", receipt())):
            with self.assertRaisesRegex(Refused, "rss"):
                guard.Budget(phase, prior).observe(replace(sample, rss_bytes=sample.rss_bytes + 1),
                                                   active=phase != "setup")

    def test_setup_cannot_claim_worker_budget(self):
        with self.assertRaisesRegex(Refused, "setup_active"):
            guard.Budget("setup").observe(ACTIVE, active=True)

    def test_pressure_and_counters_fail_closed(self):
        for sample in (replace(BEFORE, pressure=2), replace(BEFORE, free_swap_mib=831.99),
                       replace(BEFORE, rss_bytes=0), replace(BEFORE, swapouts=-1),
                       replace(BEFORE, swap_used_mib=float("nan")), replace(BEFORE, free_inactive_gib=float("inf"))):
            budget = guard.Budget("setup")
            with self.assertRaises(Refused):
                budget.observe(sample, active=False)
            with self.assertRaisesRegex(Refused, "previous_failure"):
                budget.observe(BEFORE, active=False)

    def test_running_minimum_survives_fresh_admission(self):
        stock = receipt("stock", receipt())
        stock["low_used_mib"] -= 1
        with self.assertRaisesRegex(Refused, "swap"):
            guard.Budget("tap", stock).observe(BEFORE, active=False)

    def test_new_swapout_between_phases_stops(self):
        with self.assertRaisesRegex(Refused, "swap"):
            guard.Budget("stock", receipt()).observe(replace(BEFORE, swapouts=54), active=False)

    def test_admission_and_departure_are_required(self):
        stock = receipt("stock", receipt())
        for change in (dict(service_checks=[]), dict(last_admission=[9.4, 5, MIB]),
                       dict(departures=[]), dict(launches=2), dict(stable_s=9), dict(pressure=2)):
            with self.assertRaises(Refused):
                guard.verify(stock | change, "stock")
        stock["departures"][0]["elapsed_ms"] = 200
        with self.assertRaisesRegex(Refused, "departure"):
            guard.verify(stock, "stock")

    def test_no_extra_archive_or_controller_exception(self):
        setup = receipt()
        setup["service_checks"][-1] = dict(admitted=True, present=True, verified=True, pid=1310,
                                           state="Ss", cpu_percent=0, rss_kib=131072)
        setup["archiver"] = True
        with self.assertRaisesRegex(Refused, "archive_receipt"):
            guard.verify(setup, "setup")

    def test_cannot_skip_stock_or_reuse_setup(self):
        with self.assertRaisesRegex(Refused, "resource_receipt"):
            guard.Budget("tap", receipt())
        with self.assertRaisesRegex(Refused, "phase"):
            guard.Budget("setup", receipt())


def row(index, dispatched):
    turn = dict(reference="words", partials="updates", updates=[1, 0], projection="projection", status="ok",
                fallback=False, abstention=None, due=1, asr=4, ready=5, submitted=int(dispatched),
                trigger=2 if dispatched else None, candidate=3 if dispatched else None,
                flush_enter=2, reason="match" if dispatched else "no_observer")
    count = 118 if index < 6 else 117
    return dict(id=IDS[index], kind="brief", site="IN", block="A", reference="voice", packets=count,
                abandoned=0, unfinished=False, arrival=[0] * count, blocking=[1] * count, drops=0, turns=[turn])


def emit_arm(send, dispatch):
    send("startup", dict(warmup_proof=PIN, ready_ms=1.2))
    for i in range(12):
        send("window", row(i, dispatch))
    send("complete", dict(windows=12, catalog_opens=1, peak=MIB, runtime=PIN, threads_after=1))


class ProofTests(unittest.TestCase):
    def setUp(self):
        self.replay = proof.Replay()
        self.stock = dict(arm="stock", received=0, packets=0)
        self.tap = dict(arm="tap", received=0, packets=0)
        self.record = dict(setup_guard=receipt(), operations=[], workers_sha256=PIN)
        self.enterContext(patch.object(proof, "ORDERED", digest(IDS)))

    def replay_pair(self, dispatch=True, failed=False):
        stock = Mock(guard=receipt("stock", self.record["setup_guard"]))
        tap = Mock(guard=receipt("tap", stock.guard))

        def launch(args, receive):
            self.assertEqual(args[:4], [str(proof.ENTRY), "--worker", "measurement", PIN])
            if failed:
                receive("failure", {"reason": "worker"})
            emit_arm(receive, dispatch and args[-1] == "1")
            return dict(cpu_s=1.2, wall_s=2.3)

        stock.launch.side_effect = tap.launch.side_effect = launch
        with patch.object(proof.status, "helpers", return_value={}), \
             patch.object(guard, "Supervisor", side_effect=[stock, tap]), \
             patch.object(proof.compare, "pair", side_effect=AssertionError), \
             patch.object(proof.compare, "aggregate", side_effect=AssertionError):
            self.replay.run(self.record, None, {})
        self.assertEqual([s.launch.call_args.args[0][-1] for s in (stock, tap)], ["0", "1"])

    def test_unscored_complete_pair_does_not_retain_payload(self):
        self.replay_pair()
        self.assertEqual([(op["arm"], op["received"]) for op in self.record["operations"]],
                         [("stock", 12), ("tap", 12)])
        for private in ("private-", "words", "updates", "projection", "ready_ms", "wall_s", "cpu_s", "credit"):
            self.assertNotIn(private, json.dumps(self.record))

    def test_unexercised_tap_is_inconclusive(self):
        with self.assertRaisesRegex(Refused, "tap_unexercised"):
            self.replay_pair(dispatch=False)

    def test_worker_fault_does_not_start_tap(self):
        with self.assertRaisesRegex(Refused, "worker_failure"):
            self.replay_pair(failed=True)
        self.assertEqual([r["arm"] for r in self.record["operations"]], ["stock"])

    def test_wrong_block_rejected_before_data_access(self):
        for index in ("2", "3", "-1", "00"):
            with patch.object(proof.pilot, "child") as child, self.assertRaisesRegex(Refused, "worker_scope"):
                proof.worker(["measurement", PIN, index, "1", "2"])
            child.assert_not_called()
        self.replay.receive(self.stock, "startup", dict(warmup_proof=PIN))
        with self.assertRaisesRegex(Refused, "window"):
            self.replay.receive(self.stock, "window", row(0, False) | {"block": "B"})

    def test_tap_must_preserve_every_reference_field(self):
        emit_arm(lambda k, d: self.replay.receive(self.stock, k, d), False)
        self.replay.receive(self.tap, "startup", dict(warmup_proof=PIN))
        for key in proof.compare.PARITY:
            changed = row(0, True)
            changed["turns"][0][key] = "changed"
            with self.assertRaisesRegex(Refused, "parity"):
                self.replay.receive(self.tap, "window", changed)
        with self.assertRaisesRegex(Refused, "parity"):
            self.replay.receive(self.tap, "window", row(1, True))

    def test_wrong_source_order_is_not_exposure_evidence(self):
        with patch.object(proof, "ORDERED", digest(list(reversed(IDS)))), \
             self.assertRaisesRegex(Refused, "input_order"):
            emit_arm(lambda k, d: self.replay.receive(self.stock, k, d), False)

    def test_stock_dispatch_drop_and_incomplete_arm_fail(self):
        self.replay.receive(self.stock, "startup", dict(warmup_proof=PIN))
        for message in (row(0, True), row(0, False) | {"drops": 1}):
            with self.assertRaises(Refused):
                self.replay.receive(self.stock, "window", message)
        with self.assertRaisesRegex(Refused, "totals"):
            self.replay.receive(self.stock, "complete", {"windows": 0})

    def test_warmup_and_protocol_boundaries(self):
        with self.assertRaisesRegex(Refused, "missing_startup"):
            self.replay.receive(self.stock, "window", row(0, False))
        emit_arm(lambda k, d: self.replay.receive(self.stock, k, d), False)
        with self.assertRaisesRegex(Refused, "after_complete"):
            self.replay.receive(self.stock, "complete", {})
        with self.assertRaisesRegex(Refused, "startup"):
            self.replay.receive(self.tap, "startup", dict(warmup_proof="b" * 64))

    def test_no_older_attempt_or_partial_grant_can_be_reused(self):
        for marker in (proof.ATTEMPT, proof.GRANT, proof.WORKERS, proof.RESULT):
            with patch.object(Path, "exists", lambda path: path == marker), patch.object(proof, "save") as save, \
                 self.assertRaisesRegex(Refused, "spent"):
                proof.run(PIN)
            save.assert_not_called()

    def test_failure_seals_one_refusal_without_new_launch(self):
        with patch.object(Path, "exists", return_value=False), patch.object(proof, "save", return_value=PIN) as save, \
             patch.object(proof, "schedule", side_effect=Refused("permission")), \
             patch.object(proof, "setup") as setup, \
             patch("builtins.print"):
            self.assertEqual(proof.run(PIN), 75)
        self.assertEqual([call.args[0] for call in save.call_args_list], [proof.ATTEMPT, proof.RESULT])
        result = save.call_args.args[1]
        self.assertEqual((result["disposition"], result["valid_windows"]), ("refused_before_worker", 0))
        setup.assert_not_called()

    def test_last_setup_sample_is_retained_on_refusal(self):
        setup = receipt()
        supervisor = Mock(guard=setup)

        def status(owner, record, verify):
            record["setup_guard"] = deepcopy(owner.guard)
            owner.sample.side_effect = fault

        def fault():
            setup["pressure"] = 2
            raise Refused("pressure")

        with patch.object(guard, "Supervisor", return_value=supervisor), \
             patch.object(proof.status, "helpers", return_value={}), \
             patch.object(proof.resource, "checked_status", side_effect=status), \
             patch.object(proof, "save") as save, self.assertRaisesRegex(Refused, "pressure"):
            proof.setup(self.record, None, {}, {})
        self.assertEqual(self.record["setup_guard"]["pressure"], 2)
        save.assert_not_called()

    def test_setup_grant_binds_original_worker_without_reusing_prior_outputs(self):
        setup = receipt()
        prior = dict(registration_sha256=PIN, prior_sha256=PIN, files={"pinned": PIN}, assets={"private": PIN})
        record = dict(id="D18c-unscored", cpu_only=True, release="2026-12-29T00:00:00Z", supervisor=12)
        end = datetime.now(UTC) + timedelta(seconds=240)
        captured = {}

        def capture(path, data):
            captured[path] = deepcopy(data)
            return PIN

        with patch.object(guard, "Supervisor", return_value=Mock(guard=setup)), \
             patch.object(proof.status, "helpers", return_value={}), patch.object(proof.resource, "checked_status"), \
             patch.object(proof, "save", side_effect=capture):
            proof.setup(record, end, {}, prior)
        grant, worker = captured[proof.GRANT], captured[proof.WORKERS]
        self.assertIs(grant["cpu_only"], True)
        self.assertNotIn("assets", grant)
        self.assertEqual(worker["grant_sha256"], PIN)
        for key in ("registration_sha256", "prior_sha256", "release", "supervisor"):
            self.assertEqual(worker[key], grant[key])


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.begin = datetime(2026, 12, 29, 20, tzinfo=UTC)
        self.end = self.begin + timedelta(seconds=240)
        self.slot = dict(id="D18c-resource", entry=str(proof.ENTRY), explicit_go=True, controllers_absent=True,
                         cpu_only=True, stop_first=True, score=False, remote_jobs=False, promotion=False, attempts=1,
                         retries=0, order=proof.ORDER, guard=guard.LIMITS, start=proof.status.stamp(self.begin),
                         deadline=proof.status.stamp(self.end), resource_checks={"result": PIN},
                         resource_plan_sha256=PIN)
        self.exposure = dict(grant_sha256=PIN, guard={"launches": 1}, passed=False, stop={"reason": "descendant"},
                             operations=[dict(received=12, result={"windows": 12})], valid_windows=0)
        earlier = str(proof.status.bridge.continuation.EARLIER)
        self.prior = dict(order=proof.ORDER, development=True, registration_sha256=PIN, prior_sha256=PIN,
                          files={"worker": PIN}, assets={"weights": PIN})
        plan = dict(original_grant_sha256=PIN, d18c=dict(
            entry=str(proof.ENTRY), order=proof.ORDER, wall_s=240, guard=guard.LIMITS, exposure_sha256=proof.PREVIOUS,
            pcm_sha256=proof.SEAL, ordered_ids_sha256=proof.ORDERED, windows_per_arm=12, packets_per_arm=1410,
            min_tap_dispatches=1, score=False, reuse=False,
        ))
        self.files = {proof.SLOT: self.slot, proof.EXPOSURE: self.exposure}
        self.enterContext(patch.object(proof.status, "read", side_effect=lambda path, pin: self.files[path]))
        self.enterContext(patch.object(proof.resource, "reviewed", return_value=(plan, {})))
        workload = (self.prior, {"files": {earlier: PIN}}, self.begin)
        self.enterContext(patch.object(proof.status, "workload", return_value=workload))

    def test_permission_and_approval_window_are_bounded(self):
        self.assertEqual(proof.schedule(PIN, self.begin), (self.slot, self.end, {}, self.prior))
        for instant in (self.begin - timedelta(seconds=1), self.end - timedelta(seconds=2)):
            with self.assertRaisesRegex(Refused, "outside_slot"):
                proof.schedule(PIN, instant)
        for key, value in (("cpu_only", False), ("score", True), ("order", [["B", "tap"]]),
                           ("remote_jobs", True), ("attempts", True), ("guard", {})):
            with patch.dict(self.slot, {key: value}), self.assertRaisesRegex(Refused, "permission"):
                proof.schedule(PIN, self.begin)

    def test_requires_all_twelve_previously_exposed_windows(self):
        for change in (dict(passed=True), dict(valid_windows=12), dict(guard={"launches": 2}),
                       dict(operations=[dict(received=11, result={"windows": 12})])):
            with patch.dict(self.exposure, change), self.assertRaisesRegex(Refused, "prior_exposure"):
                proof.schedule(PIN, self.begin)

    def test_grant_links_to_original_checks_and_no_score(self):
        attempt = dict(id="D18c-unscored", slot_sha256=PIN, supervisor=20, start=self.slot["start"],
                       cpu_only=True, valid_windows=0, reusable_pairs=0, promotion=False, scored=False)
        self.files[proof.ATTEMPT] = attempt
        grant = attempt | dict(registration_sha256=PIN, prior_sha256=PIN, files=self.prior["files"],
                               proof_attempt_sha256=PIN, setup_guard=receipt(), status_checked_at=self.slot["start"],
                               release=self.slot["start"], deadline=self.slot["deadline"],
                               resource_checks=self.slot["resource_checks"], resource_plan_sha256=PIN)
        worker = dict(supervisor=20, start=self.slot["start"])
        panel = {"development": True, "blocks": {"A": {"ordered_ids_sha256": proof.ORDERED}}}
        study = {"panel": panel, "pacing": {"fresh_process_order": proof.ORDER}}
        bundle = ({}, study, {}, {"blocks": {"A": proof.SEAL}}, grant)
        with patch.object(proof.status.bridge.continuation, "original_registered", return_value=bundle), \
             patch.object(proof, "schedule", return_value=(self.slot, self.end, {}, self.prior)), \
             patch.object(proof.resource.pool, "verify") as check:
            self.assertIs(proof.registered(worker)[-1], self.prior)
            check.assert_called_once_with(grant)
            for key, value in (("scored", True), ("reusable_pairs", 1), ("files", {}), ("resource_checks", {})):
                with patch.dict(grant, {key: value}), self.assertRaisesRegex(Refused, "proof_grant"):
                    proof.registered(worker)
            bundle[3]["blocks"]["A"] = "wrong"
            with self.assertRaisesRegex(Refused, "proof_block"):
                proof.registered(worker)

    def test_markers_cannot_alias_original_results(self):
        for stage in ("synthetic", "preparation"):
            self.assertEqual(proof.worker_path(stage, "result"), proof.pilot.ROOT / f"pilot.{stage}.result.json")
        self.assertEqual(proof.worker_path("measurement", "attempt"), proof.WORKERS)
        self.assertEqual(proof.worker_path("measurement", "result"), proof.RESULT)
        self.assertNotEqual(proof.RESULT, proof.EXPOSURE)

    def test_interrupted_worker_is_retained_with_zero_credit(self):
        def interrupt(record, end, spec):
            record["operations"].append(dict(guard={"launches": 1}, received=2))
            raise Refused("swap")

        with patch.object(Path, "exists", return_value=False), patch.object(proof, "save", return_value=PIN) as save, \
             patch.object(proof, "schedule", return_value=(self.slot, self.end, {}, self.prior)), \
             patch.object(proof, "setup"), patch.object(proof.Replay, "run", side_effect=interrupt), \
             patch("builtins.print"):
            self.assertEqual(proof.run(PIN), 75)
        result = save.call_args.args[1]
        self.assertEqual((result["disposition"], result["stop"]["reason"]), ("interrupted_unscored", "swap"))
        self.assertEqual(result["operations"][0]["received"], 2)
        self.assertEqual((result["valid_windows"], result["reusable_pairs"], result["scored"]), (0, 0, False))
