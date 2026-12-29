import sys
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import generation, pilot_generation, pilot_inputs, recognition, slim_pilot, slim_pilot_stage as stage
from .common import Rejected, pin
from .test_pilot import Vocabulary, material


class Tokenizer(Vocabulary):
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if ids != [8] or skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("decode")
        return "private answer"


class Decoder:
    @classmethod
    def load(cls, folder, weights):
        raise AssertionError("fallback")


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path("/fictional")
        self.weights = list(generation.DECODER["weights"])
        self.inventory = {"text": {"tensors": 2}, "postcast_payload_bytes": 32}
        self.proof = {"reference_pin": pin("reference"), "checkpoint_layout": "blob",
                      "checkpoint": next(iter(generation.DECODER["weights"].values())),
                      "bytes": 32, "tensors": 2, "reference_ns": 2, "load_and_compare_ns": 3}
        self.reference = slim_pilot.Reference(self.inventory, {**self.proof, "metal_peak_bytes": 50})
        self.model = Decoder()
        self.model.generate = Mock(return_value=([8, 1], 1e-9, 2e-9))
        self.verify = self.enterContext(patch.object(slim_pilot.slim_weights, "verify",
                                                     return_value=(self.model, self.proof)))
        self.enterContext(patch.object(generation, "snapshot", return_value=self.folder))
        self.files = self.enterContext(patch.object(generation, "verify_files"))
        self.mx = SimpleNamespace(gpu=1, default_device=lambda: SimpleNamespace(type=1),
                                  metal=SimpleNamespace(is_available=lambda: True),
                                  set_cache_limit=Mock(), synchronize=Mock(), get_peak_memory=lambda: 64)
        self.lock = Mock(return_value=nullcontext())
        self.factory = generation.load_decoder
        self.descriptor = vars(Decoder)["load"]

    def pilot(self):
        _, values = self.enterContext(material())
        self.enterContext(patch.object(generation, "tokenizer", side_effect=Tokenizer))
        self.enterContext(patch.object(pilot_generation, "version", return_value="fixture"))
        self.enterContext(patch.dict(sys.modules, {
            "torch": SimpleNamespace(set_num_threads=Mock(), tensor=lambda data, dtype: data, int32=1),
            "mlx": SimpleNamespace(core=self.mx), "mlx.core": self.mx,
            "inkling_duplex": SimpleNamespace(),
            "inkling_duplex.apple_generation": SimpleNamespace(AppleDecoder=Decoder),
            "scripts.local_gpu": SimpleNamespace(acquire_gpu=self.lock),
        }))
        return values, pilot_inputs.run(*values), self.reference

    def tearDown(self):
        self.assertIs(generation.load_decoder, self.factory)
        self.assertIs(vars(Decoder)["load"], self.descriptor)

    def test_real_pilot_loop_over_synthetic_inputs(self):
        values, report, reference = self.pilot()
        _, _, items, gate = pilot_generation.bound_prompts(*values, report["pin"])
        result = slim_pilot.run(values, report, reference)
        self.lock.assert_called_once_with("P30 paired resource pilot")
        self.mx.set_cache_limit.assert_called_once_with(64 * 1024**2)
        self.verify.assert_called_once_with(self.inventory, self.proof["reference_pin"])
        self.files.assert_called_once_with(self.folder, {**generation.DECODER["weights"],
                                          "config.json": generation.DECODER["tokenizer"]["config.json"]})
        self.assertEqual(len(items), 24)
        self.assertEqual([pin(c.args[0][0]) for c in self.model.generate.call_args_list],
                         [row["ids"] for row in gate["rows"]])
        self.assertTrue(all(c.args[1:] == (0, {1, 2}, 256) for c in self.model.generate.call_args_list))
        self.assertEqual(result["pilot"]["tokens"], 48)
        self.assertEqual(len(list((recognition.WORK / "pilot_tickets").iterdir())), 48)
        self.assertFalse(any(k in str(result) for k in ("private", "hidden", "syn thetic", "reference_history")))
        with self.assertRaisesRegex(Rejected, "existing_generation"):
            slim_pilot.run(values, report, reference)
        self.assertEqual(self.verify.call_count, 1)

    def test_parity_failure_precedes_tickets(self):
        args = self.pilot()
        self.proof["checkpoint_layout"] = "snapshot"
        with self.assertRaisesRegex(Rejected, "changed_comparison"):
            slim_pilot.run(*args)
        self.model.generate.assert_not_called()
        self.assertFalse((recognition.WORK / "pilot_tickets").exists())

    def test_invalid_load_request_never_opens_weights(self):
        for path, weights in ((Path("/other"), self.weights), (self.folder, ["changed"]),
                              (self.folder, self.weights * 2)):
            with self.assertRaisesRegex(Rejected, "decoder_arguments"):
                slim_pilot.checked_factory(lambda: Decoder.load(path, weights), Decoder, self.mx, self.reference)
        self.verify.assert_not_called()

    def test_zero_and_repeated_loads(self):
        def repeat():
            Decoder.load(self.folder, self.weights)
            return Decoder.load(self.folder, self.weights)

        for f, code in ((lambda: self.model.generate, "missing_load"), (repeat, "loader_scope")):
            with self.assertRaisesRegex(Rejected, code):
                slim_pilot.checked_factory(f, Decoder, self.mx, self.reference)
        self.assertEqual(self.verify.call_count, 1)

    def test_prompt_drift_precedes_runtime_import(self):
        values, report, reference = self.pilot()
        with patch.object(slim_pilot, "runtime") as runtime, self.assertRaisesRegex(Rejected, "prompt_sources"):
            slim_pilot.run((*values[:2], pin("changed")), report, reference)
        runtime.assert_not_called()
        self.verify.assert_not_called()

    def test_factory_called_exactly_once(self):
        args = self.pilot()

        def duplicate(*_):
            generation.load_decoder()
            generation.load_decoder()

        with patch.object(pilot_generation, "run", return_value={}), self.assertRaisesRegex(Rejected, "missing_factory"):
            slim_pilot.run(*args)
        with patch.object(pilot_generation, "run", side_effect=duplicate), self.assertRaisesRegex(Rejected, "duplicate_factory"):
            slim_pilot.run(*args)
        self.assertEqual(self.verify.call_count, 1)

    def test_interrupted_answer_consumes_ticket(self):
        args = self.pilot()
        self.model.generate.side_effect = RuntimeError("private failure")
        with self.assertRaises(RuntimeError):
            slim_pilot.run(*args)
        self.assertTrue((recognition.WORK / "pilot_tickets/00.start").is_file())
        with self.assertRaisesRegex(Rejected, "existing_generation"):
            slim_pilot.run(*args)
        self.assertEqual(self.verify.call_count, 1)
        self.model.generate.assert_called_once()

    def test_wrong_decoder_and_descriptor(self):
        with patch.object(Decoder, "load", lambda: None), self.assertRaisesRegex(Rejected, "decoder_contract"):
            slim_pilot.checked_factory(self.factory, Decoder, self.mx, self.reference)
        self.verify.return_value = (object(), self.proof)
        with self.assertRaisesRegex(Rejected, "decoder_type"):
            slim_pilot.run(*self.pilot())
        self.model.generate.assert_not_called()

    def test_redacted_fault_and_restored_loader_after_exception(self):
        args = self.pilot()
        self.verify.side_effect = ValueError("private input and path")
        try:
            slim_pilot.run(*args)
        except ValueError as exc:
            self.assertRegex(stage.failure(exc), r"^binding_L[0-9]+_ValueError$")
        else:
            self.fail("missing rejection")
        self.verify.assert_called_once()
        self.model.generate.assert_not_called()
        self.assertFalse((recognition.WORK / "pilot_tickets").exists())

    def test_prior_parity_receipt_and_reference_must_agree(self):
        entry = {"record": "slot", "pin": "registry", "receipt": pin("guard"), "result": "aggregate",
                 "reference": self.proof["reference_pin"], "tensors": 2, "bytes": 32}
        design = {"parity": entry, "design": "old", "format_fix": "revision"}
        guard = {"previous": pin("cpu"), "freeze": "supervisor", "max_pressure": 1, "controller_count": 0,
                 "growth_mib": 0, "new_swapouts": 0, "report": self.reference.report}
        saved = {"slot": entry, "previous": {"receipt": pin("cpu")}, "design": "old", "format_fix": "revision",
                 "guard": {**deepcopy(guard), "receipt": entry["receipt"]}}
        registration = (self.inventory, self.proof["reference_pin"], None, "runtime")
        with (patch.object(stage.slim_stage, "pinned", return_value=saved),
              patch.object(stage.slim_stage, "registration", return_value=registration),
              patch.object(stage.stages, "guard_receipt", return_value=guard),
              patch.object(stage, "checkpoint", return_value="supervisor")):
            self.assertEqual(stage.comparison(design), (self.reference, "runtime"))
            with patch.dict(guard["report"], bytes=30), self.assertRaisesRegex(Rejected, "parity_guard"):
                stage.comparison(design)
            with patch.dict(entry, reference=pin("wrong")), self.assertRaisesRegex(Rejected, "parity_proof"):
                stage.comparison(design)

    def test_comparison_is_complete_and_aggregate_only(self):
        for key, value in (("reference_pin", pin("other")), ("tensors", 3), ("bytes", 36),
                           ("checkpoint", pin("drift")), ("reference_ns", True), ("load_and_compare_ns", 0),
                           ("metal_peak_bytes", float("inf")), ("text", "private")):
            with self.assertRaises(Rejected):
                self.reference.compare({**self.reference.report, key: value})

    def test_loader_cost_is_included_and_extra_fields_rejected(self):
        args = self.pilot()
        result = slim_pilot.run(*args)
        for path, value in (("load_ns", 4), ("metal_peak_bytes", 63), ("requests", 23), ("answer", "private")):
            changed = deepcopy(result)
            changed["pilot"][path] = value
            with self.assertRaises(Rejected):
                slim_pilot.validate(changed, *args[1:])
        with self.assertRaises(Rejected):
            slim_pilot.validate({**result, "labels": []}, *args[1:])


class SlotTests(unittest.TestCase):
    def setUp(self):
        self.record = {"stage": stage.PILOT, "study": "P30", "controllers": [], "metal": True, "generation": True,
                       "window": ["2026-01-01T00:00:00Z", "2026-01-01T00:07:00Z"],
                       "status_window_utc": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:05Z"],
                       "registered_utc": "2026-01-01T00:00:06Z",
                       "status": {"checked": True, "ready": True, "exit_code": 0, "allocation": False,
                                  "accounts": ["FREE", "FREE"], "route": "local_offline_apple_decoder",
                                  "observed_utc": "2026-01-01T00:00:05Z",
                                  "host": {"pressure": 1, "minimum_gib": 12, "swap_change_mib": 0, "growth_mib": 0,
                                           "new_swapouts": 0, "controllers": 0, "controller_rss_kib": {}}}}
        self.start = stage.utc(self.record["window"][0])

    def test_freshness_and_minimum_remaining(self):
        stage.admission(self.record, self.start + 35)
        for delay in (5, 35.01):
            with self.assertRaises(Rejected):
                stage.admission(self.record, self.start + delay)
        self.record["window"][1] = "2026-01-01T00:06:09Z"
        with self.assertRaisesRegex(Rejected, "pilot_window"):
            stage.admission(self.record, self.start + 10)

    def test_free_idle_and_no_growth_required(self):
        status = self.record["status"]
        for key, value in (("pressure", 2), ("minimum_gib", 11.99), ("swap_change_mib", 1), ("growth_mib", 1),
                           ("new_swapouts", 1), ("controllers", 1), ("controller_rss_kib", {"1": 1})):
            with patch.dict(status["host"], {key: value}), self.assertRaisesRegex(Rejected, "status_gate"):
                stage.admission(self.record, self.start + 10)
        for key, value in (("accounts", ["FREE", "BUSY"]), ("checked", False), ("allocation", True)):
            with patch.dict(status, {key: value}), self.assertRaisesRegex(Rejected, "status_gate"):
                stage.admission(self.record, self.start + 10)

    def test_synthetic_registration_never_resolves_real_evidence(self):
        limits = {"combined_mib": 150, "minimum_gib": {"launch": 7, "live": 5.5}, "worker_seconds": 25,
                  "max_pressure": 1, "new_swapouts": 0, "swap_growth_mib": 0, "preflight_seconds": 5, "attempts": 1}
        design = {"study": "P30", "tests": stage.TESTS, "bounds": {stage.CHECK: limits}}
        record = {**self.record, "stage": stage.CHECK, "design": "fixture", "generation": False, "metal": False,
                  "limits": limits, "authorized_window": self.record["window"]}
        del record["status"]
        args = SimpleNamespace(record="fixture", pin="fixture", worker=False, stage=stage.CHECK, prior_receipt=None)
        with (patch.object(stage, "spec", return_value=record), patch.object(stage.slim_stage, "pinned", return_value=design),
              patch.object(stage, "sources"), patch.object(stage, "comparison") as parity,
              patch.object(stage, "inputs") as inputs, patch.object(stage.stages, "guard_receipt") as receipt):
            self.assertEqual(stage.registration(args, self.start + 10), (record, None))
            for update in ({"metal": True}, {"controllers": [1]}, {"limits": {**limits, "combined_mib": 151}}):
                with patch.dict(record, update), self.assertRaises(Rejected):
                    stage.registration(args, self.start + 10)
            for mock in (parity, inputs, receipt):
                mock.assert_not_called()

    def test_prior_success_must_belong_to_same_revision(self):
        receipt = pin("fixture")
        entry = {"stage": stage.CHECK, "record": "slot", "pin": "registry", "receipt": receipt}
        record = {"design": "current", "previous": entry}
        guard = {"freeze": "supervisor", "previous": None, "report": {"tests": stage.TESTS},
                 "worker_seconds": 25, "max_pressure": 1, "peak_mib": 150, "controller_count": 0,
                 "growth_mib": 0, "new_swapouts": 0}
        with (patch.object(stage, "spec", return_value={"design": "current"}) as prior,
              patch.object(stage, "constraints"), patch.object(stage, "checkpoint", return_value="supervisor"),
              patch.object(stage.stages, "guard_receipt", return_value=guard)):
            stage.fixtures(record, {}, receipt)
            for field, value in (("freeze", "drift"), ("report", {"tests": stage.TESTS - 1}), ("growth_mib", 0.1)):
                with patch.dict(guard, {field: value}), self.assertRaises(Rejected):
                    stage.fixtures(record, {}, receipt)
            prior.return_value = {"design": "different"}
            with self.assertRaisesRegex(Rejected, "fixture_revision"):
                stage.fixtures(record, {}, receipt)
