import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from . import slim_stage as stage
from . import slim_weights as weights
from . import weight_header as header
from .common import Rejected, sha
from .guard import git_blob


def synthetic_checkpoint(arrays):
    info = {}
    data = bytearray()
    for name, values in arrays.items():
        start = len(data)
        data.extend(struct.pack(f"<{len(values)}f", *values))
        info[name] = {"dtype": "F32", "shape": [len(values)], "data_offsets": [start, len(data)]}
    description = json.dumps(info).encode()
    description += b" " * (-len(description) % 8)
    return struct.pack("<Q", len(description)) + description + data


class FormatTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=root))
        self.enterContext(patch.object(weights, "ROOT", root))
        arrays = {"tokens": [1.25, -0.0], "block.A_log": [1.00003], "model.visual.x": [4.0]}
        self.payload = synthetic_checkpoint(arrays)
        self.digest = sha(self.payload)
        repo = root / ".cache/huggingface/hub/models--fixture--tiny"
        self.blob = repo / "blobs" / self.digest
        self.blob.parent.mkdir(parents=True)
        self.blob.write_bytes(self.payload)
        self.snapshot = repo / "snapshots/revision/model.safetensors"
        self.snapshot.parent.mkdir(parents=True)
        self.snapshot.symlink_to(self.blob)
        config = self.snapshot.with_name("config.json")
        config.write_text(json.dumps({"model_type": "qwen3_5"}))
        decoder = {"repository": "fixture/tiny", "revision": "revision", "weights": {self.snapshot.name: self.digest},
                   "tokenizer": {config.name: git_blob(config)}}
        self.enterContext(patch.dict(weights.PLAN, decoder=decoder))
        predicate = root / "fixture.py"
        predicate.write_bytes(b"")
        self.enterContext(patch.object(header, "PREDICATE_BLOB", git_blob(predicate)))
        with self.blob.open("rb") as stream:
            self.inventory = header.read_header(stream.fileno())
        _, self.reference = weights.verify(self.inventory)
        self.loaded = {key: np.array(values, dtype="<f4") for key, values in arrays.items()}
        self.load = Mock(return_value=self.loaded)
        core = SimpleNamespace(load=self.load, eval=Mock(), float16=np.float16, float32=np.float32, bfloat16=object())
        self.model = Mock()
        self.model.cast_predicate.side_effect = lambda name: not name.endswith("A_log")
        self.model.sanitize.side_effect = lambda tensors: tensors
        qwen = SimpleNamespace(__file__=str(predicate), __name__=__name__, Model=lambda config: self.model,
                               ModelArgs=SimpleNamespace(from_dict=dict))
        generation = SimpleNamespace(__file__=str(root / "src/inkling_duplex/apple_generation.py"),
                                     AppleDecoder=lambda model: model)
        self.enterContext(patch.dict(sys.modules, {
            "mlx": SimpleNamespace(core=core), "mlx.core": core,
            "mlx_lm": SimpleNamespace(), "mlx_lm.models": SimpleNamespace(qwen3_5=qwen),
            "inkling_duplex": SimpleNamespace(apple_generation=generation),
        }))

    def compare(self):
        return weights.verify(self.inventory, self.reference["reference_pin"])

    def test_resolved_blob_uses_explicit_format_and_strict_load(self):
        model, report = self.compare()
        self.load.assert_called_once_with(str(self.blob), format="safetensors")
        self.assertEqual(report["checkpoint_layout"], "blob")
        self.assertEqual(report["reference_pin"], self.reference["reference_pin"])
        self.assertIs(model, self.model)
        model.sanitize.assert_called_once()
        model.load_weights.assert_called_once()
        call = model.load_weights.call_args
        self.assertEqual(call.kwargs, {"strict": True})
        self.assertEqual([(name, value.dtype) for name, value in call.args[0]],
                         [("tokens", np.float16), ("block.A_log", np.float32)])
        model.eval.assert_called_once_with()
        model.freeze.assert_called_once_with()

    def test_regular_snapshot_uses_same_format(self):
        self.snapshot.unlink()
        self.snapshot.write_bytes(self.payload)
        _, report = self.compare()
        self.load.assert_called_once_with(str(self.snapshot), format="safetensors")
        self.assertEqual(report["checkpoint_layout"], "snapshot")
        self.assertNotIn("checkpoint_layout", self.reference)

    def test_identical_bytes_under_untrusted_redirection(self):
        wrong = self.blob.with_name("other")
        wrong.write_bytes(self.payload)
        self.snapshot.unlink()
        self.snapshot.symlink_to(wrong)
        with self.assertRaisesRegex(Rejected, "weight_redirect"):
            self.compare()
        self.load.assert_not_called()

    def test_modified_omission_fails_before_dispatch(self):
        self.blob.write_bytes(self.payload[:-1] + bytes([self.payload[-1] ^ 1]))
        with self.assertRaisesRegex(Rejected, "weight_digest"):
            self.compare()
        self.load.assert_not_called()

    def test_changed_reference_fails_before_dispatch(self):
        with self.assertRaisesRegex(Rejected, "reference_pin"):
            weights.verify(self.inventory, "0" * 64)
        self.load.assert_not_called()

    def test_loader_altering_only_zero_sign_fails_comparison(self):
        self.loaded["tokens"][1] = 0.0
        with self.assertRaisesRegex(Rejected, "cast_mismatch"):
            self.compare()
        self.model.sanitize.assert_not_called()
        self.model.load_weights.assert_not_called()

    def test_loader_error_is_redacted_and_never_falls_back(self):
        self.load.side_effect = ValueError("private path")
        try:
            self.compare()
        except ValueError as exc:
            self.assertRegex(stage.worker_failure(exc), r"^weights_L[0-9]+_ValueError$")
        else:
            self.fail()
        self.load.assert_called_once_with(str(self.blob), format="safetensors")
        self.model.load_weights.assert_not_called()

    def test_success_schema_requires_matching_reference_and_known_layout(self):
        _, report = self.compare()
        report["metal_peak_bytes"] = 1
        reference = self.reference["reference_pin"]
        stage.validate(stage.PARITY, report, self.inventory, reference)
        for change in ({"checkpoint_layout": "unknown"}, {"reference_pin": "0" * 64}, {"metal_peak_bytes": 0}):
            with self.assertRaises(Rejected):
                stage.validate(stage.PARITY, report | change, self.inventory, reference)


class AdmissionTests(unittest.TestCase):
    def test_only_the_loader_supervisor_and_new_fixture_can_change(self):
        prefix = "scripts/reasoning_audio_repair/"
        sources = {prefix + name + ".py": "old" for name in ("slim_stage", "slim_weights", "guard")}
        changes = {prefix + name + ".py": "new" for name in ("slim_stage", "slim_weights", "test_slim_format")}
        self.assertEqual(stage.format_sources(sources, changes), sources | changes)
        for wrong in (changes | {prefix + "guard.py": "other"}, {}, changes | {"extra": "other"}):
            with self.assertRaisesRegex(Rejected, "format_scope"):
                stage.format_sources(sources, wrong)

    def test_fixture_binding_rejects_prior_revision_or_partial_tests(self):
        record = {"design": "same", "format_fix": "current",
                  "format_fixture": {"stage": stage.CHECK, "record": "slim_slot_fixture",
                                     "pin": "p", "receipt": "r"}}
        slot = {"stage": stage.CHECK, "design": "same", "format_fix": "current"}
        log = {"freeze": "supervisor", "report": {"tests": stage.TESTS}, "previous": None,
               "max_pressure": 1, "growth_mib": 0, "new_swapouts": 0, "controller_count": 0}
        with (
            patch.object(stage, "pinned", return_value=slot),
            patch.object(stage, "checkpoint", return_value="supervisor"),
            patch.object(stage.stages, "guard_receipt", return_value=log),
        ):
            stage.format_fixture(record)
            with self.assertRaisesRegex(Rejected, "format_fixture"):
                stage.format_fixture(record | {"format_fix": "other"})
            for key, value in (("freeze", "old"), ("report", {"tests": stage.BASE_TESTS}), ("growth_mib", 1)):
                with patch.dict(log, {key: value}), self.assertRaisesRegex(Rejected, "format_fixture"):
                    stage.format_fixture(record)

    def test_failure_labels_never_include_custom_type_names_or_messages(self):
        class PrivateLabel(Exception):
            pass

        self.assertEqual(stage.worker_failure(PrivateLabel("private")), "worker_runtime")
        self.assertEqual(stage.worker_failure(Rejected("private")), "worker_Rejected")
        self.assertEqual(stage.worker_failure(SystemExit("private")), "worker_SystemExit")

    def test_nested_failure_locations_distinguish_header_and_cast(self):
        calls = [(header.descriptors, (b"x", 0), "header"), (weights.cpu_cast, (b"", "x", "x"), "weights")]
        for function, args, label in calls:
            try:
                function(*args)
            except Rejected as exc:
                self.assertRegex(stage.worker_failure(exc), rf"^{label}_L[0-9]+_Rejected$")
            else:
                self.fail()


if __name__ == "__main__":
    unittest.main()
