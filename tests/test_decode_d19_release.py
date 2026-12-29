from __future__ import annotations

import copy
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import decode_d19_release as release
from scripts.decode_d18_pilot_guard import Refused


def fixture(n, arm):
    retained = 18 * 6144 * 2 * (n + 3 if arm == "original" else 3)
    return dict(tokens=n, arm=arm, exact=True, retained=retained, released=0, peak=retained + 4096,
                cpu_ns=1800, wall_ns=2200)


def rows():
    return [fixture(n, arm) for n in (104, 128, 160) for arm in ("original", "compact", "compact", "original")]


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / "fixture"
        self.source = "mlx_lm/models/qwen3_5.py"
        self.access = release.Access([self.root], [self.source], allow_core=False)
        self.allocation = release.Access([self.root], [self.source], allow_core=True)

    def test_identity_stage_can_only_read_the_registered_sources_binaries_and_metadata(self):
        for name in (self.source, "mlx/core.cpython-312-darwin.so", "mlx/lib/default.metallib",
                     "mlx/lib/libmlx.dylib", "mlx_metal-0.31.2.dist-info/RECORD",
                     "mlx_lm-0.32.2.dist-info/METADATA", "mlx-0.31.2.dist-info/WHEEL"):
            self.assertTrue(self.access.readable(self.root / name))
        for name in ("mlx/__init__.py", "mlx_lm/models/other.py", "mlx_lm/model.safetensors",
                     "torch-99.dist-info/RECORD", "mlx_lm/__init__.py", "mlx/model.npz", "track.wav"):
            self.assertFalse(self.access.readable(self.root / name))
        self.assertTrue(self.allocation.readable(self.root / "mlx/__init__.py"))
        self.assertFalse(self.allocation.readable(self.root / "mlx/../outside.py"))

    def test_io_protection_rejects_writes_models_network_and_children(self):
        for event, args in (
            ("os.system", ("anything",)), ("os.fork", ()), ("socket.connect", ()),
            ("open", (str(self.root / self.source), "wb", os.O_WRONLY)),
            ("open", (str(self.root / "example.pt"), "rb", os.O_RDONLY)),
            ("import", ("mlx_lm.models.qwen3_5",)), ("import", ("torch",)),
        ):
            for access in (self.access, self.allocation):
                with self.assertRaises(PermissionError):
                    access(event, args)
        with self.assertRaises(PermissionError):
            self.access("import", ("mlx.core",))
        self.allocation("import", ("mlx.core",))

    def test_pin_includes_switch_search_order_and_environment(self):
        with patch.object(release.memory, "release", return_value={"versions": {"mlx": "fixture"}}), \
                patch.object(release, "core_path", return_value=self.root / "mlx/core.so"), \
                patch.object(release, "paths", return_value=[self.root, self.root / "other"]), \
                patch.dict(os.environ, {"MLX_GDN_PACKED": "0"}):
            data = release.identity()
            self.assertEqual(data["package_search"], ["fixture", "fixture/other"])
            self.assertEqual(data["core"], "fixture/mlx/core.so")
            self.assertEqual(data["packed"], "0")
            os.environ["MLX_GDN_PACKED"] = "1"
            self.assertNotEqual(release.digest(data), release.digest(release.identity()))
            os.environ["MLX_GDN_PACKED"] = "invalid"
            with self.assertRaisesRegex(Refused, "packed_switch"):
                release.identity()

    def test_wrong_release_stops_before_import(self):
        with patch.object(release, "identity", return_value={"abi": "fixture"}), \
                patch.object(release, "assess") as call:
            with self.assertRaisesRegex(Refused, "changed_release"):
                release.allocate({"abi": "other"}, self.fail)
            call.assert_not_called()

    def test_single_abi_extension_required(self):
        for names in ([], ["mlx/notcore.so"], ["mlx/core.so", "mlx/core.cpython-312-darwin.so"]):
            with self.assertRaisesRegex(Refused, "core_count"):
                release.core_path({"files": dict.fromkeys(names, "0" * 64)})

    def test_loaded_extension_identity_requires_same_version_switch_and_thread_settings(self):
        mx = SimpleNamespace(__file__=__file__)
        identity = {"runtime": {"versions": {"mlx": "test"}}, "packed": "0",
                    "environment": {"OMP_NUM_THREADS": "1"}, "core": __file__}
        with patch.object(release.memory, "release", return_value=identity["runtime"]) as scan, \
                patch.dict(os.environ, {"MLX_GDN_PACKED": "0", "OMP_NUM_THREADS": "1"}):
            release.check_loaded(mx, identity)
            for wrong in ({"packed": "1"}, {"environment": {"OMP_NUM_THREADS": "3"}}, {"runtime": {}}):
                with self.assertRaisesRegex(Refused, "runtime_drift"):
                    release.check_loaded(mx, identity | wrong)
            self.assertEqual(scan.call_count, 2)
            with self.assertRaisesRegex(Refused, "wrong_extension"):
                release.check_loaded(mx, identity | {"core": release.__file__})

    def test_metadata_sorting_is_stable_but_binary_hash_is_binding(self):
        values = {"files": {"a": "7" * 64, "b": "8" * 64}, "abi": "fixture"}
        pin = release.digest(values)
        self.assertEqual(pin, release.digest({"abi": "fixture", "files": dict(reversed(list(values["files"].items())))}))
        values["files"]["a"] = "1" * 64
        self.assertNotEqual(pin, release.digest(values))


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.good = rows()
        self.mx = SimpleNamespace(default_device=lambda: "gpu", gpu="gpu", metal=SimpleNamespace(is_available=lambda: True))

    def assess(self, inputs, seen):
        with patch.object(release.memory, "release", return_value={"version": "test"}), \
                patch.object(release.memory, "allocation", side_effect=inputs) as allocate:
            result = release.assess(self.mx, {"version": "test"}, lambda key, data: seen.append((key, data)))
            self.assertEqual(allocate.call_count, len(seen))
            return result

    def test_three_full_blocks_only_credit_payload_bytes(self):
        for row in self.good:
            if row["arm"] == "original":
                row["retained"] += 123456
                row["peak"] += 123456
        seen = []
        self.assertEqual(self.assess(self.good, seen), {
            "decision": "funded_prefill_only", "credits": [23003136, 28311552, 35389440],
            "first_unfunded_tokens": None,
        })
        self.assertEqual(seen, [("row", row) for row in self.good])

    def test_negative_quartet_stops_every_later_shape(self):
        for index in (0, 4, 8):
            cases = copy.deepcopy(self.good)
            cases[index]["retained"] = cases[index + 2]["retained"]
            events = []
            result = self.assess(cases, events)
            self.assertEqual(result["decision"], "veto")
            self.assertEqual(result["credits"][-1], 0)
            self.assertEqual(result["first_unfunded_tokens"], cases[index]["tokens"])
            self.assertEqual(len(events), index + 4)

    def test_request_cannot_continue_past_negative_evidence(self):
        self.good[3]["retained"] = self.good[1]["retained"]
        with self.assertRaisesRegex(Refused, "continued_after_veto"):
            release.verdict(self.good)

    def test_most_costly_copy_and_least_retained_original_set_the_exact_gate(self):
        self.good[2]["retained"] += 1024
        self.good[3]["retained"] = self.good[2]["retained"] + 22421504
        self.assertEqual(release.verdict(self.good)["credits"][0], 22421504)
        self.good[3]["retained"] -= 1
        self.assertEqual(release.verdict(self.good[:4])["credits"], [22421503])

    def test_positive_subset_never_suffices(self):
        for length in (0, 1, 3, 4, 8, 11):
            with self.assertRaises(Refused):
                release.verdict(self.good[:length])

    def test_invalid_shape_order_bit_identity_or_release_is_failure_not_a_veto(self):
        for name, value in (("tokens", 128), ("tokens", 104.0), ("exact", False), ("released", 1),
                            ("cpu_ns", 0), ("wall_ns", 0), ("arm", "compact"), ("extra", 11)):
            cases = copy.deepcopy(self.good)
            cases[0][name] = value
            with self.assertRaises((Refused, ValueError)):
                release.verdict(cases)

    def test_invalid_row_is_kept_then_aborts_immediately(self):
        self.good[1]["released"] = 65536
        seen = []
        with self.assertRaisesRegex(ValueError, "Invalid allocation control"):
            self.assess(self.good, seen)
        self.assertEqual(seen, [("row", row) for row in self.good[:2]])

    def test_runtime_drift_between_arms_preserves_row_and_stops_before_next_allocation(self):
        seen = []
        with patch.object(release.memory, "release", return_value={}), \
                patch.object(release.memory, "allocation", side_effect=self.good) as allocate, \
                self.assertRaisesRegex(Refused, "drift"):
            def stop():
                raise Refused("drift")

            release.assess(self.mx, {}, lambda key, row: seen.append(row), after_row=stop)
        self.assertEqual(seen, self.good[:1])
        self.assertEqual(allocate.call_count, 1)

    def test_allocator_failure_is_never_reported_as_funded(self):
        with patch.object(release.memory, "measure", side_effect=ValueError("backend failed")):
            with self.assertRaisesRegex(ValueError, "backend failed"):
                release.assess(self.mx, {}, self.fail)
