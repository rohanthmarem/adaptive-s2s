import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import weight_header as header
from . import weight_stage as stage
from .common import Rejected, sha


def tensor(dtype, begin, end, shape=None):
    return {"shape": [2] if shape is None else shape, "dtype": dtype, "data_offsets": [begin, end]}


def fixture():
    return {
        "model.visual.weight": tensor("BF16", 0, 4),
        "vision_tower.proj": tensor("F16", 4, 8),
        "layer.A_log": tensor("F32", 8, 16),
        "layer.fc": tensor("F16", 16, 20),
        "other.A_log": tensor("BF16", 20, 24),
        "layer.A_log.bias": tensor("F32", 24, 32),
        "not.model.visual.weight": tensor("BF16", 32, 36),
    }


def parsed(data, size=36):
    return header.descriptors(json.dumps(data).encode(), size)


def read_fake():
    body = json.dumps(fixture()).encode() + b"   "
    prefix = struct.pack("<Q", len(body)) + body
    with tempfile.TemporaryFile() as f:
        f.write(prefix + bytes(range(36)))
        f.flush()
        return header.read_header(f.fileno()), prefix


class WeightHeaderTest(unittest.TestCase):
    def test_two_bounded_reads_only(self):
        with patch.object(os, "pread", wraps=os.pread) as reader:
            result, prefix = read_fake()
        self.assertEqual([c.args[1:] for c in reader.call_args_list], [(8, 0), (len(prefix) - 8, 8)])
        self.assertEqual(result["header_sha256"], sha(prefix))
        self.assertEqual(result["payload_bytes_read"], 0)
        self.assertFalse(result["payload_verified"])
        header.validate(result)

    def test_predicate_applied_to_original_paths(self):
        value = header.footprint(parsed(fixture()))
        self.assertEqual(value["omitted"], {"bytes": 8, "tensors": 2})
        self.assertEqual(value["text"], {"bytes": 28, "tensors": 5})
        self.assertEqual(value["cast"], {"source": 16, "target": 16, "tensors": 3})
        self.assertEqual(value["matrix"]["BF16_to_F32"]["target"], 8)
        self.assertEqual(value["matrix"]["F32_to_F16"]["source"], 8)
        self.assertEqual(value["mandatory_bf16_source_bytes"], 8)
        self.assertEqual(value["same_dtype_bytes"], 12)
        self.assertEqual(value["all_resident_text_plus_cast_bytes"], 44)

    def test_no_cast_when_already_native(self):
        value = header.footprint(parsed({"x": tensor("F16", 0, 4), "y.A_log": tensor("F32", 4, 12)}, 12))
        self.assertEqual(value["cast"]["tensors"], 0)
        self.assertEqual(value["maximum_avoidable_cast_source_bytes"], 0)
        self.assertFalse(value["all_retained_fp16"])

    def test_fp16_may_still_need_cast(self):
        value = header.footprint(parsed({"x.A_log": tensor("F16", 0, 4)}, 4))
        self.assertTrue(value["all_retained_fp16"])
        self.assertEqual(value["postcast_payload_bytes"], 8)
        self.assertEqual(value["guaranteed_memory_saving_bytes"], 0)

    def test_oversized_header_never_requested(self):
        with tempfile.TemporaryFile() as f, patch.object(os, "pread", wraps=os.pread) as reader:
            f.write(struct.pack("<Q", header.MAX_HEADER + 1))
            f.truncate(2 * header.MAX_HEADER)
            f.flush()
            with self.assertRaisesRegex(Rejected, "header_length"):
                header.read_header(f.fileno())
            self.assertEqual(reader.call_count, 1)

    def test_overlap_gaps_and_trailing_payload(self):
        for start, size in ((3, 7), (5, 9), (4, 9)):
            with self.assertRaises(Rejected):
                parsed({"a": tensor("F16", 0, 4), "b": tensor("F16", start, start + 4)}, size)

    def test_invalid_headers(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":{"a":1,"a":1}}', b'{"x":{}}[]', b'{"x":', b'{"x":"\xff"}'):
            with self.assertRaises(Rejected):
                header.descriptors(raw, 4)

    def test_unsupported_dtype_and_dimensions(self):
        for sample in (tensor("U8", 0, 4), tensor("F16", 0, 4, [True, 2]), tensor("F32", 0, 4),
                       tensor("F16", False, 4), tensor("BF16", 0, 4, [2**42])):
            with self.assertRaises(Rejected):
                parsed({"x": sample}, 4)

    def test_no_omitted_only_file(self):
        with self.assertRaises(Rejected):
            header.footprint(parsed({"model.visual.x": tensor("F16", 0, 4)}, 4))

    def test_reject_changed_or_extra_aggregate_fields(self):
        value, _ = read_fake()
        for update in ({"file_bytes": 0}, {"payload_verified": True}, {"payload_bytes_read": 1},
                       {"raw": True}, {"runtime_import_verified": True}, {"guaranteed_memory_saving_bytes": 1}):
            with self.assertRaises(Rejected):
                header.validate({**value, **update})

    def test_reject_redirected_asset(self):
        with tempfile.TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root).resolve()):
            settings = header.PLAN["decoder"]
            repo = Path.home() / ".cache/huggingface/hub" / ("models--" + settings["repository"].replace("/", "--"))
            target = repo / "snapshots" / settings["revision"] / next(iter(settings["weights"]))
            target.parent.mkdir(parents=True)
            fake = Path.home() / "other"
            fake.touch()
            target.symlink_to(fake)
            with self.assertRaisesRegex(Rejected, "weight_redirect"):
                header.cached_weight()

    def test_synthetic_stage_is_isolated(self):
        with patch.object(header, "cached_weight") as access, patch.dict(os.environ, {"P30_HEADER_SUPERVISOR": ""}):
            with self.assertRaisesRegex(Rejected, "supervisor"):
                header.inspect()
            access.assert_not_called()
        self.assertEqual(stage.arguments(stage.CHECK)[:4], ["-S", "-m", "unittest", "-f"])
        self.assertEqual(stage.arguments(stage.RUN), ["-S", "-m", "scripts.reasoning_audio_repair.weight_header"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report"
            value, _ = read_fake()
            path.write_text(json.dumps(value))
            self.assertEqual(stage.aggregate(stage.RUN, path), value)
            with self.assertRaises(Rejected):
                stage.aggregate(stage.CHECK, path)


if __name__ == "__main__":
    unittest.main()
