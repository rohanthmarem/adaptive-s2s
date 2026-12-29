import struct
import unittest

from .common import Rejected
from .riff import Summary, parse_bounds


class HeadersOnly:
    def __init__(self, header, physical):
        self.header = header
        self.physical = physical
        self.inspected = 0

    def __len__(self):
        return self.physical

    def __getitem__(self, section):
        if not isinstance(section, slice) or section.stop is None or section.stop > len(self.header):
            raise AssertionError("payload_or_tail_read")
        result = self.header[section]
        self.inspected += len(result)
        return result


def toy(*, data=16, actual=16, riff=None, before=b"", tail=0, rate=48000, stride=2):
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, rate, rate * stride, stride, 16)
    fields = b"WAVE" + fmt + before + struct.pack("<4sI", b"data", data)
    size = len(fields) + actual + tail
    header = struct.pack("<4sI", b"RIFF", size if riff is None else riff) + fields
    return HeadersOnly(header, 8 + size)


class BoundsTest(unittest.TestCase):
    def test_only_headers_are_read(self):
        source = toy()
        result = parse_bounds(source)
        self.assertEqual(result["format"], (1, 1, 48000, 16, 2))
        self.assertTrue(result["format_valid"])
        self.assertEqual(result["first_mismatch"], "none")
        self.assertEqual(result["physical_minus_data"], 0)
        self.assertEqual(source.inspected, 44)

    def test_binary_buffer_api(self):
        source = toy()
        view = memoryview(source.header + bytes(source.physical - len(source.header))).cast("b")
        self.assertEqual(parse_bounds(view), parse_bounds(source))

    def test_zero_and_all_ones_size_sentinels(self):
        for length, status in [(0, "zero"), (0xFFFFFFFF, "ones")]:
            with self.subTest(status=status):
                item = parse_bounds(toy(data=length, riff=length))
                self.assertEqual((item["riff"], item["data"]), (status, status))
                self.assertIsNone(item["physical_minus_riff"])
                self.assertIsNone(item["declared_body"])
                self.assertIsNone(item["physical_minus_data"])
                self.assertEqual(parse_bounds(toy(data=length))["physical_minus_riff"], 0)
                self.assertEqual(parse_bounds(toy(riff=length))["physical_minus_data"], 0)

    def test_padded_odd_chunk_before_data(self):
        odd = struct.pack("<4sI", b"JUNK", 3) + b"abc\0"
        source = toy(before=odd, rate=44100)
        result = parse_bounds(source)
        self.assertEqual(result["header_bytes"], 56)
        self.assertEqual(result["format"][2], 44100)
        self.assertEqual(source.inspected, 52)

    def test_payload_overrun(self):
        result = parse_bounds(toy(data=20))
        self.assertEqual(result["physical_minus_data"], -4)
        self.assertEqual(result["riff_minus_data"], -4)
        self.assertEqual(result["first_mismatch"], "data")

    def test_truncated_frame_and_declared_partial_frame(self):
        summary = Summary()
        summary.add(toy(actual=15))
        summary.add(toy(data=15))
        result = summary.report()["layouts"]["1_1_48000_16_2"]
        self.assertEqual(result["physical_aligned"], 1)
        self.assertEqual(result["declared_aligned"], 1)
        self.assertEqual(result["complete"], 0)

    def test_unknown_trailing_chunk_untouched(self):
        summary = Summary()
        source = toy(tail=24)
        summary.add(source)
        row = summary.report()
        self.assertEqual(row["layouts"]["1_1_48000_16_2"]["trailing_unknown"], 1)
        self.assertEqual(row["differences"]["physical_minus_data"]["max"], 24)
        self.assertEqual(source.inspected, 44)

    def test_riff_bookkeeping_independent_of_data_bounds(self):
        for size, delta, first in [(44, 8, "data"), (60, -8, "none")]:
            result = parse_bounds(toy(riff=size))
            self.assertEqual(result["physical_minus_riff"], delta)
            self.assertEqual(result["riff_minus_data"], -delta)
            self.assertEqual(result["physical_minus_data"], 0)
            self.assertEqual(result["first_mismatch"], first)

    def test_pre_data_overrun_and_chunk_limit(self):
        with self.assertRaisesRegex(Rejected, "non_data_overrun"):
            parse_bounds(toy(before=struct.pack("<4sI", b"JUNK", 1024)))
        with self.assertRaisesRegex(Rejected, "header_limit"):
            parse_bounds(toy(before=struct.pack("<4sI", b"JUNK", 0) * 128))

    def test_mismatch_before_data(self):
        self.assertEqual(parse_bounds(toy(riff=20))["first_mismatch"], "format")
        before = struct.pack("<4sI", b"LIST", 4) + bytes(4)
        self.assertEqual(parse_bounds(toy(riff=36, before=before))["first_mismatch"], "other")

    def test_summary_distinguishes_sentinels(self):
        stats = Summary()
        for source in (toy(), toy(data=0), toy(data=0xFFFFFFFF), toy(data=20), toy(data=12)):
            stats.add(source)
        layout = stats.report()["layouts"]["1_1_48000_16_2"]
        self.assertEqual(layout["clips"], 5)
        self.assertEqual(layout["fits"], 2)
        self.assertEqual(layout["exact_end"], 1)
        self.assertEqual(layout["complete_frames"], 14)
        self.assertEqual(layout["physical_frames_to_eof"], 40)
        self.assertEqual(layout["data_zero"], 1)
        self.assertEqual(layout["data_ones"], 1)

    def test_mixed_coverage(self):
        stats = Summary()
        for blob in (None, b"bad", toy(), toy(), toy(riff=44), toy(rate=96000, stride=3)):
            stats.add(blob)
        result = stats.report()
        self.assertEqual(result["counts"], {"null": 1, "size": 1, "read": 4})
        self.assertEqual(result["differences"]["physical_minus_data"]["repeated"], {"0": 4})
        self.assertEqual(result["layouts"]["1_1_96000_16_3"]["format_valid"], 0)


if __name__ == "__main__":
    unittest.main()
