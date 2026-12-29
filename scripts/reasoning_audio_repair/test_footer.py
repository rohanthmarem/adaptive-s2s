import io
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import footer
from .common import Rejected, load, seal


class Response(io.BytesIO):
    def __init__(self, data, first, last, size, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes {first}-{last}/{size}"}

    def geturl(self):
        return footer.URL


class MemorySource:
    def __init__(self, data):
        self.data = data
        self.calls = []

    def open(self, request, timeout):
        first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        self.calls.append((first, last))
        return Response(self.data[first:last + 1], first, last, len(self.data))


class FooterTest(unittest.TestCase):
    def test_range_does_not_touch_rows(self):
        suffix = b"mock" + struct.pack("<I4s", 4, b"PAR1")
        data = b"PAR1" + bytes(100) + suffix
        opener = MemorySource(data)
        self.assertEqual(footer.fetch(opener, len(data)), suffix)
        self.assertEqual(opener.calls, [(108, 115), (104, 107)])

    def test_large_tail_rejected_before_next_range(self):
        opener = MemorySource(b"PAR1" + struct.pack("<I4s", footer.LIMIT + 1, b"PAR1"))
        with self.assertRaisesRegex(Rejected, "invalid_footer"):
            footer.fetch(opener, len(opener.data))
        self.assertEqual(len(opener.calls), 1)

    def test_range_rejections(self):
        for answer in [Response(b"", 1, 8, 32, 200), Response(b"", 1, 8, 32), Response(b"hi", 0, 7, 32),
                       Response(bytes(10), 0, 7, 32)]:
            with self.assertRaises(Rejected):
                footer.interval(SimpleNamespace(open=lambda *args, **kwargs: answer), 0, 7, 32)
        self.assertTrue(footer.allowed("https://cas-bridge.xethub.hf.co/file"))
        self.assertTrue(footer.allowed("https://us.aws.cdn.hf.co/file"))
        for url in ("http://huggingface.co/file", "https://huggingface.co.test/file",
                    "https://user@huggingface.co/file", "https://huggingface.co:777/file"):
            self.assertFalse(footer.allowed(url))

    def test_columns_and_selected_groups(self):
        def group(i):
            def column(j):
                start = 4 + 16 * i + 8 * j
                return SimpleNamespace(path_in_schema=("ID", "AUDIO.bytes")[j], has_dictionary_page=True,
                                       dictionary_page_offset=start, data_page_offset=start + 2,
                                       total_compressed_size=8, total_uncompressed_size=20, file_path="",
                                       physical_type="BYTE_ARRAY")
            return SimpleNamespace(num_columns=2, num_rows=i + 1, column=column)

        meta = SimpleNamespace(num_rows=3, num_row_groups=2, num_columns=2, serialized_size=4, row_group=group)
        summary = footer.summarize(meta, bytes(12), size=48, rows=3)
        self.assertEqual(footer.projection(summary, {"AUDIO"}, [1]),
                         {"bytes": 8, "max_single_column_raw": 20, "groups": 1, "selected_rows_upper": 2})
        with self.assertRaisesRegex(Rejected, "column_outside_file"):
            footer.summarize(meta, bytes(12), size=47, rows=3)

    def test_immutable_records(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "x.json"
            key = seal(path, "toy", [2])
            self.assertEqual(load(path, "toy", key), [2])
            self.assertEqual(seal(path, "toy", [2]), key)
            with self.assertRaisesRegex(Rejected, "immutable_output"):
                seal(path, "toy", [3])
            with self.assertRaisesRegex(Rejected, "wrong_study"):
                load(path, "other")


if __name__ == "__main__":
    unittest.main()
