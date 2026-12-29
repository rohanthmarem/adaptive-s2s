import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .common import Rejected, sha
from .footer import URL
from .transfer import receive


class MemoryStream(io.BytesIO):
    def __init__(self, data, total, start, url=URL, status=206):
        super().__init__(data)
        self.url = url
        self.status = status
        self.headers = {"Content-Range": f"bytes {start}-{total - 1}/{total}"}
        self.calls = []

    def geturl(self):
        return self.url

    def open(self, request, timeout):
        self.calls.append((request.full_url, request.headers, timeout))
        return self


class TransferTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name).resolve() / "audio.parquet"
        self.data = b"PAR1" + bytes(120) + b"PAR1"
        self.start = sha(self.data)

    def fetch(self, source, **kwargs):
        return receive(self.path, source, len(self.data), self.start, launch=0, reserve=0, **kwargs)

    def test_exact_length_anonymous(self):
        src = MemoryStream(self.data, len(self.data), 0)
        result = self.fetch(src)
        self.assertEqual(result, {"received": 128, "bytes": 128, "sha256": sha(self.data)})
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertEqual(src.calls, [(URL, {"Range": "bytes=0-127", "Accept-encoding": "identity"}, 7)])
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        with self.assertRaisesRegex(Rejected, "source_path"):
            self.fetch(src)
        self.assertEqual(len(src.calls), 1)

    def test_truncation_and_authorized_prefix(self):
        partial = MemoryStream(self.data[:32], len(self.data), 0)
        with self.assertRaisesRegex(Rejected, "truncated"):
            self.fetch(partial)
        self.assertFalse(self.path.exists())
        self.assertEqual(len(partial.calls), 1)
        rest = MemoryStream(self.data[32:], len(self.data), 32)
        with self.assertRaisesRegex(Rejected, "unexpected_partial"):
            self.fetch(rest)
        with self.assertRaisesRegex(Rejected, "resume_identity"):
            self.fetch(rest, offset=32, prefix=sha(b"changed"))
        self.assertFalse(rest.calls)
        result = self.fetch(rest, offset=32, prefix=sha(self.data[:32]))
        self.assertEqual(result["received"], 96)
        self.assertEqual(rest.calls[0][1]["Range"], "bytes=32-127")
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_space_and_symlinks_block_before_request(self):
        src = MemoryStream(self.data, len(self.data), 0)
        with patch("scripts.reasoning_audio_repair.transfer.shutil.disk_usage") as disk:
            disk.return_value.free = len(self.data) - 1
            with self.assertRaisesRegex(Rejected, "disk_headroom"):
                self.fetch(src)
        self.path.with_suffix(".part").symlink_to(self.path)
        with self.assertRaisesRegex(Rejected, "unexpected_partial"):
            self.fetch(src)
        self.assertFalse(src.calls)

    def test_rejected_payloads_never_promoted(self):
        wrong_length = MemoryStream(self.data, 128, 0)
        wrong_length.headers["Content-Length"] = "127"
        wrapped = MemoryStream(self.data, 128, 0)
        wrapped.headers["Content-Encoding"] = "gzip"
        cases = [
            MemoryStream(self.data, 128, 0, status=200),
            MemoryStream(self.data, 128, 0, url="https://somewhere.invalid/secret"),
            MemoryStream(self.data, 128, 1),
            MemoryStream(self.data + b"x", 128, 0),
            MemoryStream(bytes(128), 128, 0),
            wrong_length,
            wrapped,
        ]
        for i, src in enumerate(cases):
            self.path = self.path.with_name(f"blob{i}.parquet")
            with self.subTest(i=i), self.assertRaises(Rejected):
                self.fetch(src)
            self.assertFalse(self.path.exists())
            self.assertEqual(len(src.calls), 1)


if __name__ == "__main__":
    unittest.main()
