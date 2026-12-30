import hashlib
import io
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

from scripts import policy_apptek_net as net


class Reply(io.BytesIO):
    def __init__(self, raw, status=200, **headers):
        super().__init__(raw)
        self.status = status
        self.headers = headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class Network(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.requested = []
        self.replies = []
        self.now = 101.0
        self.url = net.resolve("test/en-AU/metadata.jsonl")

    @contextmanager
    def open(self, url):
        self.requested.append((self.now, url))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        with reply:
            yield reply

    def pause(self, elapsed):
        self.assertLessEqual(elapsed, 1.01)
        self.now += elapsed

    def transfer(self, cap=8000000):
        return net.Transfer(self.root, Mock(), cap=cap, opener=self.open, clock=lambda: self.now, sleep=self.pause)

    def test_pins_are_per_object_and_revision(self):
        self.assertIn("/resolve/8e1faa723f9b65fccc1ffb701323ec707ceb3b97/", self.url)
        self.assertIn("test%2Fen-AU", net.tree("test", "en-AU"))
        content = b"abcdef"
        oid = hashlib.sha1(b"blob 6\0" + content).hexdigest()
        for lfs in (False, True):
            entry = {"path": "test/en-AU/metadata.jsonl", "oid": oid, "size": 6, "type": "file"}
            if lfs:
                entry["lfs"] = {"oid": hashlib.sha256(content).hexdigest(), "size": 6, "pointerSize": 123}
            expected = net.pin(entry)
            net.verify(expected, content)
            for changed in (b"abcde", b"xxxxxx"):
                with self.assertRaises(ValueError):
                    net.verify(expected, changed)
        with self.assertRaises(ValueError):
            net.pin({**entry, "type": "directory"})
        with self.assertRaises(ValueError):
            net.pin({**entry, "lfs": {"oid": "0" * 64, "size": 5}})
        for path in ("../../keys", "https://other.org/key", "a/../b", "file?token=bad", "/test", "x\\y"):
            with self.assertRaises(ValueError):
                net.resolve(path)
        self.assertTrue(net.resolve("test/en-AU/audio/Home Service_channel1.wav").endswith("Home%20Service_channel1.wav"))
        for path in ("test/ /a", "test/ab /path", " test/x"):
            with self.assertRaises(ValueError):
                net.resolve(path)

    def test_whole_selection_must_fit_before_waves_begin(self):
        padding = 5 * net.REDIRECT + 1
        floor = net.EXEC["payload_bytes"] - padding
        self.assertTrue(net.fits(999, floor - 999))
        self.assertFalse(net.fits(999, floor - 998))
        self.assertFalse(net.fits(net.EXEC["payload_bytes"], 1))
        with self.assertRaises(ValueError):
            net.fits(-1, 1)

    def test_redirect_charge_survives_restart_and_rate_is_bounded(self):
        url = "https://us.aws.cdn.hf.co/xet-bridge-us/a?opaque=do-not-publish"
        self.replies = [Reply(b"go", 302, Location=url), Reply(b"abc"), Reply(b"x")]
        t = self.transfer()
        self.assertEqual(t.get(self.url, 3), b"abc")
        t = self.transfer()
        self.assertEqual(t.bytes, 5)
        self.assertEqual(t.get(net.resolve("test/en-IE/metadata.jsonl"), 3), b"x")
        self.assertEqual(self.transfer().bytes, 6)
        self.assertTrue(all(b[0] - a[0] >= 1.0 for a, b in zip(self.requested, self.requested[1:])))
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"opaque", path.read_bytes())

    def test_redirects_and_untrusted_hosts_fail_closed(self):
        for url in ("http://huggingface.co/abc", "https://user@huggingface.co/a", "https://evil.example/",
                    "https://huggingface.co.evil.example/", "https://hf.co:8080/a", "file:///etc/hosts"):
            with self.assertRaises(ValueError):
                net.permitted(url)
        self.replies = [Reply(b"no", 307, Location="https://huggingface.co.evil.example/")]
        with self.assertRaises(ValueError):
            self.transfer().get(self.url, 3)
        self.assertEqual(len(self.requested), 1)

    def test_failure_and_crash_cannot_reclaim_reserved_bandwidth(self):
        with self.assertRaises(ValueError):
            self.transfer(cap=9).get(self.url, 10)
        self.assertFalse(self.requested)
        self.replies = [TimeoutError(), Reply(b"x"), Reply(b"x")]
        with self.assertRaises(TimeoutError):
            self.transfer().get(self.url, 1000)
        prior = self.transfer().bytes
        self.assertGreaterEqual(prior, 1000)
        self.assertEqual(self.transfer().get(self.url, 1), b"x")
        self.assertEqual(self.transfer().get(self.url, 1), b"x")
        with self.assertRaises(ValueError):
            self.transfer().get(self.url, 1)
        self.assertEqual(len(self.requested), 3)
        self.assertEqual(self.transfer().bytes, prior + 2)

    def test_unsafe_size_or_encoding_never_returns_payload(self):
        self.replies = [Reply(b"abcd"), Reply(b"abc", **{"Content-Encoding": "gzip"}),
                        Reply(b"x", **{"Content-Length": "3"})]
        for _ in range(3):
            with self.assertRaises(ValueError):
                self.transfer().get(self.url, 3)
        self.assertGreaterEqual(self.transfer().bytes, 9)

    def test_reuse_is_verified_and_completion_is_immutable(self):
        raw = b"hello"
        name = "test/en-AU/metadata.jsonl"
        expected = net.pin({"path": name, "type": "file", "oid": hashlib.sha1(b"blob 5\0hello").hexdigest(), "size": 5})
        self.replies = [Reply(raw)]
        transfer = self.transfer()
        first = net.acquire(self.root, transfer, name, expected)
        self.assertEqual(first, net.acquire(self.root, self.transfer(), name, expected))
        self.assertEqual(len(self.requested), 1)
        path = net.local_file(self.root, name)
        self.assertEqual(path.read_bytes(), raw)
        path.write_bytes(b"stale")
        with self.assertRaises(ValueError):
            net.acquire(self.root, self.transfer(), name, expected)
        self.assertEqual(len(self.requested), 1)
