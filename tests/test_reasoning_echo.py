import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request

from scripts import reasoning_echo as echo
from scripts import reasoning_echo_guard as guard
from scripts.reasoning_styletalk_stage import enforce


def encode(data):
    return json.dumps(data).encode()


def fixture(source):
    return encode([{
        "case_id": f"private-{index}",
        "speak_A": "synthetic secret",
        "target_audio_info": {"target_input_audio_file": "demo.wav"},
        "responses": [{"text": "restricted"}],
        "Confidential": {"text": "hidden"},
        f"secret_{index}": 123,
    } for index in range(echo.COUNTS[source])])


def entry(path, raw):
    return {"path": path, "type": "file", "oid": echo.git_blob(raw), "size": len(raw)}


class Registry:
    def __init__(self):
        self.requests = []
        self.blobs = {s: fixture(s) for s in echo.COUNTS}

    def read(self, url, expected=None):
        self.requests.append(url)
        parts = urlsplit(url)
        for source, raw in self.blobs.items():
            prefix = f"data_{source}"
            if parts.path == echo.tree_path(source, False):
                return encode([entry(echo.source_path(source), raw),
                               {"type": "directory", "path": prefix + "/audio"}]), None
            if parts.path == echo.tree_path(source, True):
                folder = prefix + "/audio/"
                if "cursor=" not in parts.query:
                    return encode([entry(folder + "demo.wav", b"1")]), url + "&cursor=next"
                return encode([entry(folder + "second.wav", b"2")]), None
            if parts.path == f"/datasets/{echo.REPO}/raw/{echo.REV}/{echo.source_path(source)}":
                return raw, None
        raise AssertionError("Unexpected request")


class Acquisition(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.folder = Path(self.tempdir.name)
        self.repo = Registry()

    def test_sealed_before_index_body(self):
        def read(url, expected=None):
            if "/raw/" in url:
                self.assertTrue((self.folder / "pins.json").exists())
            return self.repo.read(url)

        report = echo.acquire(self.folder, read)
        self.assertEqual(len(self.repo.requests), 8)
        self.assertTrue(all(echo.REV in url and ".wav" not in url for url in self.repo.requests))
        for source, n in echo.COUNTS.items():
            self.assertEqual(report[source]["count"], n)
            self.assertEqual(report[source]["inventory"]["files"], 2)
            self.assertEqual(report[source]["fields"]["target_audio_info.target_input_audio_file"], {"str": n})
            self.assertEqual(report[source]["fields"]["responses.[].text"], {"str": n})
            self.assertEqual(report[source]["suppressed_key_occurrences"], n * 2)
            self.assertEqual((self.folder / f"{source}.json").read_bytes(), self.repo.blobs[source])
        for value in (b"secret", b"private-", b".wav", b"Confidential", b"restricted", b"hidden"):
            self.assertNotIn(value, encode(report))

    def test_reject_corruption_before_parsing(self):
        def corrupt(url, expected=None):
            raw, link = self.repo.read(url)
            if "/raw/" in url:
                raw = raw[:-1] + b"?"
            return raw, link

        with self.assertRaisesRegex(echo.Stop, "source_git"):
            echo.acquire(self.folder, corrupt)
        self.assertFalse((self.folder / "human.json").exists())

    def test_reject_partial_population(self):
        self.repo.blobs["human"] = b"[]"
        with self.assertRaisesRegex(echo.Stop, "row_count"):
            echo.acquire(self.folder, self.repo.read)
        self.assertFalse((self.folder / "schema.json").exists())

    def test_tree_refuses_outside_path_or_conflicting_entry(self):
        for name in ["data_human/other/file", "data_human/audio/../file", "data_synthesis/audio/file"]:
            with self.assertRaisesRegex(echo.Stop, "tree_path"):
                echo.listing("human", True, lambda url: (encode([entry(name, b"x")]), None))
        duplicate = entry(echo.source_path("human"), b"x")
        with self.assertRaisesRegex(echo.Stop, "tree_conflict"):
            echo.listing("human", False, lambda url: (encode([duplicate, duplicate]), None))

    def test_reject_loop_or_other_page_location(self):
        path = echo.tree_path("human", True)
        url = echo.ORIGIN + path + "?recursive=true"
        for link in [url.replace(echo.REV, "main"), url.replace("https:", "http:"),
                     url.replace("huggingface.co", "elsewhere.invalid"), url + "&redirect=1",
                     url.replace("recursive=true", "recursive=false"), url + "&cursor=a&cursor=b"]:
            with self.assertRaises(echo.Stop):
                echo.validate_link(link, path, True)
        with self.assertRaisesRegex(echo.Stop, "page_limit"):
            echo.listing("human", True, lambda source: (encode([entry("data_human/audio/fake", b"x")]), source))

    def test_redirect_cannot_escape_allowlist(self):
        req = Request(f"{echo.ORIGIN}/datasets/{echo.REPO}/resolve/{echo.REV}/{echo.source_path('human')}")
        for url in ("https://elsewhere.invalid", echo.ORIGIN + "/audio",
                    f"{echo.ORIGIN}/api/resolve-cache/datasets/{echo.REPO}/{echo.REV}/{echo.source_path('synthesis')}"):
            with self.assertRaises(echo.Stop):
                echo.PinnedRedirect().redirect_request(req, None, 302, "", {}, url)

    def test_literal_percent_slash_equivalence_only(self):
        path = echo.tree_path("human", True)
        url = echo.ORIGIN + path + "?recursive=true&cursor=abc%2B123"
        for separator in ("/", "%2F", "%2f"):
            link = url.replace("data_human/audio", "data_human" + separator + "audio")
            self.assertEqual(echo.validate_link(echo.next_page(url, link), path, True), url)
        for separator in ("//", "/./", "/../", "%252F", "%2F%2f", "%2F..%2F", "/%2e/", "\\", "%5C", "/x/../"):
            with self.assertRaises(echo.Stop):
                link = url.replace("data_human/audio", "data_human" + separator + "audio")
                echo.validate_link(echo.next_page(url, link), path, True)
        for authority in ("//huggingface.co", "https://huggingface.co@other.invalid",
                          "https://user@huggingface.co", "https://huggingface.co:443", "http://huggingface.co"):
            with self.assertRaises(echo.Stop):
                echo.validate_link(echo.next_page(url, url.replace(echo.ORIGIN, authority)), path, True)

    def test_recovery_reads_only_tree_metadata(self):
        first = echo.acquire(self.folder, self.repo.read)
        echo.save(self.folder / "guard.json", {"reason": "link_path"})
        retry = self.folder / "retry"
        retry.mkdir()
        expected = {"guard": {"reason": "link_path"}, "files": {
            k: {f: v[f] for f in ("size", "git_blob", "sha256", "count")} for k, v in first.items()}}
        self.repo.requests.clear()
        result = echo.recover(retry, self.repo.read, {}, self.folder.resolve(), expected)
        self.assertEqual(first, result)
        self.assertEqual(len(self.repo.requests), 4)
        self.assertTrue(all("/tree/" in url and "/audio?" in url for url in self.repo.requests))
        expected["files"]["human"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(echo.Stop, "cache_sha"):
            echo.recover(retry, self.repo.read, {}, self.folder.resolve(), expected)

    def test_git_blob_and_lfs(self):
        self.assertEqual(echo.git_blob(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        raw = b"abc"
        info = echo.file_info(entry("fake", b"xyz") | {"lfs": {"size": len(raw), "oid": echo.sha(raw)}})
        echo.verify_source(raw, info)
        with self.assertRaisesRegex(echo.Stop, "source_lfs"):
            echo.verify_source(b"xyz", info)
        with self.assertRaisesRegex(echo.Stop, "source_size"):
            echo.verify_source(b"xy", info)

    def test_lfs_redirect_has_to_match_the_pinned_object(self):
        req = Request(f"{echo.ORIGIN}/datasets/{echo.REPO}/resolve/{echo.REV}/{echo.source_path('human')}")
        link = "https://cas-bridge.xethub.hf.co/xet-bridge-us/object"
        driver = echo.PinnedRedirect("a" * 64)
        headers = {"X-Linked-Etag": "b" * 64, "X-Repo-Commit": echo.REV}
        with self.assertRaisesRegex(echo.Stop, "redirect_binding"):
            driver.redirect_request(req, None, 302, "", headers, link)
        headers["X-Linked-Etag"] = "a" * 64
        self.assertEqual(driver.redirect_request(req, None, 302, "", headers, link).full_url, link)

    def test_duplicate_keys_fail_closed(self):
        with self.assertRaisesRegex(echo.Stop, "duplicate_key"):
            echo.parse(b'{"x":{"y":1,"y":2}}')

    def test_secret_free_failures(self):
        self.assertEqual(guard.reason(ValueError("protected")), "ValueError")
        self.assertEqual(guard.reason(HTTPError("sensitive", 404, "secret", {}, None)), "http_404")
        self.assertEqual(guard.reason(KeyError("sensitive")), "KeyError")

    def test_private_receipts_cannot_be_replaced(self):
        path = self.folder / "receipt.json"
        echo.save(path, {"ok": True})
        with self.assertRaises(FileExistsError):
            echo.save(path, {"ok": False})
        self.assertEqual(echo.parse(path.read_bytes()), {"ok": True})


class Safety(unittest.TestCase):
    def test_window_budget(self):
        start, end = [datetime.fromisoformat(d).timestamp() for d in guard.WINDOW]
        guard.validate_window(start)
        guard.validate_window(end - 123)
        for stamp in [start - 1, end - 122, end]:
            with self.assertRaisesRegex(echo.Stop, "window"):
                guard.validate_window(stamp)

    def test_every_floor(self):
        start = datetime.fromisoformat(guard.WINDOW[0]).timestamp()
        for launch in [False, True]:
            baseline = [9, 1, 0, 0, 250]
            enforce(guard.LIMITS, start, launch, *baseline)
            for index, value in enumerate([8.99, 2, 0.01, 1, 250.01]):
                trial = baseline.copy()
                trial[index] = value
                with self.assertRaises(ValueError):
                    enforce(guard.LIMITS, start, launch, *trial)

    def test_wrong_source_pin(self):
        with self.assertRaisesRegex(echo.Stop, "protocol"):
            guard.validate_plan("0" * 40)

    def test_unsupervised_worker_rejected(self):
        with patch.dict(os.environ, {"ECHO_SUPERVISOR": "0"}):
            with self.assertRaisesRegex(echo.Stop, "supervisor"):
                guard.worker("0" * 40)
