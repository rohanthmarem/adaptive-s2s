import io
import stat
import struct
import tempfile
import unittest
import zipfile
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

from scripts.policy_p104 import FETCH, FILES, Fault, digest, encode, sha
from scripts.policy_p104 import archive, origin, panel, run, transfer


def idle():
    pass


def riff(samples=(0.1, 0.2), rate=16000, metadata=b"", fact=None):
    pcm = struct.pack("<" + "d" * len(samples), *samples)
    fmt = struct.pack("<HHIIHHH", 3, 1, rate, rate * 8, 8, 64, 0)
    payload = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + metadata
    payload += b"fact" + struct.pack("<II", 4, len(samples) if fact is None else fact)
    payload += b"data" + struct.pack("<I", len(pcm)) + pcm
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def zipped(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, raw in entries:
            z.writestr(name, raw)
    return buf.getvalue()


def release(phase, extra=()):
    question = {
        "question_id": f"private-{phase}", "utterance": "private input", "utterance_audio": "./in.wav",
        "context": "private scenario", "response": "private common reply",
        "options": {"opt-B": "right.wav", "opt_A": "left-goodPara.wav"},
    }
    return zipped([
        (f"dataset/phase{phase}-test_emovdb_release.json", encode([question, *extra])),
        ("dataset/in.wav", riff()), ("dataset/left-goodPara.wav", riff((0.25,))),
        ("dataset/right.wav", riff((0.75,))),
    ])


def file_info(name, raw):
    return {"name": name, "sha256": sha(raw), "bytes": len(raw)}


Track = namedtuple("Track", "rate frames sha")


def synthetic_index():
    tracks = [Track(16000, 2, bytes([i]) * 32) for i in range(6)]
    hits = {
        tracks[0]: [("one", "neutral", (1, "neutral"))],
        tracks[1]: [("two", "amused", (1, "amused"))],
        tracks[2]: [("two", "anger", (1, "anger")), ("one", "anger", (1, "anger"))],
        tracks[3]: [("one", "anger", (1, "amused"))],
        tracks[4]: [("two", "neutral", (2, "neutral"))],
        tracks[5]: [("one", "amused", (2, "amused"))],
    }
    rates = {t.sha: {16000} for t in tracks}
    rates[tracks[4].sha].add(44100)
    ids = [origin.track_id(t) for t in tracks]
    scripts = {
        "arctic_a0001": "Alpha", "arctic_b0001": "Beta", "arctic_a0002": "Same", "arctic_b0002": "Same",
    }
    variants = {"recode": {ids[0]}, "multiple": {ids[0], ids[1]}}
    prior = {ids[0]: (digest("alpha"), digest("arctic_a0001"))}
    return origin.Index(hits, rates, variants, prior, set(prior), scripts), ids


class ArchiveTests(unittest.TestCase):
    def test_preserve_exact_native_payload_and_rate(self):
        original = archive.wave(riff())
        self.assertEqual(original, archive.wave(riff(metadata=b"JUNK\x03\x00\x00\x00abc\0")))
        self.assertNotEqual(original["id"], archive.wave(riff(rate=44100))["id"])
        self.assertNotEqual(original["id"], archive.wave(riff((0.1, 0.2000000001)))["id"])
        expected = Track(16000, 2, bytes.fromhex(sha(struct.pack("<dd", 0.1, 0.2))))
        self.assertEqual(original["id"], origin.track_id(expected))
        for bad in (riff()[:-1], riff(fact=3), riff((float("nan"),)), riff((float("inf"),)), b"RIFF"):
            with self.assertRaises(Fault):
                archive.wave(bad)

    def test_release_uses_letters_not_dict_order_and_keeps_all_rows(self):
        raw = release(1, (None, {}, {"question_id": 7, "context": "missing"}))
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            rows = archive.Reader(z, 1, idle).rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["issues"], [])
        self.assertEqual(rows[0]["menu"][0], archive.wave(riff((0.25,))))
        self.assertEqual(rows[0]["path_hints"], 1)
        self.assertEqual(rows[0]["reply"], digest("private common reply"))
        self.assertTrue(all(row["issues"] for row in rows[1:]))
        self.assertNotIn(b"private", encode(rows))
        self.assertNotIn(b".wav", encode(rows))

    def test_unsafe_archives_and_collisions(self):
        link = zipfile.ZipInfo("hidden")
        link.external_attr = stat.S_IFLNK << 16
        for entries in (
            [("../x", b"x")], [("/x", b"x")], [("dir\\x", b"x")], [("x", b"x"), ("X", b"y")],
            [(link, b"./file")], [("dir/x", b"x"), ("dir/./x", b"x")],
        ):
            with zipfile.ZipFile(io.BytesIO(zipped(entries))) as z, self.assertRaises(Fault):
                archive.members(z)

    def test_uncertain_lookup_and_equal_options(self):
        entry = {"question_id": "x", "context": "same", "utterance_audio": "in.wav",
                 "options": {"A": "a.wav", "B": "b.wav"}}
        raw = zipped([
            ("inner/phase2-test_emovdb_release.json", encode([entry])),
            ("in.wav", riff()), ("inner/in.wav", riff()), ("a.wav", riff()), ("b.wav", riff()),
        ])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            row = archive.Reader(z, 2, idle).rows()[0]
        self.assertEqual(row["issues"], ["identical_options", "input_ambiguous_path"])
        self.assertIsNone(panel.ordered_menu(row))
        paths = {"A": {"audio": "a", "text": "Hello."}, "B": {"audio": "b", "text": "hello"}}
        self.assertEqual(archive.declarations({"options": paths})[2], "parallel")
        self.assertEqual(archive.declarations({"options": paths, "response": "Changed"})[2], "different")

    def test_exact_key_contract_and_no_external_task(self):
        raw = zipped([
            ("phase1-test_emovdb_answers.jsonl", b'{"question_id":"1","answer":"opt-A"}\n'),
            ("phase2-test_emovdb_answers.json", b'{"answers":{"2":"opt_B"}}'),
            ("phase1-test_meld_answers.json", b"ignored invalid data"),
        ])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            self.assertEqual(archive.keys(z, idle), [(1, digest("1"), "A"), (2, digest("2"), "B")])
        self.assertNotEqual(archive.key_id("01"), archive.key_id(1))
        self.assertIsNone(archive.key_id(True))
        for value in ("C", 1, "A because", "goodPara", None):
            self.assertIsNone(archive.letter(value))
        with self.assertRaises(Fault):
            archive.parse_records(b'{"x":"A","x":"B"}', "answers.json")

    def test_unique_origin_only_and_separate_script_evidence(self):
        index, ids = synthetic_index()
        prior = index.lookup({"id": ids[0]}, digest("beta"))
        self.assertTrue(prior["contradicts"])
        self.assertTrue(prior["aeq"] and prior["p40"])
        self.assertEqual(index.lookup({"id": ids[1]}, digest("beta"))["full"], digest("arctic_b0001"))
        self.assertNotIn("full", index.lookup({"id": ids[1]}))
        self.assertEqual(index.lookup({"id": ids[2]})["reader_count"], 2)
        self.assertEqual(index.lookup({"id": ids[3]})["status"], "unknown_role")
        self.assertEqual(index.lookup({"id": ids[4]})["status"], "ambiguous")
        self.assertEqual(index.lookup({"id": ids[5]}, digest("same"))["source"], "ambiguous_series")
        recode = index.lookup({"id": "recode"})
        self.assertTrue(recode["recode_p40"])
        self.assertEqual(recode["diagnostic"]["role"], "neutral")
        self.assertNotIn("reader", recode)
        self.assertEqual(index.lookup({"id": "multiple"})["status"], "ambiguous_recode")
        self.assertEqual(index.lookup({"id": "other"})["status"], "unmatched")
        self.assertEqual(index.lookup(None)["status"], "unreadable")

    def test_original_shard_scope_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            self.assertEqual(origin.checkpoint(base, 1, "pin", lambda: [1, 2]), [1, 2])
            self.assertEqual(origin.checkpoint(base, 1, "pin", lambda: self.fail()), [1, 2])
            with self.assertRaises(Fault):
                origin.checkpoint(base, 1, "changed", lambda: self.fail())


def recording(identity):
    return {"id": digest(identity), "rate": 16000, "frames": 2, "kind": 3, "bits": 64, "channels": 1}


def pair(n, *, phase=1, flip=True, reverse=False):
    rows = []
    keys = []
    for j in (0, 1):
        qid = digest([phase, n, j])
        user = recording(["input", phase, n, j])
        source = {
            "status": "identified", "reader": digest(["reader", n % 2]), "rate": 16000,
            "role": ("amused" if n % 2 else "anger") if j else "neutral", "number": n + 1,
            "script": digest(["words", n]), "full": digest(["full", n]), "source": "aeq_arctic",
            "aeq": True, "p40": not j, "contradicts": False, "script_aeq": True, "declared_aeq": True,
            "script_p40": True, "declared_p40": True,
        }
        left = recording(["candidate", n, 0])
        right = recording(["candidate", n, 1])
        reordered = bool(j and reverse)
        rows.append({
            "phase": phase, "id": qid, "group": None, "context": digest(["context", n]),
            "user": user, "menu": [right, left] if reordered else [left, right], "origin": source,
            "options": [{"status": "unmatched"}, {"status": "unmatched"}],
            "utterance": source["script"], "reply": digest(["response", n]), "provenance": "common",
            "issues": [], "embedded": False, "path_hints": 0,
        })
        selected = right if flip and j else left
        keys.append((phase, qid, "AB"[rows[-1]["menu"].index(selected)]))
    return rows, keys


def full_fixture():
    rows, labels = [], []
    for n in range(30):
        entries, answers = pair(n, phase=1 + n // 15, flip=n < 20, reverse=n % 2 == 1)
        rows.extend(entries)
        labels.extend(answers)
    return rows, labels


def scored(rows, keys):
    return panel.census(rows, keys, panel.population(rows), idle)


class PanelTests(unittest.TestCase):
    def test_boundaries_and_reversal(self):
        rows, keys = full_fixture()
        summary = panel.population(rows)
        report = panel.census(rows, keys, summary, idle)
        self.assertFalse(report["support"]["veto"])
        self.assertFalse(report["support"]["model_authorized"])
        self.assertFalse(report["support"]["training_allowed"])
        self.assertEqual(summary["pooled"]["coverage"]["users"]["p40"]["positions"], 30)
        self.assertEqual(summary["pooled"]["coverage"]["users"]["aeq"]["positions"], 60)
        self.assertEqual(summary["pooled"]["coverage"]["candidates"]["positions"], 120)
        self.assertEqual(summary["pooled"]["user_transcript"]["verified_unique"], 30)
        result = report["paired"]["pooled"]
        self.assertEqual(result["funnel"]["strict"], 30)
        self.assertEqual(result["strict_support"]["qualifying_flip_readers"], 2)
        for direction in ("same_order", "reversed"):
            self.assertEqual(result["fixed_menu_order"]["strict"][direction], {"flip": 10, "invariant": 5, "unkeyed": 0})
        self.assertEqual(report, scored(rows[::-1], keys[::-1]) | {"join_sha256": report["join_sha256"]})
        for value in (rows[0]["user"]["id"], rows[0]["menu"][0]["id"], rows[0]["id"], rows[0]["origin"]["reader"]):
            self.assertNotIn(value.encode(), encode([summary, report]))

    def test_invalid_key_and_duplicates_counted(self):
        rows, keys = full_fixture()
        for changed in (
            keys[:-1], keys + keys[:1], keys + [(1, keys[0][1], "B")],
            keys[1:] + [(1, keys[0][1], None)], keys + [(2, "extra", "A")],
        ):
            result = scored(rows, changed)
            self.assertIn("invalid_keys", result["support"]["reasons"])
            self.assertEqual(result["paired"]["pooled"]["rows"], 60)
        duplicate = rows + [dict(rows[0])]
        result = scored(duplicate, keys)
        self.assertEqual(result["paired"]["pooled"]["key_states"]["duplicate_id"], 2)
        self.assertEqual(result["paired"]["pooled"]["rows"], 61)
        self.assertTrue(result["support"]["veto"])

    def test_unknown_namespace_no_cross_phase_guess(self):
        left, first = pair(3, phase=1)
        right, second = pair(3, phase=2)
        right[0]["id"] = left[0]["id"]
        keys = first + [(2, left[0]["id"], second[0][2]), second[1]]
        rows = left + right
        result = scored(rows, keys)
        self.assertEqual(result["paired"]["pooled"]["key_states"], {"valid": 4})
        self.assertEqual(result["paired"]["pooled"]["funnel"]["context"], 2)
        self.assertEqual(result["paired"]["pooled"]["strict_support"]["flip_scripts"], 1)
        bad = scored(rows, [(0, a, b) for _, a, b in keys])
        self.assertEqual(bad["keys"]["errors"]["unknown_namespace"], 2)
        self.assertEqual(bad["paired"]["pooled"]["key_states"]["ambiguous"], 2)

    def test_repeated_exact_stimulus_cannot_supply_support(self):
        for flip in (True, False):
            rows, keys = pair(1, reverse=True, flip=flip)
            rows[1]["user"] = rows[0]["user"]
            joined, _ = panel.join(rows, keys)
            out = panel.paired(joined, idle)
            table = out["fixed_menu_order"]["identical_user"]["reversed"]
            self.assertEqual(out["funnel"]["strict"], 0)
            self.assertEqual(out["conflicting_repeat_groups"], int(flip))
            self.assertEqual(table["flip" if flip else "invariant"], 1)

    def test_unverified_or_unequal_matched_factors(self):
        for field, value in (
            ("rate", 44100), ("reader", None), ("role", "neutral"), ("script", None),
            ("full", "other"), ("contradicts", True),
        ):
            rows, keys = pair(0)
            rows[0]["origin"][field] = value if field != "role" else "anger"
            result = panel.paired(panel.join(rows, keys)[0], idle)
            self.assertEqual(result["funnel"]["strict"], 0, field)
        for field, value in (("reply", None), ("group", "other"), ("context", "other"), ("menu", [])):
            rows, keys = pair(0)
            rows[1][field] = value
            self.assertEqual(panel.paired(panel.join(rows, keys)[0], idle)["funnel"]["strict"], 0)

    def test_independent_script_union_and_reader_veto(self):
        rows, keys = full_fixture()
        for row in rows[-2:]:
            for field in ("full", "script"):
                row["origin"][field] = rows[0]["origin"][field]
        result = scored(rows, keys)
        support = result["paired"]["pooled"]["strict_support"]
        self.assertEqual(support["independent_scripts"], 29)
        self.assertEqual(support["both_endpoints"], 1)
        self.assertIn("insufficient_independent_scripts", result["support"]["reasons"])
        for row in rows[12:40]:
            row["origin"]["reader"] = rows[0]["origin"]["reader"]
        self.assertIn("insufficient_flip_readers", scored(rows, keys)["support"]["reasons"])


class Response(io.BytesIO):
    def __init__(self, status, body, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class Client:
    def __init__(self, host, replies, calls):
        self.host = host
        self.replies = replies
        self.calls = calls

    def request(self, method, target, headers):
        self.calls.append((self.host, method, target, headers))

    def getresponse(self):
        return self.replies.pop(0)

    def close(self):
        pass


class TransferTests(unittest.TestCase):
    def test_registered_metadata_and_quota(self):
        self.assertEqual(sum(f["bytes"] for f in FILES), 283388636)
        self.assertEqual(FETCH["ceiling_bytes"], 360000000)
        total = sum(
            transfer.reservation(0, f, start, "")["charged"] for f in FILES
            for start in range(0, f["bytes"], FETCH["request_bytes"])
        )
        self.assertLess(total, FETCH["ceiling_bytes"])
        self.assertGreater(total, FETCH["source_bytes"])

    def test_only_anonymous_https_on_declared_hosts(self):
        for url in (
            "http://huggingface.co/x", "https://user@huggingface.co/x", "https://huggingface.co:8080/x",
            "https://huggingface.co.example.org/x", "https://127.0.0.1/x", "https://huggingface.co/x#secret",
            "https://huggingface.co//wrong.example.net", "https://huggingface.co/x\ny",
        ):
            with self.assertRaises(Fault):
                transfer.endpoint(url)
        calls = []
        replies = [
            Response(302, b"", Location="https://cas-bridge.xethub.hf.co/test"),
            Response(206, b"def", **{"Content-Range": "bytes 3-5/7", "Content-Length": "3"}),
        ]
        body = transfer.block(file_info("test.zip", b"abcdefg"), 3, 3, idle, lambda h: Client(h, replies, calls))
        self.assertEqual(body, b"def")
        self.assertEqual(len(calls), 2)
        for host, method, target, headers in calls:
            self.assertEqual(method, "GET")
            self.assertNotIn("Authorization", headers)
            self.assertNotIn("Cookie", headers)
            self.assertEqual(headers["Range"], "bytes=3-5")
            self.assertEqual(headers["Accept-Encoding"], "identity")

    def test_response_bounds_and_no_implicit_retry(self):
        info = file_info("test.zip", b"abcdefg")
        for response, fault in (
            (Response(200, b"abcdefg"), Fault),
            (Response(206, b"abc", **{"Content-Range": "bytes 0-2/7"}), Fault),
            (Response(206, b"def", **{"Content-Range": "bytes 3-5/9"}), Fault),
            (Response(206, b"defg", **{"Content-Range": "bytes 3-5/7"}), Fault),
            (Response(206, b"de", **{"Content-Range": "bytes 3-5/7"}), ConnectionError),
            (Response(302, b"", Location="https://example.org/steal"), Fault),
        ):
            calls = []
            with self.assertRaises(fault):
                transfer.block(info, 3, 3, idle, lambda h: Client(h, [response], calls))
            self.assertEqual(len(calls), 1)

    def test_durable_charge_and_verified_only_resume(self):
        blob = b"synthetic"
        info = file_info("archive.zip", blob)
        calls = []

        def request(file, start, size, guard):
            calls.append(start)
            if len(calls) == 2:
                raise run.Hold("pressure")
            return blob[start:start + size]

        with tempfile.TemporaryDirectory() as tmp, patch.dict(FETCH, request_bytes=4):
            root = Path(tmp).resolve()
            with self.assertRaises(run.Hold):
                transfer.collect(root, idle, request, [info])
            summary = transfer.collect(root, idle, request, [info])
            self.assertEqual(calls, [0, 4, 4, 8])
            self.assertEqual(summary["attempts"], 4)
            self.assertEqual(summary["interrupted"], 1)
            self.assertGreater(summary["charged_bytes"], len(blob) + 4)
            self.assertEqual(summary, transfer.collect(root, idle, request, [info]))
            self.assertEqual((root / "archive.zip").read_bytes(), blob)
            (root / "range/0000.block").write_bytes(b"xxxx")
            with self.assertRaises(Fault):
                transfer.collect(root, idle, request, [info])
            self.assertEqual(calls, [0, 4, 4, 8])

    def test_wrong_digest_or_precharge_prevent_completion(self):
        blob = b"synthetic"
        info = file_info("archive.zip", blob)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with self.assertRaises(Fault):
                transfer.collect(root, idle, lambda *args: self.fail(), [info], ceiling=len(blob))
            self.assertFalse(list((root / "range").glob("*.begin")))
            with self.assertRaises(Fault):
                transfer.collect(root, idle, lambda *args: b"x" * len(blob), [info])
            self.assertFalse((root / "archive.zip").exists())


class RuntimeTests(unittest.TestCase):
    def test_hold_before_start_and_during_window(self):
        with self.assertRaises(run.Hold):
            run.Guard(20, sample=lambda: (2, 0, 0))
        with self.assertRaises(run.Hold):
            run.Guard(20, sample=lambda: (1, 0, 0), peak=lambda: run.CAP + 1)
        for point in ((1, 5, 0), (2, 3, 0), (1, 4, 1)):
            samples = iter(((1, 4, 0), point, (1, 0, 0)))
            guard = run.Guard(20, sample=lambda: next(samples))
            with self.assertRaises(run.Hold):
                guard()
            with self.assertRaises(run.Hold):
                guard()
        times = iter((0, 0, 6))
        guard = run.Guard(5, sample=lambda: (1, 0, 0), clock=lambda: next(times))
        with self.assertRaises(run.Hold):
            guard()

    def test_committed_receipt_required_and_unclosed_window_charged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            header, previous = run.lineage(root, "synthetic", "lock")
            self.assertFalse(previous)
            journal = run.run_journal(root, header)
            journal.begin(12)
            journal = run.run_journal(root, header)
            journal.begin(10)
            journal.put({"passed": True, "tests": 20})
            journal.close("complete", 1, 100)
            report = run.publication(header, journal)
            self.assertEqual(report["resources"]["seconds"], 13)
            self.assertEqual(report["resources"]["interrupted_reservations"], 1)
            path = str(run.receipt("synthetic"))
            with patch.object(run.io, "committed", return_value={path: encode(report)}):
                higher, parents = run.lineage(root, "fetch", "lock")
                self.assertEqual(higher["parents"]["synthetic"], digest(report))
                self.assertTrue(parents["synthetic"]["passed"])
            with patch.object(run.io, "committed", return_value={path: b"{}"}), self.assertRaises(Fault):
                run.lineage(root, "fetch", "lock")

    def test_catalog_before_answers_then_independent_replay(self):
        index, _ = synthetic_index()
        content = {
            "one.zip": release(1), "two.zip": release(2), "keys.zip": zipped([
                ("phase1_emovdb_answers.json", b'{"private-1":"A"}'),
                ("phase2_emovdb_answers.json", b'{"private-2":"B"}'),
            ]),
        }
        files = [file_info(name, raw) for name, raw in content.items()]

        def declare(rows, root, binding, guard):
            return [index.annotate(r) for r in rows]

        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "FILES", files), patch.object(
            origin, "annotate", side_effect=declare,
        ):
            root = Path(tmp).resolve()
            for name in ("one.zip", "two.zip"):
                (root / name).write_bytes(content[name])
            catalog = run.perform(root, root, {"stage": "catalog"}, {}, idle)
            self.assertFalse(catalog["answers_opened"])
            (root / "keys.zip").write_bytes(content["keys.zip"])
            prior = {"catalog": catalog}
            prior["census"] = run.perform(root, root, {"stage": "census"}, prior, idle)
            self.assertTrue(prior["census"]["support"]["veto"])
            self.assertEqual(prior["census"]["paired"]["pooled"]["key_states"], {"valid": 2})
            replay = run.perform(root, root, {"stage": "verify"}, prior, idle)
            self.assertTrue(replay["catalog_replay"] and replay["key_replay"])
            self.assertTrue(replay["support"]["veto"])
            for fragment in (b"private input", b"private-1", b"left-goodPara", b"private common reply"):
                self.assertNotIn(fragment, encode(prior))
            prior["census"]["join_sha256"] = "changed"
            with self.assertRaises(Fault):
                run.perform(root, root, {"stage": "verify"}, prior, idle)
            (root / "keys.zip").write_bytes(b"wrong")
            with self.assertRaises(Fault):
                run.perform(root, root, {"stage": "verify"}, prior, idle)
