import importlib.util
import tempfile
import unittest
from pathlib import Path

from scripts import policy_p104b as amendment
from scripts.policy_p104 import FETCH, FILES, PROTOCOL, Fault, digest, encode, load, run, transfer


spec = importlib.util.spec_from_file_location("p104_fixtures", "tests/test_policy_p104.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
Response = fixtures.Response
LOCATION = "https://us.aws.cdn.hf.co/xet-bridge-us/abc/def?Expires=1&Policy=a%2Fb%3D&Signature=d_e-f"


def partial(total=129637241):
    return Response(206, b"def", **{"Content-Range": f"bytes 3-5/{total}", "Content-Length": "3"})


class RedirectTests(unittest.TestCase):
    def request(self, *replies, file=FILES[0]):
        self.calls = []
        pending = list(replies)
        return amendment.block(file, 3, 3, fixtures.idle, lambda host: fixtures.Client(host, pending, self.calls))

    def test_direct_signed_get_on_all_pinned_sources(self):
        with self.assertRaises(Fault):
            transfer.endpoint(LOCATION)
        for file in FILES:
            response = Response(302, b"", Location=LOCATION)
            self.assertEqual(self.request(response, partial(file["bytes"]), file=file), b"def")
            self.assertTrue(response.closed)
            origin = f"/datasets/gracehuggingface/EmpathyEval/resolve/{FETCH['revision']}/{file['name']}"
            headers = {"Accept-Encoding": "identity", "Range": "bytes=3-5", "Connection": "close"}
            self.assertEqual(self.calls, [
                ("huggingface.co", "GET", origin, headers),
                ("us.aws.cdn.hf.co", "GET", LOCATION.removeprefix("https://us.aws.cdn.hf.co"), headers),
            ])

    def test_reject_host_scheme_path_and_fragment_changes_before_second_request(self):
        for location in (
            LOCATION.replace("https:", "http:"), LOCATION.removeprefix("https:"),
            LOCATION.replace("us.aws", "else.aws"), LOCATION.replace("us.aws", "user@us.aws"),
            LOCATION.replace("hf.co/", "hf.co:443/"), LOCATION.replace("hf.co/", "hf.co.invalid/"),
            LOCATION.replace("us.aws", "US.aws"), LOCATION + "#", LOCATION + "#extra",
            LOCATION.replace("abc", "abc\\def"), LOCATION.replace("abc", "abc\nxyz"),
            LOCATION.replace("abc", "ab c"), LOCATION.replace("abc", "abcé"), LOCATION + "a" * 32768,
            LOCATION.replace("bridge-us/", "bridge-usx/"), LOCATION.replace("abc/def", ""),
            *(LOCATION.replace("abc", s) for s in ("", ".", "..", "%2e%2e", "a%2fb", "a//b")),
        ):
            with self.subTest(location=location), self.assertRaises(Fault):
                self.request(Response(302, b"", Location=location), partial())
            self.assertEqual(len(self.calls), 1)

    def test_first_pinned_302_only_and_no_onward_redirect(self):
        other = "https://cas-bridge.xethub.hf.co/test"

        def redirect(url):
            return Response(302, b"", Location=url)

        with self.assertRaises(Fault):
            self.request(file=FILES[0] | {"name": "other.zip"})
        self.assertFalse(self.calls)
        for status in (301, 303, 307, 308):
            with self.assertRaises(Fault):
                self.request(Response(status, b"", Location=LOCATION))
            self.assertEqual(len(self.calls), 1)
        for first, second in ((other, LOCATION), (LOCATION, other), (LOCATION, LOCATION)):
            with self.assertRaises(Fault):
                self.request(redirect(first), redirect(second), partial())
            self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.request(redirect(other), partial()), b"def")
        self.assertEqual(self.request(partial()), b"def")

    def test_range_length_coding_and_transient_checks_still_apply(self):
        for terminal, error in (
            (partial(123), Fault), (Response(200, b"def"), Fault), (Response(503, b""), ConnectionError),
            (Response(206, b"def", **{"Content-Range": "bytes 3-5/129637241", "Content-Length": "4"}), Fault),
            (Response(206, b"def", **{"Content-Range": "bytes 3-5/129637241", "Content-Encoding": "gzip"}), Fault),
            (Response(206, b"de", **{"Content-Range": "bytes 3-5/129637241"}), ConnectionError),
        ):
            with self.assertRaises(error):
                self.request(Response(302, b"", Location=LOCATION), terminal)
            self.assertTrue(terminal.closed)
            self.assertEqual(len(self.calls), 2)


class AccountingTests(unittest.TestCase):
    def test_interrupted_parent_is_immutable_and_charged_once_across_resumes(self):
        body = b"fixture"
        file = fixtures.file_info("test.zip", body)
        record = transfer.reservation(0, file, 0, PROTOCOL)
        calls = []

        def fetch(source, offset, size, guard):
            calls.append((source, offset, size))
            return body

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            amendment.carry(folder, record)
            ceiling = 2 * record["charged"]
            with self.assertRaises(Fault):
                transfer.collect(folder, fixtures.idle, fetch, [file], ceiling - 1)
            self.assertFalse(calls)
            for _ in range(2):
                amendment.carry(folder, record)
                result = transfer.collect(folder, fixtures.idle, fetch, [file], ceiling)
                self.assertEqual((result["interrupted"], result["attempts"], result["charged_bytes"]), (1, 2, ceiling))
                self.assertEqual(calls, [(file, 0, len(body))])
            ledger = folder / "range"
            self.assertEqual(load(ledger / "0000.begin"), record)
            self.assertEqual(load(ledger / "0001.begin")["parent"], digest([record, None]))
            self.assertFalse((ledger / "0000.ok").exists())
            with self.assertRaises(ValueError):
                amendment.carry(folder, record | {"size": 1})
            (ledger / "0000.ok").write_bytes(encode({}))
            with self.assertRaises(Fault):
                amendment.carry(folder, record)

    def test_exact_debits_and_ceiling(self):
        prior = transfer.reservation(0, FILES[0], 0, PROTOCOL)
        self.assertEqual(prior["charged"], 8716289)
        charges = [
            transfer.reservation(0, file, offset, PROTOCOL)["charged"] for file in FILES
            for offset in range(0, file["bytes"], FETCH["request_bytes"])
        ]
        self.assertEqual((len(charges), sum(charges) + prior["charged"]), (36, 303901441))
        self.assertEqual(FETCH["ceiling_bytes"] - prior["charged"], 351283711)
        self.assertEqual(amendment.AVAILABLE, {"synthetic": 89, "fetch": 240, "catalog": 240, "census": 90, "verify": 240})

    def test_journal_seal_includes_prior_time_even_after_an_unclosed_window(self):
        header = {"stage": "fetch"}
        for seconds in (240, 241):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                run.run_journal(root, header).begin(40)
                journal = run.run_journal(root, header)
                journal.begin(seconds - 40)
                journal.put({
                    "sources": 3, "source_bytes": 283388636, "interrupted": 1, "attempts": 37,
                    "inherited_bytes": 8716289, "new_bytes": 295185152, "charged_bytes": 303901441,
                })
                journal.close("complete", seconds - 40, 123)
                if seconds == 241:
                    with self.assertRaises(Fault):
                        amendment.publication(header, journal)
                else:
                    resources = amendment.publication(header, journal)["resources"]
                    self.assertEqual(resources["interrupted_reservations"], 1)
                    self.assertEqual(
                        (resources["seconds"], resources["inherited_seconds"], resources["total_seconds"]),
                        (240, 180, 420),
                    )
