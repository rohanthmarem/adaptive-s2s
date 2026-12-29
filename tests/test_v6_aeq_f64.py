import gzip
import hashlib
import io
import struct
import tarfile
import unittest
import zipfile

from scripts import v6_aeq_f64 as f64


def wave(samples=(0.25, -0.5), rate=16000):
    data = struct.pack(f"<{len(samples)}d", *samples)
    fmt = struct.pack("<4sIHHIIHHH", b"fmt ", 18, 3, 1, rate, 8 * rate, 8, 64, 0)
    meta = struct.pack("<4sII4sI", b"fact", 4, len(samples), b"data", len(data))
    body = b"WAVE" + fmt + meta + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def bundle(entries):
    a = io.BytesIO()
    with tarfile.open(fileobj=a, mode="w") as tar:
        for name, b in entries:
            item = tarfile.TarInfo(name)
            item.size = len(b)
            tar.addfile(item, io.BytesIO(b))
    return io.BytesIO(gzip.compress(a.getvalue()))


SAMPLE = "anger_1-28_0001.wav"


class Binary64(unittest.TestCase):
    def test_raw_payload_identity(self):
        for hz in (16000, 44100):
            data = wave(rate=hz)
            metadata = f64.parse(data)
            self.assertEqual(metadata.rate, hz)
            self.assertEqual(metadata.frames, 2)
            self.assertEqual(metadata.sha, hashlib.sha256(data[-16:]).digest())
        self.assertNotEqual(f64.parse(wave((0.0,))), f64.parse(wave((-0.0,))))
        self.assertNotEqual(f64.parse(wave((0.3,))), f64.parse(wave((0.30000000000000004,))))

    def test_no_codec_guessing(self):
        data = wave()
        for pos in (0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 38, 42, 46, 50, 54):
            changed = bytearray(data)
            changed[pos] ^= 1
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                f64.parse(bytes(changed))

    def test_refuse_non_finite_and_truncation(self):
        for data in (
            wave()[:-1],
            wave() + b"E",
            wave(()),
            wave(rate=48000),
            wave((float("nan"),)),
            wave((float("inf"),)),
            wave((-float("inf"),)),
        ):
            with self.assertRaises(ValueError):
                f64.parse(data)

    def test_unsafe_tar(self):
        for files in ([("../a.wav", wave())], [(SAMPLE, wave()), (SAMPLE, wave())]):
            with self.assertRaises(ValueError):
                list(f64.official(bundle(files)))

    def test_all_boundaries(self):
        rows = [(SAMPLE, wave())]
        for length in (511, 512, 513):
            self.assertEqual(list(f64.official(bundle([("extra", b"x" * length), *rows]))), rows)

    def match(self, first, more=(), other=(), key=(1, "anger"), source=None):
        data = io.BytesIO()
        if source is None:
            source = {key: (SAMPLE, wave())}
        with zipfile.ZipFile(data, "w") as z:
            for name, b in source.values():
                z.writestr(name, b)
        streams = {"one": {"anger": bundle([*first, *more])}}
        if other:
            streams["two"] = {"anger": bundle(other)}
        links = {n: {r: name} for (n, r), (name, _) in source.items()}
        with zipfile.ZipFile(data) as z:
            audit, answers = f64.match(z, links, streams)
        return audit, answers[key]

    def test_metadata_bound(self):
        audit, record = self.match([(SAMPLE, wave())])
        self.assertEqual(record.speaker, "one")
        self.assertEqual(record.matches, 1)
        self.assertEqual((record.rate, record.bits, record.frames), (16000, 64, 2))
        self.assertEqual(audit["official"], 1)

    def test_nonidentical_rate(self):
        _, record = self.match([(SAMPLE, wave(rate=44100))])
        self.assertIn("rate_mismatch", record.issues)
        self.assertIsNone(record.speaker)

    def test_different_samples(self):
        _, record = self.match([(SAMPLE, wave((0.25, -0.5000000000000001)))])
        self.assertIn("absent", record.issues)
        self.assertIsNone(record.speaker)

    def test_labels_are_never_free(self):
        for name, issue in (
            ("arbitrary.wav", "unknown_label"),
            ("amused_1-28_0001.wav", "role_mismatch"),
            ("anger_1-28_0002.wav", "id_mismatch"),
        ):
            _, record = self.match([(name, wave())])
            self.assertIsNone(record.speaker)
            self.assertIn(issue, record.issues)

    def test_repeat_across_speakers_or_members(self):
        _, record = self.match([(SAMPLE, wave())], other=[(SAMPLE, wave())])
        self.assertIn("ambiguous_speaker", record.issues)
        _, record = self.match([(SAMPLE, wave())], more=[("other/" + SAMPLE, wave())])
        self.assertIn("duplicate_official", record.issues)

    def test_duplicate_source(self):
        original = {(1, "anger"): (SAMPLE, wave()), (2, "anger"): ("anger_1-28_0002.wav", wave())}
        _, record = self.match([(SAMPLE, wave())], source=original)
        self.assertIn("duplicate_source", record.issues)

    def test_invalid_official(self):
        audit, record = self.match([(SAMPLE, b"")])
        self.assertEqual(audit["invalid_official"], 1)
        self.assertIn("invalid_candidate", record.issues)
        self.assertIn("absent", record.issues)

    def test_invalid_source(self):
        audit, record = self.match([(SAMPLE, wave())], source={(1, "anger"): (SAMPLE, b"")})
        self.assertEqual(audit["invalid_source"], 1)
        self.assertIn("invalid_source", record.issues)
