import gzip
import io
import struct
import tarfile
import unittest
import zipfile

from scripts.v6_aeq_pcm import Limits, identify, match

NAME = "outer/AnGer_1-350_0001.wav"
OFFICIAL = "corpus/Angry_0001-0100_0001.WAV"
LINKS = {1: {"anger": NAME}}
KEY = 1, "anger"


def wav(samples=(1, -20, 300, -4), channels=1, rate=16000, extra=b"", endian="<", tag=1):
    pcm = struct.pack(endian + "h" * len(samples), *samples)
    stride = 2 * channels
    fmt = struct.pack(endian + "IHHIIHH", 16, tag, channels, rate, rate * stride, stride, 16)
    body = b"WAVEfmt " + fmt + extra + b"data" + struct.pack(endian + "I", len(pcm)) + pcm
    return (b"RIFF" if endian == "<" else b"RIFX") + struct.pack(endian + "I", len(body)) + body


def archive(*entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as target:
        for name, content in entries:
            info = tarfile.TarInfo(name)
            if isinstance(content, bytes):
                info.size = len(content)
                target.addfile(info, io.BytesIO(content))
            else:
                info.type = content[0]
                info.linkname = NAME
                target.addfile(info)
    return io.BytesIO(gzip.compress(stream.getvalue()))


def audit(deliveries, *, files=None, links=LINKS, **kwargs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, body in files or [(NAME, wav())]:
            z.writestr(name, body)
    with zipfile.ZipFile(buf) as z:
        grouped = {s: item if isinstance(item, dict) else {"anger": item} for s, item in deliveries.items()}
        return match(z, links, grouped, **kwargs)


class PCMIdentity(unittest.TestCase):
    def test_separate_delivery_archives_and_speaker_coverage(self):
        roles = ("amused", "anger", "disgust", "neutral")
        names = {r: f"{r}_11-22_0001.wav" for r in roles}
        files = [(names[r], wav((i, 1))) for i, r in enumerate(roles)]
        for mixed in (False, True):
            group = {r: archive(entry) for r, entry in zip(roles, files, strict=True)}
            deliveries = {"a": group}
            if mixed:
                deliveries["b"] = {"anger": group.pop("anger")}
            counts, _ = audit(deliveries, files=files, links={1: names})
            self.assertEqual(counts["deliveries"], 4)
            self.assertEqual(counts["single_speaker_groups"], int(not mixed))
            self.assertEqual(counts["mixed_speaker_groups"], int(mixed))
            self.assertEqual(counts["same_speaker_pairs"], 3 if mixed else 6)
        row = audit({"a": {"neutral": archive((OFFICIAL, wav()))}})[1][KEY]
        self.assertIn("delivery_mismatch", row.issues)
        self.assertEqual((row.archive_role, row.member_role), ("neutral", "anger"))
        self.assertIsNone(row.speaker)

    def test_header_metadata_case_range_and_endian_do_not_change_samples(self):
        junk = b"JUNK\x03\0\0\0abc\0"
        for endian in ("<", ">"):
            supplied = archive(("notes", b"ignore"), ("./" + OFFICIAL, wav(endian=endian)))
            counts, records = audit({"actor": supplied}, files=[(NAME, wav(extra=junk))])
            row = records[KEY]
            self.assertEqual((row.speaker, row.issues, row.matches), ("actor", (), 1))
            self.assertEqual((row.rate, row.frames, row.bits, row.channels), (16000, 4, 16, 1))
            self.assertEqual(counts["resolved"], 1)
            self.assertNotIn("actor", str(counts))
            self.assertEqual(supplied.read(1), b"")
        self.assertEqual(identify("actor", "Disgusted_2-4_0003.Wav"), (3, "disgust"))

    def test_ambiguous_duplicate_or_disagreeing_delivery_cannot_resolve(self):
        copy = "second/" + OFFICIAL
        for issue, deliveries in [
            ("ambiguous_speaker", {"a": archive((OFFICIAL, wav())), "b": archive((copy, wav()))}),
            ("duplicate_official", {"a": archive((OFFICIAL, wav()), (copy, wav()))}),
            ("id_mismatch", {"a": archive(("Anger_1-9_0002.wav", wav()))}),
            ("role_mismatch", {"a": archive(("Amused_1-9_0001.wav", wav()))}),
            ("unknown_label", {"a": archive(("different.wav", wav()))}),
            ("rate_mismatch", {"a": archive((OFFICIAL, wav(rate=8000)))}),
            ("channels_mismatch", {"a": archive((OFFICIAL, wav(channels=2)))}),
            ("absent", {"a": archive((OFFICIAL, wav((1, -20, 300, -5))))}),
        ]:
            row = audit(deliveries)[1][KEY]
            self.assertIsNone(row.speaker)
            self.assertIn(issue, row.issues)

    def test_path_scope_is_independent_of_condition_parsing(self):
        stream = archive(("a/x.wav", wav()), ("b/y.wav", wav()))
        counts, rows = audit(
            {"voice": stream},
            scope=lambda speaker, name: name.startswith("b/"),
            identify=lambda speaker, name: (1, "Angry") if name == "b/y.wav" else None,
        )
        self.assertEqual(rows[KEY].speaker, "voice")
        self.assertEqual(counts["skipped"], 1)

    def test_duplicate_sources_and_channel_reuse_are_distinct_from_whole_file_matches(self):
        other = "outer/Disgust_1-350_0001.wav"
        _, rows = audit(
            {"a": archive((OFFICIAL, wav()))},
            files=[(NAME, wav()), (other, wav())], links={1: {"anger": NAME, "disgust": other}},
        )
        for row in rows.values():
            self.assertIn("duplicate_source", row.issues)
            self.assertIsNone(row.speaker)
        stereo = wav((1, 1, -20, -20, 300, 300, -4, -4), channels=2)
        counts, rows = audit({"a": archive((OFFICIAL, stereo))})
        self.assertEqual(rows[KEY].matches, 0)
        self.assertIn("shared_channel", rows[KEY].issues)
        self.assertEqual(counts["repeated_channels"], 1)

    def test_invalid_wave_headers_stay_in_the_denominator(self):
        for broken in (wav()[:-2], wav() + b"x", wav(tag=3), wav(channels=2, samples=(1,)),
                       wav(extra=b"data\0\0\0\0"), wav()[:28] + bytes(4) + wav()[32:]):
            _, rows = audit({"a": archive((OFFICIAL, wav()))}, files=[(NAME, broken)])
            self.assertIn("invalid_source", rows[KEY].issues)
            counts, rows = audit({"a": archive((OFFICIAL, broken))})
            self.assertEqual(counts["invalid_official"], 1)
            self.assertIn("absent", rows[KEY].issues)

    def test_invalid_archives_limits_and_callback_failures_are_redacted(self):
        raw = archive((OFFICIAL, wav())).getvalue()
        link = zipfile.ZipInfo(NAME)
        link.external_attr = 0o120777 << 16
        with self.assertRaisesRegex(ValueError, "^PCM audit rejected$"):
            audit({"voice": io.BytesIO(raw)}, files=[(link, wav())])
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
            tar = gz.read(10240)
        bad_crc = raw[:-8] + bytes([raw[-8] ^ 1]) + raw[-7:]
        for data in (bad_crc, raw[:-3], gzip.compress(tar + b"!"), gzip.compress(tar[:1536])):
            with self.assertRaisesRegex(ValueError, "^PCM audit rejected$"):
                audit({"voice": io.BytesIO(data)})
        for entry in (("../private.wav", wav()), ("leak", [tarfile.SYMTYPE]),
                      ("leak", [tarfile.LNKTYPE]), (OFFICIAL, wav())):
            with self.assertRaisesRegex(ValueError, "^PCM audit rejected$"):
                audit({"voice": archive((OFFICIAL, wav()), entry)})
        for key in ("wave_bytes", "gzip_bytes", "tar_bytes", "members"):
            with self.assertRaisesRegex(ValueError, "^PCM audit rejected$"):
                audit({"voice": archive((OFFICIAL, wav()), ("x", b""))}, limits=Limits(**{key: 1}))
        with self.assertRaisesRegex(ValueError, "^PCM audit rejected$"):
            audit({"voice": io.BytesIO(raw)}, identify=lambda s, n: {}[n])
