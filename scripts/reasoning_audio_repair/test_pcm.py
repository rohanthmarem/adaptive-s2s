import io
import struct
import unittest
import wave
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import archive, footer, recognition, riff, stages
from .common import Rejected, encoded, rank, sha
from .pcm import RATES, inventory, resample16, wav_info
from .test_archive import Projection, parquet


def field(blob, offset, value, form="<I"):
    result = bytearray(blob)
    struct.pack_into(form, result, offset, value)
    return bytes(result)


def fixture(rate=48000, short=0, samples=bytes(96)):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples)
    raw = stream.getvalue()
    return field(raw, 4, len(raw) - 8 - short)


def mixed(turn):
    return fixture(RATES[(turn - 1) % len(RATES)], 4 if turn % 2 else 0,
                   struct.pack("<h", turn) * 40 + struct.pack("<hh", 32767, -32768))


class PcmTest(unittest.TestCase):
    def test_verified_payload_across_five_rates_and_both_riff_lengths(self):
        for rate in (24000, 44100, 48000, 96000, 192000):
            samples = struct.pack("<hhhh", -32768, 32767, 137, -418)
            for short in (0, 4):
                data = fixture(rate, short, samples)
                self.assertEqual(wav_info(data), {"rate": rate, "sha256": sha(data), "frames": 4,
                                                   "pcm_sha256": sha(samples), "riff_short_bytes": short})
                self.assertEqual(data[44:], samples)

    def test_unregistered_rates_formats_and_strides(self):
        data = fixture()
        for offset, value, form in [(20, 3, "<H"), (22, 2, "<H"), (32, 4, "<H"), (34, 24, "<H"),
                                    (28, 44100, "<I"), (16, 18, "<I")]:
            with self.assertRaises(Rejected):
                wav_info(field(data, offset, value, form))
        for rate in (8000, 16000, 32000, 88200, 384000):
            with self.assertRaises(Rejected):
                wav_info(fixture(rate))

    def test_incomplete_or_extra_data_and_bad_outer_size(self):
        data = fixture()
        for bad in (data[:-1], data[:-2], data + bytes(2), data + b"LIST" + bytes(4), fixture(samples=b""),
                    fixture(short=2), fixture(short=6), fixture(short=-4),
                    fixture(samples=bytes(5)), field(data, 40, 0), field(data, 40, 0xFFFFFFFF),
                    field(data, 4, 0), field(data, 4, 0xFFFFFFFF), field(data, 40, 92)):
            with self.assertRaises(Rejected):
                wav_info(bad)

    def test_noncanonical_header_rejected_even_if_well_formed(self):
        data = fixture()
        extra = data[:36] + b"JUNK" + struct.pack("<I", 2) + b"xx" + data[36:]
        with self.assertRaisesRegex(Rejected, "noncanonical_header"):
            wav_info(field(extra, 4, len(extra) - 8))

    def test_resampling_uses_true_rate_and_full_final_frames(self):
        import numpy as np
        import soxr

        for rate in (24000, 44100, 48000, 96000, 192000):
            samples = np.zeros(rate // 10, dtype="<i2")
            samples[len(samples) // 2] = -32768
            samples[-2:] = [4096, 8192]
            oracle = soxr.resample(samples.astype(np.float32) / np.float32(32768), rate, 16000, quality="HQ")
            for short in (0, 4):
                data = fixture(rate, short, samples.tobytes())
                output = resample16(data, wav_info(data))
                self.assertEqual(len(output), 1600)
                self.assertLessEqual(abs(int(np.argmin(output)) - 800), 1)
                np.testing.assert_array_equal(output, oracle)

    def test_changes_to_content_metadata_or_file_are_rejected(self):
        data = mixed(2)
        original = wav_info(data)
        with self.assertRaisesRegex(Rejected, "changed_wav"):
            resample16(data[:-2] + b"\x11\x22", original)
        for name, value in (("frames", 40), ("rate", 48000), ("riff_short_bytes", 4),
                            ("pcm_sha256", "a" * 64), ("sha256", "b" * 64)):
            with self.assertRaisesRegex(Rejected, "changed_wav"):
                resample16(data, {**original, name: value})

    def test_mixed_rate_accounting_and_reuse(self):
        a, b = [wav_info(fixture(rate, short, bytes(rate // 5))) for rate, short in ((24000, 0), (96000, 4))]
        actual = inventory({"one": {"audio": [a, b]}, "two": {"audio": [b]}})
        self.assertEqual((actual["duration_ms"], actual["unique_duration_ms"]), (300, 200))
        self.assertEqual((actual["frames"], actual["turns"], actual["unique"]), (21600, 3, 2))
        self.assertEqual(actual["rates"]["96000"]["riff_short"], 2)
        with self.assertRaisesRegex(Rejected, "inconsistent_waveform"):
            inventory({"one": {"audio": [a, {**a, "rate": 44100}]}})


@contextmanager
def synthetic(fault=None):
    data = parquet(audio=mixed, fault=fault, with_criteria=False)
    size = struct.unpack("<I", data[-8:-4])[0]
    summary = footer.inspect(data[-size - 8:])
    with TemporaryDirectory() as directory, patch.dict(archive.SOURCE, bytes=len(data), sha256=sha(data)):
        folder = Path(directory)
        path = folder / "fixture.parquet"
        path.write_bytes(data)
        with archive.verified_archive(path, summary) as reader, patch.object(archive, "WORK", folder), \
                patch.object(archive, "RESERVE", 0):
            projection = Projection(reader)
            index = archive.census(projection, summary)
            expected = riff.inspect(projection, summary, index)
            yield projection, summary, index, expected


class SlotsTest(unittest.TestCase):
    def test_mixed_rate_parquet_round_trip_and_bytes_unchanged(self):
        with synthetic() as inputs:
            projection, _, index, expected = inputs
            self.assertEqual((len(index), expected["slots"]), (117, 936))
            records, stored = archive.prepare(*inputs)
            self.assertEqual(stored, sum(len(mixed(n)) for n in range(1, 9)))
            self.assertEqual(inventory(records)["turns"], expected["counts"]["read"])
            row = records[rank("task", "x15")]
            self.assertEqual(len(row["audio"]), 8)
            self.assertEqual(len(row["prior"]), 7)
            for number, info in enumerate(row["audio"], 1):
                self.assertEqual(archive.audio_path(info["sha256"]).read_bytes(), mixed(number))
            self.assertEqual(len(recognition.speech16(row["audio"][0])), 28)
            self.assertTrue(all("rubric" not in c and "path" not in c
                                for fields in projection.projections for c in fields))

    def test_parquet_counts_must_match_the_registered_inventory(self):
        with synthetic() as inputs:
            records, stored = archive.prepare(*inputs)
            stats = {"tasks": len(records), "slots": inputs[-1]["slots"], **inventory(records)}
            expected = {k: v for k, v in stats.items() if k not in ("unique", "unique_duration_ms")}
            spec = {"stage": "prepare-pcm", "expected": expected, "access": {"wave_storage_mib": 1}}
            payload = {"pin": sha(b"synthetic"), "stored": stored, **deepcopy(stats)}
            output = archive.WORK / "counts.json"
            output.write_bytes(encoded(payload))
            self.assertEqual(stages.aggregate(spec, output), payload)
            payload["rates"]["24000"]["frames"] -= 1
            output.write_bytes(encoded(payload))
            with self.assertRaisesRegex(Rejected, "bad_preparation"):
                stages.aggregate(spec, output)

    def test_mismatched_slot_is_fatal(self):
        for fault in ("missing", "extra"):
            with synthetic(fault) as inputs, self.assertRaisesRegex(Rejected, "audio_turn_mismatch"):
                archive.prepare(*inputs)

    def test_stale_header_summary_is_fatal(self):
        with synthetic() as inputs, self.assertRaisesRegex(Rejected, "layout_drift"):
            inputs[-1]["counts"]["null"] += 1
            archive.prepare(*inputs)

    def test_disk_cap_is_enforced_before_the_first_write(self):
        with synthetic() as inputs, patch.object(archive, "WAVE_BUDGET", 1):
            with self.assertRaisesRegex(Rejected, "wave_budget"):
                archive.prepare(*inputs)
            self.assertFalse((archive.WORK / "waves").exists())

    def test_changed_cache_never_overwritten(self):
        with synthetic() as inputs:
            path = archive.audio_path(sha(mixed(1)))
            path.parent.mkdir()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(Rejected, "immutable_output"):
                archive.prepare(*inputs)
            self.assertEqual(path.read_bytes(), b"changed")


if __name__ == "__main__":
    unittest.main()
