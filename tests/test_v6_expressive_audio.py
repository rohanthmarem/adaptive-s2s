import hashlib
import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts import v6_expressive_audio as audio
from scripts import v6_expressive_pairs as pairs


def recording(seed, rate=48000, channels=1):
    data = io.BytesIO()
    with wave.open(data, "wb") as writer:
        writer.setparams((channels, 2, rate, 0, "NONE", ""))
        samples = np.arange(4800 + seed, dtype=np.float64)
        x = (np.sin(samples * (0.015 + seed / 1000)) * 12000).astype("<i2")
        writer.writeframes(x.repeat(channels).tobytes())
    return data.getvalue()


class AudioSeal(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "audio").mkdir()
        self.path = self.root / audio.SEAL
        self.rows = []
        for actor, prompt, panel in [("ex01", "Private script.", "extended"), ("ex02", "Unrelated.", "primary")]:
            for index, style in enumerate(pairs.PANELS[panel]):
                self.rows.append({
                    "id": f"{actor}_{style}_{index:05d}",
                    "speaker_id": actor,
                    "style": style,
                    "text": prompt,
                    "audio": {"bytes": recording(len(self.rows) + 1)},
                })
        self.rows.insert(1, {
            "id": "ex02_enunciated_00800", "speaker_id": "ex02",
            "style": "enunciated", "text": "Excluded", "audio": {"bytes": b"never decoded"},
        })
        raw = "".join(f"{row['id']}\t{row['text']}\n" for row in self.rows).encode()
        path = self.root / "read_transcriptions.txt"
        path.write_bytes(raw)
        transcript = {"bytes": len(raw), "git_blob": hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()}
        self.enterContext(patch.dict(pairs.SPEC, {"transcripts": transcript, "parquet": {}}))
        self.enterContext(patch.object(audio, "HELD", {"primary": (1, 1, 0, 0), "extended": (1, 0, 0, 0)}))
        self.write_shards()

    def write_shards(self):
        paths = []
        for index, rows in enumerate([self.rows[:4], self.rows[4:]]):
            path = audio.shard_path(self.root, index)
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3, compression="NONE")
            paths.append(path)
        pairs.SPEC["parquet"].update({
            "sha256": [audio.digest(path) for path in paths],
            "total_bytes": sum(path.stat().st_size for path in paths),
            "rows": len(self.rows),
        })

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            audio.main(["--root", str(self.root), *args])
        for private in ("Private script", "Unrelated", "ex01_", "ex02_"):
            self.assertNotIn(private, stdout.getvalue() + stderr.getvalue() + self.path.read_text())
        return json.loads(stdout.getvalue())

    def test_round_trip_and_shard_replay_preserve_all_samples(self):
        report = self.cli("seal")
        self.assertEqual(report["clips"], 7)
        self.assertEqual(report["panels"]["primary"]["groups"], 2)
        self.assertEqual(report["panels"]["extended"]["groups"], 1)
        self.assertEqual(report["encoding"], {"WAV/PCM_16": 7})
        seal = report["seal_sha256"]
        self.assertEqual(self.cli("verify", seal), report)
        self.assertEqual(audio.digest(self.path), seal)
        streams = list(audio.iter_pcm(seal, self.root))
        self.assertEqual(len(streams), 7)
        self.assertEqual(len({key for key, _ in streams}), 7)
        for seed, (key, samples) in enumerate(streams, 1):
            self.assertEqual(samples.dtype, np.float32)
            self.assertEqual(samples.size, (4800 + seed + 1) // 3)
            self.assertEqual(audio.sha(samples), key)
        by_shard = [key for i in range(2) for key, _ in audio.iter_pcm(seal, self.root, shard=i)]
        self.assertEqual(by_shard, [key for key, _ in streams])
        with self.assertRaises(FileExistsError):
            audio.build(self.root)
        self.assertEqual(audio.digest(self.path), seal)
        with self.assertRaisesRegex(ValueError, "Unknown shard"):
            list(audio.iter_pcm(seal, self.root, shard=-1))

    def test_metadata_join_rejects_misassignment_and_missing_selected_reads(self):
        for field, value in (("style", "sad"), ("speaker_id", "ex02"), ("text", "private script."),
                             ("id", "ex01_default_99999"), ("id", self.rows[1]["id"])):
            with self.subTest(field=field, value=value), patch.dict(self.rows[0], {field: value}):
                self.write_shards()
                with self.assertRaises(ValueError):
                    audio.build(self.root)
                self.assertFalse(self.path.exists())

    def test_longform_aliases_are_excluded_in_either_order(self):
        name = "ex01_default_00001"
        chosen = dict(id=name, speaker_id="ex01", style="default", text="Short script.")
        targets = {name: ("ex01", "default", audio.sha(b"Short script."))}
        alias = dict(chosen, style="longform", text="A separate reading.")
        other = dict(alias, text="A third reading.")
        for i in range(3):
            rows = [alias, other]
            rows.insert(i, chosen)
            path = self.root / "aliased.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)
            seen = set()
            with self.subTest(index=i), pq.ParquetFile(path) as table:
                selected = [audio.positions(table, j, targets, seen) for j in range(3)]
                self.assertEqual(selected[i], {0: audio.sha(name.encode())})
                self.assertEqual(sum(map(len, selected)), 1)
                self.assertEqual(len(seen), 3)
        for bad in (chosen, alias, dict(alias, text=chosen["text"]), dict(alias, speaker_id="ex02"),
                    dict(alias, style="happy"), dict(alias, text=None)):
            pq.write_table(pa.Table.from_pylist([chosen, alias, bad]), path)
            with self.subTest(bad=bad), pq.ParquetFile(path) as table, self.assertRaises(ValueError):
                audio.positions(table, 0, targets, set())

    def test_duplicate_audio_and_conflicting_pcm_digests(self):
        with patch.dict(self.rows[0], {"audio": self.rows[2]["audio"]}):
            self.write_shards()
            with self.assertRaisesRegex(ValueError, "Duplicate recordings"):
                audio.build(self.root)
            self.assertFalse(self.path.exists())
        self.write_shards()
        targets, _ = audio.population(self.root)
        records = [row for row, _ in audio.scan(self.root, targets)]
        for field in ("native_sha256", "pcm_sha256", "position"):
            with patch.dict(records[1], {field: records[0][field]}), self.assertRaises(ValueError):
                audio.validate_records(records, targets)

    def test_corrupted_sources_fail_before_publication(self):
        with patch.dict(pairs.SPEC["parquet"], {"rows": 9}), self.assertRaisesRegex(ValueError, "population"):
            audio.build(self.root)
        with patch.object(audio, "READER_BLOB", "0" * 40), self.assertRaisesRegex(ValueError, "Stage A"):
            audio.build(self.root)
        with patch.dict(audio.HELD, primary=(2, 0, 0, 0)), self.assertRaisesRegex(ValueError, "speaker coverage"):
            audio.build(self.root)
        with audio.shard_path(self.root, 1).open("ab") as target:
            target.write(b"bad")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audio.build(self.root)
        self.assertFalse(self.path.exists())

    def test_wrong_digest_and_rebound_manifest_do_not_authorize_playback(self):
        seal, data = audio.build(self.root)
        with self.assertRaisesRegex(ValueError, "seal hash"):
            next(audio.iter_pcm("0" * 64, self.root))
        data["records"][0]["samples"] += 1
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "seal hash"):
            next(audio.iter_pcm(seal, self.root))
        with self.assertRaisesRegex(ValueError, "Changed source position or PCM"):
            next(audio.iter_pcm(audio.digest(self.path), self.root))
        data["source"]["target_rate"] = 8000
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "protocol"):
            next(audio.iter_pcm(audio.digest(self.path), self.root))

    def test_recheck_selected_shard_and_sidecar_before_pcm(self):
        seal, _ = audio.build(self.root)
        path = audio.shard_path(self.root, 1)
        with path.open("r+b") as handle:
            handle.write(b"XXXX")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            next(audio.iter_pcm(seal, self.root, shard=1))
        path = self.root / "read_transcriptions.txt"
        path.write_bytes(path.read_bytes().replace(b"Private", b"Altered"))
        with self.assertRaisesRegex(ValueError, "blob mismatch"):
            next(audio.iter_pcm(seal, self.root, shard=0))

    def test_invalid_rate_channels_constant_and_nonfinite(self):
        for blob in (recording(1, rate=44100), recording(2, channels=2), None, b""):
            with self.subTest(size=len(blob or b"")), self.assertRaises(ValueError):
                audio.decode(blob)
        for x in (np.zeros(2, np.float32), np.array([1, np.nan], np.float32), np.array([1, 2], np.int16)):
            with self.assertRaises(ValueError):
                audio.pcm_digest(x)
