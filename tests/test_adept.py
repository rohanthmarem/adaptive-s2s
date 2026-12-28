import hashlib
import io
import json
import struct
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from scripts.adept_contrast import agreement, choices, evidence, localization, manual, option_order, profiles, ranks
from scripts.adept_inventory import (
    DESIGN, WORK, InputsOnly, audio, blind_files, cohort, download, export, fingerprint, index, inventory, normalize,
    readings, validate_url, verify_stream,
)
from scripts.adept_overlap import Bank, public_speech
from scripts.adept_stage import START, STOP, enforce, locked, safe_error
from scripts.reasoning_direct_store import file_hash, sha


def chunk(name, data):
    return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)


def wave(key, extra=b"metadata", *, floating=False):
    code, width, data = (3, 4, struct.pack("<f", key)) if floating else (1, 2, struct.pack("<h", key))
    fmt = struct.pack("<HHIIHH", code, 1, 44100, 44100 * width, width, 8 * width)
    return chunk(b"RIFF", b"WAVE" + chunk(b"fmt ", fmt) + chunk(b"LIST", extra) + chunk(b"data", data * 4410))


def fixtures():
    files = {"base/adept_prompts.json": b"never read these answers", "base/wav_44khz/unrelated/a/b.wav": b""}
    for i, topic in enumerate(("syntactic_phrasing", "marked_tonicity")):
        text = ("Copper disks turn", "Violet lamps shine")[i]
        for j, actor in enumerate(("ad00", "ad01")):
            for k, label in enumerate(("key_hidden_a", "key_hidden_b")):
                part = f"{topic}/{label}/{actor}_000{i}"
                files[f"base/wav_44khz/{part}.wav"] = wave(1 + 4 * i + 2 * j + k)
                files[f"base/txt/{part}.txt"] = (text if k else text.upper() + "!\n").encode()
    return files


def archive(files=None):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as target:
        for name, data in (fixtures() if files is None else files).items():
            target.writestr(name, data)
    return InputsOnly(raw)


def synthetic():
    with archive() as handle:
        return readings(handle, 1)


class Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(mode=0o700, parents=True, exist_ok=True)

    def test_pins_checked_and_changes_rejected(self):
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp)
            plan = folder / "plan.json"
            source = folder / "source.py"
            source.write_bytes(b"example")
            config = {"file_sha256": {source.name: file_hash(source)}}
            plan.write_text(json.dumps(config))
            with patch("scripts.adept_stage.ROOT", folder), patch("scripts.adept_stage.DESIGN", plan):
                self.assertEqual(locked(file_hash(plan)), config)
                with self.assertRaisesRegex(ValueError, "changed_design"):
                    locked("0" * 64)
                source.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed_dependency"):
                    locked(file_hash(plan))

    def test_pinned_origin(self):
        validate_url("https://zenodo.org/records/5117102/files/ADEPT.zip?download=1")
        for url in ("http://zenodo.org/records/5117102/files/ADEPT.zip", "https://zenodo.org@unit.invalid/x",
                    "https://zenodo.org/records/5117102/files/other.zip", "file:///example"):
            with self.assertRaises(ValueError):
                validate_url(url)

    def test_checksum_and_exact_size(self):
        expected = b"1234"
        pin = {"md5": hashlib.md5(expected, usedforsecurity=False).hexdigest(), "bytes": 4}
        self.assertEqual(verify_stream(io.BytesIO(expected), pin), expected)
        for data in (b"123", b"12345", b"4321"):
            with self.assertRaises(ValueError):
                verify_stream(io.BytesIO(data), pin)

    def test_verified_download_only_falls_back_on_transport_failure(self):
        release = json.loads(DESIGN.read_bytes())["release"]
        raw = b"tiny"
        pin = release | {"bytes": len(raw), "md5": hashlib.md5(raw, usedforsecurity=False).hexdigest()}
        for status in (403, 503, 200):
            handle = io.BytesIO(raw if status != 200 else b"fake")
            handle.status, handle.headers = 200, {}
            handle.geturl = lambda: pin["url"]
            failure = HTTPError(pin["url"], status, "synthetic", {}, None)
            with patch("scripts.adept_inventory.build_opener") as build:
                request = build.return_value.open
                request.side_effect = [failure, handle] if status != 200 else [handle]
                if status == 503:
                    self.assertEqual(download(pin), raw)
                    self.assertEqual(request.call_count, 2)
                else:
                    with self.assertRaises((ValueError, HTTPError)):
                        download(pin)
                    self.assertEqual(request.call_count, 1)
            failure.close()
            handle.close()

    def test_sealed_synthetic_inventory_round_trip(self):
        with archive() as source:
            raw = source.fp.getvalue()
        config = {"release": {"bytes": len(raw), "md5": hashlib.md5(raw, usedforsecurity=False).hexdigest()},
                  "pairs_per_actor_and_topic": 1}
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp).resolve()
            target = folder / "sealed/ADEPT.zip"
            with (
                patch("scripts.adept_inventory.WORK", folder),
                patch("scripts.adept_inventory.SOURCE", target),
                patch("scripts.adept_inventory.download", return_value=raw) as fetch,
                patch("scripts.adept_overlap.review", return_value=({}, {})),
            ):
                record = inventory(config)
                self.assertEqual(record, inventory(config))
                self.assertEqual(record["members_opened"], {"wav_44khz": 8, "txt": 8})
                self.assertEqual(record["cohort"]["eligible_pairs"], 4)
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(len(list((folder / "blind").iterdir())), 9)
                self.assertNotIn("Copper", json.dumps(record))
                target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "archive_md5"):
                    inventory(config)

    def test_no_prompt_or_out_of_scope_body_read(self):
        with archive() as handle, patch.object(handle, "read", wraps=handle.read) as spy:
            found = readings(handle, 1)
            self.assertEqual(len(found), 8)
            self.assertEqual(spy.call_count, 16)
            for call in spy.call_args_list:
                name = call.args[0].filename
                self.assertNotIn("unrelated", name)
                self.assertNotIn("prompts", name)
            self.assertEqual(handle.opened, {"wav_44khz": 8, "txt": 8})

    def test_adversarial_prompt_access_denied(self):
        with archive() as handle:
            for member in handle.infolist()[:2]:
                with self.assertRaisesRegex(ValueError, "sealed_"):
                    handle.read(member)
                with self.assertRaisesRegex(ValueError, "sealed_"):
                    handle.read(member.filename)
            self.assertEqual(handle.opened, {})

    def test_unsafe_member_or_link_and_normalized_duplicates(self):
        for name in ("../x", "x/./z", "x//z", "C:/x", "a\\b", "/tmp/file", "base/ADEPT_PROMPTS.JSON"):
            with archive(fixtures() | {name: b"marker"}) as handle, self.assertRaises(ValueError):
                index(handle)
        with archive() as handle, self.assertRaisesRegex(ValueError, "zip_mode"):
            handle.infolist()[0].external_attr = 0o120644 << 16
            index(handle)

    def test_incomplete_mirror_and_unexpected_count(self):
        files = fixtures()
        files.pop(next(k for k in files if k.endswith(".txt")))
        with archive(files) as handle, self.assertRaisesRegex(ValueError, "zip_mirror"):
            index(handle)
        with archive() as handle, self.assertRaisesRegex(ValueError, "unexpected_family_counts"):
            readings(handle, 2)

    def test_pcm_metadata_removed(self):
        self.assertEqual(audio(wave(7)), audio(wave(7, b"new")))
        self.assertNotEqual(audio(wave(7)), audio(wave(2)))
        self.assertEqual(audio(wave(0.5, floating=True)).frames, 4410)
        for bad in (wave(7)[:-1], wave(0), b"x" * 60):
            with self.assertRaises(ValueError):
                audio(bad)
        files = fixtures()
        files[next(k for k in files if "syntactic" in k and k.endswith(".wav"))] = wave(float("inf"), floating=True)
        with archive(files) as handle, self.assertRaisesRegex(ValueError, "source_float"):
            readings(handle, 1)

    def test_pair_text_and_audio_duplicates_remove_entire_script(self):
        original = synthetic()
        for row in (replace(original[0], text="a different sentence"),
                    replace(original[0], supported=False),
                    replace(original[0], label=original[1].label),
                    replace(original[0], wave=original[1].wave)):
            clean, stats = cohort([row, *original[1:]], {})
            self.assertEqual(stats["eligible_pairs"], 2)
            self.assertEqual({r.topic for r in clean}, {"tonicity"})
        changed = replace(original[0], wave=original[-1].wave)
        self.assertFalse(cohort([changed, *original[1:]], {})[0])

    def test_canonical_transcript_never_corrects_words(self):
        self.assertEqual(normalize("  PLUM, Pear’s!"), "plum pear's")
        self.assertNotEqual(normalize("it's open"), normalize("it is open"))
        self.assertNotEqual(normalize("nothing is blue"), normalize("everything is blue"))
        self.assertNotEqual(normalize("two"), normalize("to"))

    def test_blind_invariance_to_order_labels_stems_and_speaker(self):
        clean, stats = cohort(synthetic(), {})
        self.assertEqual(stats["eligible_pairs"], 4)
        self.assertEqual(stats["two_actor_scripts"], {"syntax": 1, "tonicity": 1})
        files = blind_files(clean)
        renamed = [replace(r, actor="changed", label="changed", stem="changed") for r in reversed(clean)]
        self.assertEqual(files, blind_files(renamed))
        self.assertNotIn(b"key_hidden", files["manifest.json"])
        for row in json.loads(files["manifest.json"]):
            self.assertEqual(set(row), {"key", "text", "channels", "rate", "bits", "frames", "codec"})
            self.assertRegex(row["key"], "^[0-9a-f]{64}$")
            self.assertNotIn(b"metadata", files[row["key"] + ".pcm"])
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp).resolve() / "view"
            first = export(folder, files)
            self.assertEqual(export(folder, files), first)
            (folder / "leak").touch()
            with self.assertRaisesRegex(ValueError, "blind_extra_files"):
                export(folder, files)

    def test_prior_words_and_exact_stripped_pcm(self):
        rows = synthetic()
        prior = Bank()
        prior.script("COPPER-DISKS TURN?")
        prior.pcm.add(audio(wave(5, b"new header")).pcm)
        report, hits = prior.compare(rows)
        self.assertEqual(report["exact_scripts"], 1)
        self.assertEqual(report["pcm_hit_clips"], 1)
        self.assertEqual(len(hits), 2)
        self.assertEqual(cohort(rows, {"public": hits})[0], [])
        clean, stats = cohort(rows, {"paper": {fingerprint("Copper disks turn")}})
        self.assertEqual(len(clean), 4)
        self.assertEqual(stats["excluded_scripts_by_cause"], {"paper": 1})

    def test_flac_streaminfo_screen_separate_from_decoded_hashes(self):
        rows = synthetic()
        target = hashlib.md5(rows[0].wave.payload, usedforsecurity=False).digest()
        bank = Bank()
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            for i, checksum in enumerate((target, bytes(16))):
                raw = b"fLaC" + (34).to_bytes(4, "big") + bytes(18) + checksum
                path = Path(tmp).resolve() / str(i)
                path.write_bytes(raw)
                bank.clip(path, sha(raw))
        report, hits = bank.compare(rows)
        self.assertEqual(report["pcm_hit_clips"], 0)
        self.assertEqual(report["flac_md5_hit_clips"], 1)
        self.assertEqual(report["compressed_audio_unchecked"], 1)
        self.assertEqual(hits, {fingerprint(rows[0].text)})

    def test_only_pinned_expresso_can_have_a_trailer(self):
        raw = wave(4) + b"extra bytes"
        bank = Bank()
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            path = Path(tmp).resolve() / "sample"
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "wave_length"):
                bank.clip(path, sha(raw))
            with self.assertRaisesRegex(ValueError, "prior_digest"):
                bank.clip(path, sha(wave(4)), expresso_source=True)
            bank.clip(path, sha(raw), expresso_source=True)
            self.assertEqual(bank.pcm, {audio(wave(4)).pcm})
            self.assertEqual(bank.counts["legacy_trailer"], 1)

    def test_pinned_public_sources_ignore_user_paths_and_check_join(self):
        data = wave(2)
        key = sha(data)[:24]
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp).resolve()
            (folder / "audio").mkdir()
            (folder / "audio" / (key + ".wav")).write_bytes(data)
            manifest = json.dumps({"id": key, "sha256": sha(data), "path": "/wrong/path"}).encode()
            (folder / "manifest.jsonl").write_bytes(manifest)
            for given in (key, "bad"):
                neutral = json.dumps({"id": given, "text": "toy case"}).encode()
                (folder / "neutral.jsonl").write_bytes(neutral)
                pins = {"manifest": sha(manifest), "neutral": sha(neutral)}
                bank = Bank()
                if given == key:
                    public_speech(bank, folder, pins, 1)
                    self.assertEqual(bank.pcm, {audio(data).pcm})
                else:
                    with self.assertRaisesRegex(ValueError, "prior_join"):
                        public_speech(bank, folder, pins, 1)


class Contrast(unittest.TestCase):
    def setUp(self):
        self.words = tuple("silver clouds greet golden rivers".split())
        self.meanings = ("green clouds greet golden rivers", "silver clouds greet indigo rivers")
        self.cuts = ("silver lit clouds greet golden rivers", "silver clouds greet golden summer rivers")
        self.spans = ((0., .10), (.28, .38), (.40, .50), (.52, .62), (.64, .74))
        self.front = [[0.] * 42 for _ in range(40)]
        self.focus = (221, 5, 10, 25, 9)

    def test_both_orders_cannot_reward_a_fixed_answer(self):
        mask = evidence(self.words, self.meanings, "tonicity")
        self.assertEqual(mask, (1, 0, 0, -1, 0))
        self.assertEqual(evidence(self.words, self.cuts, "syntax"), (1, 0, 0, -1))
        for topic, options, n in (("tonicity", self.meanings, 5), ("syntax", self.cuts, 4)):
            for target, peak in enumerate((0, 3)):
                profile = {topic: {"cue": [255 if i == peak else 1 for i in range(n)]}}
                normal = choices(self.words, options, profile)
                reverse = choices(self.words, options[::-1], profile)
                self.assertEqual((normal[topic]["cue"], reverse[topic]["cue"]), (target, 1 - target))
                self.assertEqual((normal["first"], reverse["first"]), (0, 0))

    def test_option_bank_neutralizes_presentation(self):
        self.assertEqual(option_order(self.meanings), option_order(self.meanings[::-1]))
        self.assertEqual(option_order(self.meanings), option_order([s.upper() + "." for s in self.meanings]))
        self.assertIsNone(option_order(["Blue!", "blue"]))
        with self.assertRaisesRegex(ValueError, "bad_pair"):
            option_order(["only one"])

    def test_repeated_occurrences_are_ambiguous(self):
        words = ("ring", "ring", "bells")
        options = ("ring bells", "ring ring drums")
        self.assertEqual(evidence(words, options, "tonicity"), (0, 0, -1))
        view = {"tonicity": {"learned": (1, 255, 25)}}
        self.assertIsNone(choices(words, options, view)["tonicity"]["learned"])

    def test_missing_ties_identical_options_and_empty_direction_abstain(self):
        for values in ((12, 8, 5, 12, 9), (None, 5, 6, 8, 9), (None,) * 5):
            result = choices(self.words, self.meanings, {"tonicity": {"cue": values}})
            self.assertIsNone(result["tonicity"]["cue"])
        for topic in ("syntax", "tonicity"):
            self.assertFalse(any(evidence(self.words, ("Blue.", "BLUE!"), topic)))
        with self.assertRaises(ValueError):
            choices(self.words, self.cuts, {"syntax": {"cue": self.focus}})

    def test_ranked_gap_and_learned_views(self):
        self.assertEqual(ranks((0, 1, 1, 2, None)), (1, 128, 128, 255, None))
        self.assertEqual(ranks((1, 1)), (128, 128))
        views = profiles(self.words, self.spans, self.front, self.focus, self.focus)
        self.assertEqual(views["tonicity"]["learned"], self.focus)
        self.assertEqual(views["syntax"]["gap"][0], 255)
        self.assertEqual(choices(self.words, self.cuts, views)["syntax"]["learned"], 0)
        self.assertEqual(choices(self.words, self.meanings, views)["tonicity"]["learned"], 0)
        self.assertIsNone(choices(self.words, self.meanings, views)["tonicity"]["constant"])
        partial = (None, *self.focus[1:])
        limited = profiles(self.words, self.spans, self.front, partial, partial)
        self.assertIsNone(limited["tonicity"]["explicit_matched"][0])
        self.assertIsNotNone(limited["tonicity"]["explicit"][0])
        with self.assertRaises(ValueError):
            profiles(self.words, self.spans, self.front, self.focus, partial)

    def test_timing_order_and_complete_ticks(self):
        with self.assertRaises(ValueError):
            manual(self.words, self.spans, self.front[:-1])
        with self.assertRaises(ValueError):
            manual(self.words, self.spans[::-1], self.front)
        self.front[0][0] = float("nan")
        with self.assertRaises(ValueError):
            manual(self.words, self.spans, self.front)

    def test_impact_and_localization_have_different_symmetries(self):
        a, b = (255, 192, 1, 50), (192, 255, 1, 50)
        self.assertAlmostEqual(agreement(a, b, a, b), 1.)
        self.assertAlmostEqual(agreement(a, b, b, a), -1.)
        self.assertIsNone(agreement(a, a, a, b))
        self.assertIsNone(agreement(a, b, b, (None,) * 4))
        mask = (1, 1, 0, 0)
        self.assertEqual(localization(mask, a, b), .5)
        self.assertEqual(localization(mask, b, a), .5)
        self.assertIsNone(localization(mask, b, b))
        self.assertIsNone(localization((1,) * 4, a, b))
        self.assertEqual(sum(localization(mask[k:] + mask[:k], a, b) for k in range(4)), 0.)


class Guard(unittest.TestCase):
    def test_limits(self):
        launch = dict(now=START, launching=True, available=9, level=1, growth=0, outs=0, mib=480)
        enforce(**launch)
        enforce(**(launch | {"launching": False, "available": 5.5}))
        for changes in ({"now": START - .01}, {"now": STOP}, {"level": 2}, {"growth": .0001},
                        {"outs": 1}, {"available": 8.99}, {"mib": 480.001}, {"launching": False, "available": 5.49}):
            with self.assertRaises(ValueError):
                enforce(**(launch | changes))

    def test_errors_redacted(self):
        self.assertEqual(safe_error(ValueError("/sealed/a/hidden.wav")), "ValueError")
        self.assertEqual(safe_error(ValueError("prior_scope")), "prior_scope")
        self.assertEqual(safe_error(KeyError("private answer")), "KeyError")
