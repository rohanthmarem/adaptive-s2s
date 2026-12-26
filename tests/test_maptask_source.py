import io
import struct
import tempfile
import unittest
import wave
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from scripts.maptask_download import (
    ARCHIVE,
    PLAN,
    audio_path,
    checksum,
    dialogues,
    inspect,
)
from scripts.maptask_source import (
    HZ,
    ChannelIsolationError,
    Move,
    annotation,
    assignment,
    example,
    exclusion,
    extract_moves,
    isolate,
    next_response,
    partitions,
)


def move(role, act, start, end):
    return Move(role, act, ((start, end, ["same"]),))


class MapTaskRecords(unittest.TestCase):
    def test_isolation_rejects_shared_dominant_channel(self):
        spans = {
            "g": [(i * 2000, i * 2000 + 1800) for i in range(10)],
            "f": [(i * 2000, i * 2000 + 1800) for i in range(10, 20)],
        }
        for good in (True, False):
            stream = io.BytesIO()
            with wave.open(stream, "wb") as w:
                w.setparams((2, 2, HZ, 0, "NONE", "NONE"))
                left = struct.pack("<hh", 1000, 10)
                right = struct.pack("<hh", 10, 1000)
                w.writeframes(left * 20000 + (right if good else left) * 20000)
            stream.seek(0)
            with wave.open(stream, "rb") as f:
                if good:
                    channels = assignment(f, spans)
                    self.assertEqual([channels[r]["channel"] for r in ("g", "f")], [0, 1])
                else:
                    with self.assertRaises(ChannelIsolationError) as caught:
                        assignment(f, spans)
                    self.assertEqual(caught.exception.stats["f"]["channel"], 0)

    def test_physical_end_is_binding_when_source_header_is_too_long(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prefix.wav"
            with wave.open(str(path), "wb") as f:
                f.setparams((2, 2, HZ, 0, "NONE", "NONE"))
                f.writeframes(bytes(4000))
            self.assertEqual(inspect(path), 1000)
            path.write_bytes(path.read_bytes()[:-15])
            self.assertEqual(inspect(path), 996)

    def test_partition_ownership_and_dialogue_paths(self):
        sets = [set(dialogues(k)) for k in PLAN["split"]]
        self.assertEqual([len(s) for s in sets], [64, 32, 32])
        self.assertEqual(len(set.union(*sets)), 128)
        with self.assertRaises(ValueError):
            audio_path("../q1ec1")

    @unittest.skipUnless(ARCHIVE.exists(), "Optional HCRC archive missing")
    def test_metadata_and_map_disjointness(self):
        self.assertEqual(checksum(ARCHIVE), PLAN["annotations"]["sha256"])
        with zipfile.ZipFile(ARCHIVE) as z:
            sources = partitions(z)
        for key in ("speaker", "map"):
            groups = []
            for split in PLAN["split"]:
                values = [s[key] for s in sources.values() if s["split"] == split]
                group = set().union(*(set(v.values()) for v in values)) if key == "speaker" else set(values)
                self.assertTrue(all(group.isdisjoint(other) for other in groups))
                groups.append(group)

    def test_xml_uses_id_ranges_instead_of_sequential_numbers(self):
        words = ET.fromstring(
            '<timing><tu id="x.1" start="0" end=".12">YES!</tu><sil id="x.3" start=".12" end=".14"/>'
            '<tu id="x.8" start=".14" end=".20">a test</tu></timing>'
        )
        acts = ET.fromstring(
            '<labels><move label="check"><child href="d.f.timed-units.xml#id(x.1)..id(x.8)"/></move></labels>'
        )
        group, intervals = extract_moves("d", "f", words, acts)
        self.assertEqual(group[0].words, ["yes", "a", "test"])
        self.assertEqual(intervals, [(0, 2400), (2800, 4000)])
        self.assertEqual(group[0].end, 4000)
        with self.assertRaises(ValueError):
            extract_moves("d", "g", words, acts)

    def test_no_intervening_or_already_present_partner_as_future(self):
        turn = move("g", "check", 2000, 9000)
        other = move("f", "reply_y", 9000, 20000)
        self.assertEqual(next_response(turn, [turn, other]), ("reply_y", "partner"))
        current = move("f", "acknowledge", 8800, 10900)
        self.assertEqual(next_response(turn, [turn, current, other]), (None, "already_speaking"))
        own = move("g", "explain", 9000, 12100)
        self.assertEqual(next_response(turn, [turn, other, own]), (None, "simultaneous"))
        self.assertEqual(next_response(turn, [turn, own]), (None, "same_speaker"))
        self.assertEqual(next_response(turn, [turn]), (None, "last"))
        self.assertEqual(annotation(turn, [turn, other])["next_reply"], 1)
        self.assertEqual(annotation(turn, [turn, move("f", "acknowledge", 9000, 12300)])["next_reply"], 0)

    def test_text_and_features_do_not_identify_current_or_next_label(self):
        meta = {"dialogue": "q2ec1", "speaker": {"g": "a"}, "group": "q2e", "map": "m8"}
        rows = []
        for kind in ["check", "align", "acknowledge", "instruct"]:
            turn = move("g", kind, 1000, 9000)
            rows.append(example(turn, [turn], {"f": [(3000, 4500)]}, meta))
        self.assertTrue(all(r[:2] == rows[0][:2] for r in rows))
        self.assertEqual([r[2]["target"] for r in rows], [1, 1, 0, None])
        self.assertEqual(rows[0][1]["overlap_frames"], 1500)

    def test_label_independent_eligibility(self):
        for kind in ("check", "align", "uncodable"):
            self.assertEqual(exclusion(move("g", kind, 0, 1999)), "duration")
            self.assertIsNone(exclusion(move("g", kind, 0, 2000)))
            self.assertEqual(exclusion(move("g", kind, 500, 499)), "bad_time_or_unit")

    def test_unpadded_channel_extraction_preserves_last_frame(self):
        stream = io.BytesIO()
        with wave.open(stream, "wb") as w:
            w.setparams((2, 2, HZ, 0, "NONE", "NONE"))
            w.writeframes(struct.pack("<8h", 1, -1, 2, -2, 3, -3, 4, -4))
        stream.seek(0)
        with wave.open(stream, "rb") as w:
            for channel, expected in [(0, (2, 3)), (1, (-2, -3))]:
                blob = isolate(w, 1, 3, channel)
                with wave.open(io.BytesIO(blob), "rb") as cut:
                    self.assertEqual(cut.getnframes(), 2)
                    self.assertEqual(struct.unpack("<2h", cut.readframes(2)), expected)
            with self.assertRaises(ValueError):
                isolate(w, 2, 5, 0)
